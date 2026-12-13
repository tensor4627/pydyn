#include "torch_runner.h"
#include "native_neighbors.h"
#include "graph.h"
#include "instruction_cursor.h"
#include "flow.h"
#include "chains.h"
#include <c10/cuda/CUDAGuard.h>
#include <chrono>
#include <cstdlib>
#include <dlfcn.h>

// This executor has no Python callbacks or Python-owned callable nodes. Python
// retains the buffers, loaded library and RawKernel modules for its lifetime.
class ResidentProgram {
    using T=torch::Tensor;
    bool diagnostic=false,tracing=false;
    struct StepRange {int(*end)();StepRange(int(*begin)(const char*),int(*finish)()):end(finish){if(begin)begin("step");}~StepRange(){if(end)end();}};
    std::map<std::string,std::vector<double>> timing;
    void* nvtx_library=nullptr;
    int(*push)(const char*)=nullptr;int(*pop)()=nullptr;
    template<class F> void stage(const char* name,F operation) {
        if(diagnostic)cuda_checked(cudaStreamSynchronize(nullptr));
        auto start=diagnostic?std::chrono::steady_clock::now():std::chrono::steady_clock::time_point{};
        if(tracing && push)push(name);
        try {operation();}catch(...){if(tracing && pop)pop();throw;}
        if(tracing && pop)pop();
        if(diagnostic){cuda_checked(cudaStreamSynchronize(nullptr));timing[name].push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count());}
    }
    using Packet=std::map<std::string,T>;
    Packet a,input,current;
    std::vector<std::shared_ptr<DeviceGraph>> graphs;
    std::shared_ptr<NativeNeighbors> neighbors;
    std::unique_ptr<ScriptRunner> model;
    FlowConfig flow;
    struct Instruction {int kind,slot;double dt;};
    std::vector<Instruction> instructions;
    std::vector<T> pressure_times;
    int reduction_graph=4,constraint_graph=-1;
    int64_t instruction_dispatches=0;
    bool configured=false;

    using Nep=int(*)(void*,const double*,const int*,const long long*,const long long*,const double*,int);
    using Error=const char*(*)();
    Nep nep=nullptr;
    Error error=nullptr;
    void* engine=nullptr;
    // configure_hotpp keeps the private Torch replay (and its memory pool)
    // alive through this object's last launch. Never destroy a borrowed exec.
    cudaGraphExec_t hotpp=nullptr;
    cudaEvent_t hotpp_done=nullptr;
    double hotpp_cutoff2=0.;
    int64_t hotpp_calls=0,hotpp_count_reads=0;
    T hotpp_status;
    bool cache_hotpp_cell=false,fuse_hotpp_displacement=false;
    bool matches_geometry() {
        if(!hotpp_status.defined())
            return torch::equal(snapshot_r,a.at("r")) && torch::equal(snapshot_h,a.at("h"));
        hotpp_status.zero_();
        neighbors->hotpp_check("hotpp_geometry",ptr("r"),ptr("h"),snapshot_r.data_ptr<double>(),
                               snapshot_h.data_ptr<double>(),hotpp_status.data_ptr<int>());
        return hotpp_status.item<int>()==0;
    }
    void validate_state() {
        hotpp_status.zero_();
        neighbors->hotpp_check("hotpp_state",ptr("p"),ptr("m"),hotpp_status.data_ptr<int>());
        const int flags=hotpp_status.item<int>();
        if(flags&1)throw std::runtime_error("Non-finite resident momenta");
        if(flags&2)throw std::runtime_error("Non-finite resident masses");
        if(flags&4)throw std::runtime_error("Masses must be positive");
    }
    int publish_hotpp() {
        hotpp_status.zero_();
        neighbors->hotpp_check("hotpp_publish",ptr("hp_energy"),a.at("hp_forces").data_ptr<float>(),
                               a.count("hp_virial")?a.at("hp_virial").data_ptr<float>():nullptr,
                               ptr("energy"),ptr("physical_force"),ptr("physical_virial"),
                               ptr("force"),ptr("virial"),ptr("r"),ptr("h"),
                               snapshot_r.data_ptr<double>(),snapshot_h.data_ptr<double>(),
                               hotpp_status.data_ptr<int>());
        return hotpp_status.item<int>();
    }
    int replay_hotpp(cudaStream_t stream) {
        torch::NoGradGuard guard;
        auto& energy=a.at("energy");
        stage("hotpp_inputs",[&]{
            const bool bridge=hotpp_status.defined();
            if(neighbors->stage_hotpp(a.at("hp_i"),a.at("hp_j"),a.at("hp_offset"),hotpp_cutoff2,
                                      bridge ? a.at("hp_coordinate") : T{})) ++hotpp_count_reads;
            if(!bridge)a.at("hp_coordinate").copy_(a.at("r"));
        });
        stage("hotpp_graph",[&]{
            cuda_checked(cudaGraphLaunch(hotpp,stream));
            auto status=cudaEventRecord(hotpp_done,stream);
            if(status!=cudaSuccess)cudaStreamSynchronize(stream);
            cuda_checked(status);
            ++hotpp_calls;
        });
        int flags=0;
        stage("hotpp_outputs",[&]{
            if(hotpp_status.defined()) {
                flags=publish_hotpp();
                if(flags&1)throw std::runtime_error("Non-finite resident HotPP energy");
                return;
            }
            energy.copy_(a.at("hp_energy").reshape({}));
            a.at("physical_force").copy_(a.at("hp_forces"));
            if(a.count("hp_virial"))
                a.at("physical_virial").copy_(a.at("hp_virial").reshape({3,3}));
            else a.at("physical_virial").zero_(); // No pressure operators.
            finite(energy,"HotPP energy");
        });
        return flags;
    }
    double kt,dof,units,pressure_dof;
    int chain_length;
    int64_t cv_size;
    T order,snapshot_r,snapshot_h;
    bool valid=false,failed=false;
    int64_t steps=0,committed=0,calls=0;
    double clock=0.,last_clock=0.;
    std::vector<std::vector<double>> schedules;
    static double scheduled(const std::vector<double>& s,double time){
        double fraction=s[2]==s[3]?0.:std::min(1.,std::max(0.,(time-s[2])/(s[3]-s[2])));
        return (s[0]+fraction*(s[1]-s[0]))*s[4];
    }
    double* ptr(const char* name){return a.at(name).data_ptr<double>();}
    void finite(const T& value,const char* name) {
        if(!torch::isfinite(value).all().item<bool>())throw std::runtime_error(std::string("Non-finite resident ")+name);
    }
    void validate_output() {
        for(auto name:{"cv_now","bias","forces","virial"}) {
            auto v=current.at(name);
            if(v.scalar_type()!=torch::kFloat64 || v.device()!=a.at("r").device())throw std::runtime_error("Invalid native bias dtype/device");
            std::vector<int64_t> shape;
            if(std::string(name)=="cv_now")shape={cv_size};
            if(std::string(name)=="forces")shape={flow.n,3};
            if(std::string(name)=="virial")shape={9};
            if(v.sizes()!=torch::IntArrayRef(shape))throw std::runtime_error("Invalid native bias shape");
            finite(v,name);
        }
    }
    void forces(cudaStream_t stream) {
        if(valid && matches_geometry())return;
        stage("neighbors",[&]{neighbors->prepare(!hotpp || bool(model),hotpp_status,
                                                 cache_hotpp_cell,fuse_hotpp_displacement);});
        if(model)stage("sampling_pairs",[&]{neighbors->select();});
        if(hotpp) {
            const int flags=replay_hotpp(stream);
            if(hotpp_status.defined()) {
                // No sampler on this route. The same checked packet owns
                // separate FP64 totals, physical arrays and geometry snapshots.
                ++calls;
                if(flags&2)throw std::runtime_error("Non-finite resident physical force");
                if(flags&4)throw std::runtime_error("Non-finite resident physical virial");
                valid=true;
                return;
            }
        } else {
        if(!nep)throw std::runtime_error("Missing resident physical provider");
        auto c=neighbors->candidates();
        stage("nep",[&]{if(nep(engine,ptr("r"),c[1].data_ptr<int>(),reinterpret_cast<const long long*>(c[3].data_ptr<int64_t>()),
               reinterpret_cast<const long long*>(c[2].data_ptr<int64_t>()),ptr("h"),neighbors->max_neighbors()))
            throw std::runtime_error(error());});
        stage("nep_reduce",[&]{graphs[reduction_graph]->launch(stream);}); // Original CuPy energy/virial reductions.
        }
        ++calls;
        if(model) {
        auto pairs=neighbors->packet();
        stage("sampling_handoff",[&]{
            // The original pyGAS ABI takes a dynamically sized Tensor. Only its
            // length crosses to the host; narrow() retains the device storage.
            auto count=pairs[2].item<int64_t>();
            if(count<0 || count>pairs[0].size(0))throw std::runtime_error("Invalid sampling pair count");
            input["side_array"]=pairs[0].narrow(0,0,count);
        });
        stage("sampling_model",[&]{current=model->evaluate(input);});
        stage("sampling_validate",[&]{validate_output();});
        stage("bias_addition",[&]{a.at("force").copy_(a.at("physical_force")+current.at("forces"));
        a.at("virial").copy_(a.at("physical_virial")+current.at("virial").index_select(0,order).view({3,3}));
        finite(a.at("force"),"physical/bias force");finite(a.at("virial"),"physical/bias virial");
        });
        } else {
            a.at("force").copy_(a.at("physical_force"));
            a.at("virial").copy_(a.at("physical_virial"));
            finite(a.at("force"),"physical force");finite(a.at("virial"),"physical virial");
        }
        stage("snapshot",[&]{snapshot_r=a.at("r").clone();snapshot_h=a.at("h").clone();valid=true;});
    }
    void barostat(cudaStream_t stream) {
        launch_barostat(ptr("xi"),ptr("p_xi"),ptr("R"),ptr("box_p"),ptr("W"),chain_length,flow.count,
            pressure_dof,kt,ptr("barostat_times"),a.at("barostat_times").numel(),stream);
    }
public:
    ResidentProgram(Packet arrays,Packet inputs,std::vector<std::shared_ptr<DeviceGraph>> segments,
        std::shared_ptr<NativeNeighbors> neighbor,py::bytes artifact,std::vector<uintptr_t> bridge,
        std::vector<int> axes,double dt,double scale,double temperature,double thermal_dof,double conversion,
        double pdof,int plen,int64_t dimensions):a(std::move(arrays)),input(std::move(inputs)),graphs(std::move(segments)),neighbors(neighbor),
        kt(temperature),dof(thermal_dof),units(conversion),pressure_dof(pdof),chain_length(plen),cv_size(dimensions) {
        if(cv_size<0)throw std::invalid_argument("Positive CV dimension required");
        if((!bridge.empty() && bridge.size()!=3) || axes.size()!=3)throw std::invalid_argument("Invalid resident program packet");
        flow.n=a.at("r").size(0);flow.dt=dt;flow.half_dt=dt*.5;flow.force_scale=scale;flow.count=0;
        for(int k=0;k<3;++k){flow.axes[k]=axes[k];if(axes[k]>=0)++flow.count;}
        for(auto& item:a)if(!item.second.is_cuda() || item.second.device()!=a.at("r").device())throw std::invalid_argument("Resident tensors must share a CUDA device");
        if(!bridge.empty()){
            nep=reinterpret_cast<Nep>(bridge[0]);
            error=reinterpret_cast<Error>(bridge[1]);
            engine=reinterpret_cast<void*>(bridge[2]);
        }
        if(std::getenv("PYDYN_CUDA_TRACE")){
            nvtx_library=dlopen("libnvToolsExt.so.1",RTLD_NOW|RTLD_LOCAL);
            if(nvtx_library){push=reinterpret_cast<int(*)(const char*)>(dlsym(nvtx_library,"nvtxRangePushA"));pop=reinterpret_cast<int(*)()>(dlsym(nvtx_library,"nvtxRangePop"));}
        }

        order=torch::tensor({0,3,4,6,1,5,7,8,2},a.at("r").options().dtype(torch::kInt64));
        input["positions"]=a.at("r");input["cell"]=a.at("h");
        // No model recognition, formula replacement or model graph capture.
        // The original artifact owns forward, backward and virial calculation.
        if(cv_size)model=std::make_unique<ScriptRunner>(artifact,a.at("r").device().index());
    }
    ~ResidentProgram(){
        if(hotpp_done){
            cudaEventSynchronize(hotpp_done);
            cudaEventDestroy(hotpp_done);
        }
        if(nvtx_library)dlclose(nvtx_library);
    }
    void configure_hotpp(py::object replay, double cutoff2) {
        if(configured || failed || nep || hotpp || valid || steps || !std::isfinite(cutoff2) || cutoff2<=0.)
            throw std::invalid_argument("Invalid resident HotPP binding");
        const auto limit=a.at("hp_i").numel();
        auto check=[&](const char* key,at::ScalarType dtype,std::vector<int64_t> shape) {
            const auto& t=a.at(key);
            TORCH_CHECK(t.scalar_type()==dtype && t.is_contiguous() &&
                        t.sizes()==torch::IntArrayRef(shape),"Invalid HotPP buffer: ",key);
        };
        TORCH_CHECK(limit>0 && limit<=INT_MAX,"Invalid HotPP edge capacity");
        check("hp_i",torch::kInt64,{limit});
        check("hp_j",torch::kInt64,{limit});
        const auto geometry=a.at("hp_coordinate").scalar_type();
        TORCH_CHECK(geometry==torch::kFloat32 || geometry==torch::kFloat64,"Invalid HotPP geometry dtype");
        check("hp_offset",geometry,{limit,3});
        check("hp_coordinate",geometry,{flow.n,3});
        check("hp_forces",torch::kFloat32,{flow.n,3});
        TORCH_CHECK(a.at("hp_energy").numel()==1,"Invalid HotPP energy");
        TORCH_CHECK(!flow.count || a.count("hp_virial"),"Missing HotPP pressure output");
        auto handle=replay.attr("graph").attr("raw_cuda_graph_exec")().cast<uintptr_t>();
        if(!handle)throw std::invalid_argument("Missing HotPP CUDA Graph executable");
        cuda_checked(cudaEventCreateWithFlags(&hotpp_done,cudaEventDisableTiming));
        hotpp=reinterpret_cast<cudaGraphExec_t>(handle);
        hotpp_cutoff2=cutoff2;
    }
    void enable_hotpp_native_bridge() {
        if(!hotpp || configured || failed || valid || steps || model || cv_size || hotpp_status.defined()
           || !neighbors->hotpp_bridge_matches(a.at("r"),a.at("h")))
            throw std::invalid_argument("Invalid HotPP native I/O bridge");
        auto check=[&](const char* name,at::ScalarType type,int64_t count) {
            const auto& t=a.at(name);
            TORCH_CHECK(t.scalar_type()==type && t.numel()==count && t.is_contiguous(),
                        "Invalid HotPP native I/O buffer: ",name);
        };
        for(auto key:{"p","r","force","physical_force"})check(key,torch::kFloat64,3*flow.n);
        for(auto key:{"h","virial","physical_virial"})check(key,torch::kFloat64,9);
        for(auto key:{"hp_energy","energy"})check(key,torch::kFloat64,1);
        if(a.count("hp_virial"))check("hp_virial",torch::kFloat32,9);
        check("m",torch::kFloat64,flow.n);
        TORCH_CHECK(a.at("force").data_ptr()!=a.at("physical_force").data_ptr() &&
                    a.at("virial").data_ptr()!=a.at("physical_virial").data_ptr(),
                    "HotPP native I/O requires independent physical buffers");
        snapshot_r=torch::empty_like(a.at("r"));
        snapshot_h=torch::empty_like(a.at("h"));
        hotpp_status=torch::empty({},a.at("r").options().dtype(torch::kInt32));
    }
    int64_t hotpp_replays()const{return hotpp_calls;}
    int64_t hotpp_count_readbacks()const{return hotpp_count_reads;}
    bool hotpp_native_bridge()const{return hotpp_status.defined();}
    void enable_hotpp_cell_cache() {
        if(!hotpp_status.defined() || configured || failed || valid || steps || cache_hotpp_cell
           || !neighbors->supports_hotpp_cell_cache())
            throw std::invalid_argument("Invalid HotPP cell cache binding");
        cache_hotpp_cell=true;
    }
    void enable_hotpp_displacement() {
        if(!cache_hotpp_cell || configured || failed || valid || steps || fuse_hotpp_displacement
           || !neighbors->supports_hotpp_displacement())
            throw std::invalid_argument("Invalid HotPP displacement binding");
        fuse_hotpp_displacement=true;
    }
    bool hotpp_displacement()const{return fuse_hotpp_displacement;}
    uint64_t hotpp_displacement_hits()const{return neighbors->hotpp_displacement_hits();}
    uint64_t hotpp_displacement_uncertain()const{return neighbors->hotpp_displacement_uncertain();}
    bool hotpp_cell_cache()const{return cache_hotpp_cell;}
    uint64_t hotpp_cell_hits()const{return neighbors->hotpp_cell_hits();}
    uint64_t hotpp_cell_refreshes()const{return neighbors->hotpp_cell_refreshes();}
    void configure_plan(const std::vector<std::vector<double>>& code,std::vector<T> times,
                        int reduction,int constraint) {
        if(configured || valid || steps || failed)throw std::runtime_error("Cannot replace an active native operator plan");
        if(code.empty() || code.size()>384 || (hotpp ? reduction!=-1 : (reduction<0 || reduction>=(int)graphs.size()))
           || constraint < -1 || constraint >= (int)graphs.size())throw std::invalid_argument("Invalid native operator plan resources");
        std::vector<Instruction> checked;
        for(const auto& row:code) {
            if(row.size()!=3)throw std::invalid_argument("Invalid native instruction shape");
            for(double v:row)if(!std::isfinite(v))throw std::invalid_argument("Non-finite native instruction");
            if(row[0]<0 || row[0]>11 || row[0]!=std::floor(row[0]) || row[1]<-1
                || row[1]>384 || row[1]!=std::floor(row[1]))throw std::invalid_argument("Invalid native opcode/slot");
            Instruction op{(int)row[0],(int)row[1],row[2]};
            if((op.kind==1 || op.kind==2 || op.kind>=8) && (op.slot<0 || op.slot>=(int)graphs.size()))
                throw std::invalid_argument("Invalid operator graph slot");
            if(op.kind==0 && (op.slot<0 || op.slot>=(int)times.size()))
                throw std::invalid_argument("Invalid pressure-chain times slot");
            checked.push_back(op);
        }
        for(const auto& t:times)if(!t.is_cuda() || t.device()!=a.at("r").device()
            || t.scalar_type()!=torch::kFloat64 || !t.is_contiguous() || t.dim()!=1 || t.numel()<1)
            throw std::invalid_argument("Invalid native pressure time storage");
        instructions=std::move(checked);pressure_times=std::move(times);
        reduction_graph=reduction;constraint_graph=constraint;configured=true;
    }
    void execute_plan(cudaStream_t stream) {
        InstructionCursor cursor;
        cursor.resume(instructions,[&](const Instruction& op) {
            FlowConfig local=flow;local.half_dt=op.dt;local.dt=op.dt;
            switch(op.kind) {
                case 0: stage("barostat_chain",[&]{const auto& times=pressure_times[op.slot];
                    launch_barostat(ptr("xi"),ptr("p_xi"),ptr("R"),ptr("box_p"),ptr("W"),chain_length,flow.count,
                                    pressure_dof,kt,times.data_ptr<double>(),times.numel(),stream);});break;
                case 1: stage("thermostat",[&]{graphs[op.slot]->launch(stream);});break;
                case 2: stage("barostat_drive",[&]{graphs[op.slot]->launch(stream);});break;
                case 3: stage("momentum",[&]{launch_flow(local,2,ptr("p"),ptr("r"),ptr("force"),ptr("m"),ptr("box_p"),ptr("W"),ptr("p"),nullptr,stream);});break;
                case 4: stage("position",[&]{launch_flow(local,3,ptr("p"),ptr("r"),nullptr,ptr("m"),ptr("box_p"),ptr("W"),ptr("r"),nullptr,stream);});break;
                case 5: stage("box",[&]{launch_flow(local,0,ptr("h"),ptr("r"),nullptr,ptr("m"),ptr("box_p"),ptr("W"),ptr("h"),nullptr,stream);});break;
                case 6: forces(stream);break;
                case 7: valid=false;break;
                case 9: case 10: case 11:
                case 8: stage("pointwise",[&]{graphs[op.slot]->launch(stream);});break;
            }
            ++instruction_dispatches;
            return true;
        });
        if(constraint_graph>=0)stage("constraints",[&]{graphs[constraint_graph]->launch(stream);});
    }
    int64_t dispatched()const{return instruction_dispatches;}
    void trace(bool enabled){tracing=enabled;if(enabled && (!push || !pop))throw std::runtime_error("NVTX tracing library unavailable");}
    void diagnostics(bool enabled){diagnostic=enabled;timing.clear();}
    std::map<std::string,std::vector<double>> diagnostic_times()const{return timing;}
    void set_schedules(std::vector<std::vector<double>> s) {
        if(s.size()!=7)throw std::invalid_argument("Expected temperature and six stress schedules");
        for(auto& v:s){if(v.size()!=5)throw std::invalid_argument("Invalid schedule");for(double x:v)if(!std::isfinite(x))throw std::invalid_argument("Non-finite schedule");}
        schedules=std::move(s);
    }
    void refresh(int64_t first,double start) {
        if(failed)throw std::runtime_error("Failed resident trajectory requires fresh restoration");
        steps=committed=first;clock=start;
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getDefaultCUDAStream(a.at("r").device().index()));
        try {forces(c10::cuda::getCurrentCUDAStream().stream());}catch(...){failed=true;throw;}
    }
    void run(int64_t count,int64_t first,double start) {
        if(failed)throw std::runtime_error("Failed resident trajectory requires fresh restoration");
        if(count<0)throw std::invalid_argument("Negative step count");
        c10::cuda::CUDAStreamGuard guard(c10::cuda::getDefaultCUDAStream(a.at("r").device().index()));
        auto stream=c10::cuda::getCurrentCUDAStream().stream();
        steps=first;committed=first;clock=start;
        try {
            for(int64_t i=0;i<count;++i) {
                StepRange range(tracing?push:nullptr,tracing?pop:nullptr);
                last_clock=clock;
                if(!schedules.empty()) {
                    kt=scheduled(schedules[0],clock);
                    if(!std::isfinite(kt)||kt<=0)throw std::invalid_argument("Temperature must be positive and finite");
                    double stress[6];for(int k=0;k<6;++k){stress[k]=scheduled(schedules[k+1],clock);if(!std::isfinite(stress[k]))throw std::invalid_argument("Stress must be finite");}
                    launch_parameters(ptr("thermal0"),ptr("thermal1"),ptr("stress"),dof,kt,units,stress,stream);
                }
                if(hotpp_status.defined())validate_state();
                else {
                    finite(a.at("p"),"momenta");finite(a.at("m"),"masses");
                    if(!(a.at("m")>0).all().item<bool>())throw std::runtime_error("Masses must be positive");
                }
                if(!configured)throw std::runtime_error("Resident execution requires a configured operator plan");
                execute_plan(stream);
                // A second validation at commit is intentional; no validity cache.
                stage("commit",[&]{if(model)validate_output();
                if(!matches_geometry())throw std::runtime_error("Unnotified resident geometry mutation");
                ++committed;});
                clock+=flow.dt;++steps;
            }
        } catch(...) {failed=true;throw;}
    }
    Packet values() const {Packet out;for(auto& item:current)out[item.first]=item.second.clone();return out;}
    int64_t step_count()const{return steps;}int64_t committed_step()const{return committed;}
    double time()const{return clock;}double last_time()const{return last_clock;}int64_t force_calls()const{return calls;}
};
void bind_resident_program(py::module_& m) {
    m.attr("operator_plan_abi")=4;
    m.attr("hotpp_replay_abi")=1;
    m.attr("hotpp_geometry64_abi")=1;
    m.attr("hotpp_native_bridge_abi")=1;
    m.attr("hotpp_cell_cache_abi")=1;
    m.attr("hotpp_displacement_abi")=1;
    py::class_<ResidentProgram>(m,"ResidentProgram")
      .def(py::init<std::map<std::string,torch::Tensor>,std::map<std::string,torch::Tensor>,std::vector<std::shared_ptr<DeviceGraph>>,
         std::shared_ptr<NativeNeighbors>,py::bytes,std::vector<uintptr_t>,std::vector<int>,double,double,double,double,double,double,int,int64_t>())
      .def("configure_hotpp",&ResidentProgram::configure_hotpp,py::keep_alive<1,2>())
      .def_property_readonly("hotpp_replays",&ResidentProgram::hotpp_replays)
      .def("enable_hotpp_native_bridge",&ResidentProgram::enable_hotpp_native_bridge)
      .def_property_readonly("hotpp_native_bridge",&ResidentProgram::hotpp_native_bridge)
      .def_property_readonly("hotpp_count_readbacks",&ResidentProgram::hotpp_count_readbacks)
      .def("enable_hotpp_cell_cache",&ResidentProgram::enable_hotpp_cell_cache)
      .def("enable_hotpp_displacement",&ResidentProgram::enable_hotpp_displacement)
      .def_property_readonly("hotpp_displacement",&ResidentProgram::hotpp_displacement)
      .def_property_readonly("hotpp_displacement_hits",&ResidentProgram::hotpp_displacement_hits)
      .def_property_readonly("hotpp_displacement_uncertain",&ResidentProgram::hotpp_displacement_uncertain)
      .def_property_readonly("hotpp_cell_cache",&ResidentProgram::hotpp_cell_cache)
      .def_property_readonly("hotpp_cell_hits",&ResidentProgram::hotpp_cell_hits)
      .def_property_readonly("hotpp_cell_refreshes",&ResidentProgram::hotpp_cell_refreshes)
      .def("configure_plan",&ResidentProgram::configure_plan)
      .def_property_readonly("instruction_dispatches",&ResidentProgram::dispatched)
      .def("run",&ResidentProgram::run,py::call_guard<py::gil_scoped_release>())
      .def("refresh",&ResidentProgram::refresh,py::call_guard<py::gil_scoped_release>())
      .def("trace",&ResidentProgram::trace)
      .def("diagnostics",&ResidentProgram::diagnostics).def("diagnostic_times",&ResidentProgram::diagnostic_times)
      .def("set_schedules",&ResidentProgram::set_schedules)
      .def("values",&ResidentProgram::values)
      .def_property_readonly("step_count",&ResidentProgram::step_count).def_property_readonly("committed_step",&ResidentProgram::committed_step)
      .def_property_readonly("last_time",&ResidentProgram::last_time)
      .def_property_readonly("time",&ResidentProgram::time).def_property_readonly("force_calls",&ResidentProgram::force_calls);
}
