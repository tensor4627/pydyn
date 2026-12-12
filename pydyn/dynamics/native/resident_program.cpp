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
    int64_t hotpp_calls=0;
    void replay_hotpp(cudaStream_t stream) {
        torch::NoGradGuard guard;
        auto& energy=a.at("energy");
        stage("hotpp_inputs",[&]{
            neighbors->stage_hotpp(a.at("hp_i"),a.at("hp_j"),a.at("hp_offset"),hotpp_cutoff2);
            a.at("hp_coordinate").copy_(a.at("r"));
        });
        stage("hotpp_graph",[&]{
            cuda_checked(cudaGraphLaunch(hotpp,stream));
            auto status=cudaEventRecord(hotpp_done,stream);
            if(status!=cudaSuccess)cudaStreamSynchronize(stream);
            cuda_checked(status);
            ++hotpp_calls;
        });
        stage("hotpp_outputs",[&]{
            energy.copy_(a.at("hp_energy").reshape({}));
            a.at("physical_force").copy_(a.at("hp_forces"));
            if(a.count("hp_virial"))
                a.at("physical_virial").copy_(a.at("hp_virial").reshape({3,3}));
            else a.at("physical_virial").zero_(); // No pressure operators.
            finite(energy,"HotPP energy");
        });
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
        if(valid && torch::equal(snapshot_r,a.at("r")) && torch::equal(snapshot_h,a.at("h")))return;
        stage("neighbors",[&]{neighbors->prepare(!hotpp || bool(model));});
        if(model)stage("sampling_pairs",[&]{neighbors->select();});
        if(hotpp) {
            replay_hotpp(stream);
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
        check("hp_offset",torch::kFloat32,{limit,3});
        check("hp_coordinate",torch::kFloat32,{flow.n,3});
        check("hp_forces",torch::kFloat32,{flow.n,3});
        TORCH_CHECK(a.at("hp_energy").numel()==1,"Invalid HotPP energy");
        TORCH_CHECK(!flow.count || a.count("hp_virial"),"Missing HotPP pressure output");
        auto handle=replay.attr("graph").attr("raw_cuda_graph_exec")().cast<uintptr_t>();
        if(!handle)throw std::invalid_argument("Missing HotPP CUDA Graph executable");
        cuda_checked(cudaEventCreateWithFlags(&hotpp_done,cudaEventDisableTiming));
        hotpp=reinterpret_cast<cudaGraphExec_t>(handle);
        hotpp_cutoff2=cutoff2;
    }
    int64_t hotpp_replays()const{return hotpp_calls;}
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
                finite(a.at("p"),"momenta");finite(a.at("m"),"masses");
                if(!(a.at("m")>0).all().item<bool>())throw std::runtime_error("Masses must be positive");
                if(!configured)throw std::runtime_error("Resident execution requires a configured operator plan");
                execute_plan(stream);
                // A second validation at commit is intentional; no validity cache.
                stage("commit",[&]{if(model)validate_output();
                if(!torch::equal(snapshot_r,a.at("r")) || !torch::equal(snapshot_h,a.at("h")))throw std::runtime_error("Unnotified resident geometry mutation");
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
    py::class_<ResidentProgram>(m,"ResidentProgram")
      .def(py::init<std::map<std::string,torch::Tensor>,std::map<std::string,torch::Tensor>,std::vector<std::shared_ptr<DeviceGraph>>,
         std::shared_ptr<NativeNeighbors>,py::bytes,std::vector<uintptr_t>,std::vector<int>,double,double,double,double,double,double,int,int64_t>())
      .def("configure_hotpp",&ResidentProgram::configure_hotpp,py::keep_alive<1,2>())
      .def_property_readonly("hotpp_replays",&ResidentProgram::hotpp_replays)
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
