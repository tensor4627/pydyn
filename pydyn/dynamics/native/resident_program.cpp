#include "torch_runner.h"
#include "active_umbrella.h"
#include "native_neighbors.h"
#include "graph.h"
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
    std::unique_ptr<ActiveUmbrella> active_umbrella;
    FlowConfig flow;
    using Nep=int(*)(void*,const double*,const int*,const long long*,const long long*,const double*,int);
    using Error=const char*(*)();
    Nep nep; Error error;void* engine;
    double kt,dof,units,pressure_dof;
    int chain_length;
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
            if(std::string(name)=="cv_now")shape={1};
            if(std::string(name)=="forces")shape={flow.n,3};
            if(std::string(name)=="virial")shape={9};
            if(v.sizes()!=torch::IntArrayRef(shape))throw std::runtime_error("Invalid native bias shape");
            finite(v,name);
        }
    }
    void forces(cudaStream_t stream) {
        if(valid && torch::equal(snapshot_r,a.at("r")) && torch::equal(snapshot_h,a.at("h")))return;
        stage("neighbors",[&]{neighbors->prepare();});
        stage("sampling_pairs",[&]{neighbors->select();});
        auto c=neighbors->candidates();
        stage("nep",[&]{if(nep(engine,ptr("r"),c[1].data_ptr<int>(),reinterpret_cast<const long long*>(c[3].data_ptr<int64_t>()),
               reinterpret_cast<const long long*>(c[2].data_ptr<int64_t>()),ptr("h"),neighbors->max_neighbors()))
            throw std::runtime_error(error());});
        ++calls;
        stage("nep_reduce",[&]{graphs[4]->launch(stream);}); // Original CuPy energy/virial reductions.
        auto pairs=neighbors->packet();
        input["side_array"]=pairs[0];input["pair_mask"]=pairs[1];input["pair_count"]=pairs[2];
        stage("sampling_model",[&]{current=active_umbrella?active_umbrella->evaluate():model->evaluate(input);});
        stage("sampling_validate",[&]{validate_output();});
        stage("bias_addition",[&]{a.at("force").copy_(a.at("physical_force")+current.at("forces"));
        a.at("virial").copy_(a.at("physical_virial")+current.at("virial").index_select(0,order).view({3,3}));
        finite(a.at("force"),"physical/bias force");finite(a.at("virial"),"physical/bias virial");
        });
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
        double pdof,int plen,std::vector<double> umbrella):a(std::move(arrays)),input(std::move(inputs)),graphs(std::move(segments)),neighbors(neighbor),
        kt(temperature),dof(thermal_dof),units(conversion),pressure_dof(pdof),chain_length(plen) {
        if(bridge.size()!=3 || axes.size()!=3 || (graphs.size()!=5 && graphs.size()!=6))throw std::invalid_argument("Invalid resident program packet");
        flow.n=a.at("r").size(0);flow.dt=dt;flow.half_dt=dt*.5;flow.force_scale=scale;flow.count=0;
        for(int k=0;k<3;++k){flow.axes[k]=axes[k];if(axes[k]>=0)++flow.count;}
        for(auto& item:a)if(!item.second.is_cuda() || item.second.device()!=a.at("r").device())throw std::invalid_argument("Resident tensors must share a CUDA device");
        nep=reinterpret_cast<Nep>(bridge[0]);error=reinterpret_cast<Error>(bridge[1]);engine=reinterpret_cast<void*>(bridge[2]);
        if(std::getenv("PYDYN_CUDA_TRACE")){
            nvtx_library=dlopen("libnvToolsExt.so.1",RTLD_NOW|RTLD_LOCAL);
            if(nvtx_library){push=reinterpret_cast<int(*)(const char*)>(dlsym(nvtx_library,"nvtxRangePushA"));pop=reinterpret_cast<int(*)()>(dlsym(nvtx_library,"nvtxRangePop"));}
        }

        order=torch::tensor({0,3,4,6,1,5,7,8,2},a.at("r").options().dtype(torch::kInt64));
        input["positions"]=a.at("r");input["cell"]=a.at("h");
        auto packet=neighbors->packet();input["side_array"]=packet[0];input["pair_mask"]=packet[1];input["pair_count"]=packet[2];
        if(!umbrella.empty()) {
            if(umbrella.size()!=2)throw std::invalid_argument("Invalid umbrella specialization");
            active_umbrella=std::make_unique<ActiveUmbrella>(a.at("r"),a.at("h"),packet[0],packet[2],umbrella[0],umbrella[1]);
        } else {
            model=std::make_unique<ScriptRunner>(artifact,a.at("r").device().index());
            py::gil_scoped_release no_gil;model->prepare_capture(input);
        }
    }
    ~ResidentProgram(){if(nvtx_library)dlclose(nvtx_library);}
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
                stage("barostat_chain",[&]{barostat(stream);});stage("thermostat",[&]{graphs[0]->launch(stream);});
                forces(stream);stage("barostat_drive",[&]{graphs[2]->launch(stream);});
                stage("npt_first",[&]{launch_flow(flow,1,ptr("p"),ptr("r"),ptr("force"),ptr("m"),ptr("box_p"),ptr("W"),ptr("p"),ptr("r"),stream);});
                stage("box",[&]{launch_flow(flow,0,ptr("h"),ptr("r"),nullptr,ptr("m"),ptr("box_p"),ptr("W"),ptr("h"),nullptr,stream);});
                valid=false;forces(stream);
                stage("npt_second",[&]{launch_flow(flow,2,ptr("p"),ptr("r"),ptr("force"),ptr("m"),ptr("box_p"),ptr("W"),ptr("p"),nullptr,stream);});
                stage("barostat_drive",[&]{graphs[3]->launch(stream);});
                stage("thermostat",[&]{graphs[1]->launch(stream);});stage("barostat_chain",[&]{barostat(stream);});
                if(graphs.size()==6)stage("constraints",[&]{graphs[5]->launch(stream);});
                clock+=flow.dt;++steps;
                // A second validation at commit is intentional; no validity cache.
                stage("commit",[&]{validate_output();
                if(!torch::equal(snapshot_r,a.at("r")) || !torch::equal(snapshot_h,a.at("h")))throw std::runtime_error("Unnotified resident geometry mutation");
                ++committed;});
            }
        } catch(...) {failed=true;throw;}
    }
    Packet values() const {Packet out;for(auto& item:current)out[item.first]=item.second.clone();return out;}
    int64_t step_count()const{return steps;}int64_t committed_step()const{return committed;}
    double time()const{return clock;}double last_time()const{return last_clock;}int64_t force_calls()const{return calls;}
};
void bind_resident_program(py::module_& m) {
    py::class_<ResidentProgram>(m,"ResidentProgram")
      .def(py::init<std::map<std::string,torch::Tensor>,std::map<std::string,torch::Tensor>,std::vector<std::shared_ptr<DeviceGraph>>,
         std::shared_ptr<NativeNeighbors>,py::bytes,std::vector<uintptr_t>,std::vector<int>,double,double,double,double,double,double,int,std::vector<double>>())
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
