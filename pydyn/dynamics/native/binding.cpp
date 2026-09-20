#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "flow.h"
#include <limits>
namespace py = pybind11;

class Executor {
    py::object cp, array_type, dtype, empty;
    FlowConfig cfg;
    uint64_t launches = 0;
    bool valid(const py::object& a, const py::tuple& shape, int device) const {
        return Py_TYPE(a.ptr()) == reinterpret_cast<PyTypeObject*>(array_type.ptr())
            && py::object(a.attr("dtype")).equal(dtype) && py::object(a.attr("shape")).equal(shape)
            && py::cast<bool>(a.attr("flags").attr("c_contiguous"))
            && py::cast<int>(a.attr("device").attr("id")) == device;
    }
    static double* ptr(const py::object& a) {
        return reinterpret_cast<double*>(py::cast<uintptr_t>(a.attr("data").attr("ptr")));
    }
public:
    Executor(int64_t n, const std::vector<int>& axes, double dt, double scale)
        : cp(py::module_::import("cupy")), array_type(cp.attr("ndarray")),
          dtype(cp.attr("dtype")("float64")), empty(cp.attr("empty")) {
        if (n < 1 || n > std::numeric_limits<int>::max()/3 || axes.size()!=3)
            throw py::value_error("Unsupported native NPT size/axes");
        int count=0;
        for(int i=0;i<3;++i) {
            if(axes[i] != -1 && axes[i] != count++)
                throw py::value_error("Expected ordered normal axes");
            cfg.axes[i]=axes[i];
        }
        if(!count) throw py::value_error("Empty axes");
        cfg.count=count; cfg.n=n; cfg.dt=dt; cfg.half_dt=dt*.5; cfg.force_scale=scale;
    }
    uint64_t launch_count() const { return launches; }
    py::object run(const py::object& state, const py::object& chain,
                   const py::object& force, int mode, bool inplace=false) {
        int device;
        auto status=cudaGetDevice(&device);
        if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        auto r=state.attr("r"), p=state.attr("p"), mass=state.attr("m"), box=state.attr("box");
        auto bp=chain.attr("box_p"), w=chain.attr("W");
        py::tuple atoms=py::make_tuple(cfg.n,3), cell=py::make_tuple(3,3), components=py::make_tuple(cfg.count);
        // Check all inputs before allocation/launch. Unsupported storage returns
        // None; no state or borrowed force has been changed on this path.
        if(py::cast<int64_t>(state.attr("N"))!=cfg.n || !valid(r,atoms,device)
            || !valid(p,atoms,device) || !valid(mass,py::make_tuple(cfg.n),device)
            || !valid(box,cell,device) || !valid(bp,components,device)
            || !valid(w,components,device) || (mode!=0 && !valid(force,atoms,device)))
            return py::none();
        py::object out=inplace?(mode==0?box:p):empty(mode==0?cell:atoms,dtype);
        py::object out_r=mode==1?(inplace?r:empty(atoms,dtype)):py::none();
        auto stream=reinterpret_cast<cudaStream_t>(py::cast<uintptr_t>(cp.attr("cuda").attr("get_current_stream")().attr("ptr")));
        launch_flow(cfg,mode,ptr(mode==0?box:p),ptr(r),mode==0?nullptr:ptr(force),
                    ptr(mass),ptr(bp),ptr(w),ptr(out),mode==1?ptr(out_r):nullptr,stream);
        ++launches;
        if(mode==1) return py::make_tuple(out,out_r);
        return out;
    }
};
void bind_chains(py::module_&);
void bind_capture_blas(py::module_&);
void bind_device_graph(py::module_&);
PYBIND11_MODULE(_native_npt,m) {
    bind_chains(m);
    bind_capture_blas(m);
    bind_device_graph(m);
    py::class_<Executor>(m,"Executor")
      .def(py::init<int64_t,const std::vector<int>&,double,double>())
      .def_property_readonly("launch_count", &Executor::launch_count)
      .def("flow_into",[](Executor& e,py::object s,py::object b,py::object f){return e.run(s,b,f,1,true);})
      .def("box_into",[](Executor& e,py::object s,py::object b){return e.run(s,b,py::none(),0,true);})
      .def("momentum_into",[](Executor& e,py::object s,py::object b,py::object f){return e.run(s,b,f,2,true);})
      .def("flow",[](Executor& e,py::object s,py::object b,py::object f){return e.run(s,b,f,1);})
      .def("box",[](Executor& e,py::object s,py::object b){return e.run(s,b,py::none(),0);})
      .def("momentum",[](Executor& e,py::object s,py::object b,py::object f){return e.run(s,b,f,2);});
}
