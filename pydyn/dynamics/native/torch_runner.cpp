#include "torch_runner.h"
#include "active_umbrella.h"
#include <cuda_runtime.h>
void bind_native_neighbors(py::module_&);
void bind_resident_program(py::module_&);
PYBIND11_MODULE(_native_device,m) {
    py::class_<ActiveUmbrella>(m,"ActiveUmbrella")
        .def(py::init<torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double,double>())
        .def("evaluate",[](ActiveUmbrella& runner){auto out=runner.evaluate();for(auto& item:out)item.second=item.second.clone();return out;});
    bind_native_neighbors(m);
    bind_resident_program(m);
    m.attr("torch_version")=TORCH_VERSION;
    m.attr("cuda_version")=CUDART_VERSION;
    m.attr("cxx11_abi")=bool(_GLIBCXX_USE_CXX11_ABI);
    py::class_<ScriptRunner>(m,"ScriptRunner")
        .def(py::init<py::bytes,int>())
        .def("evaluate",&ScriptRunner::evaluate,py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("call_count",&ScriptRunner::call_count);
}
