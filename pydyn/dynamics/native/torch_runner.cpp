#include "torch_runner.h"
#include <cuda_runtime.h>
void bind_native_neighbors(py::module_&);
void bind_resident_program(py::module_&);
PYBIND11_MODULE(_native_device,m) {
    bind_native_neighbors(m);
    bind_resident_program(m);
    m.attr("torch_version")=TORCH_VERSION;
    m.attr("cuda_version")=CUDART_VERSION;
    m.attr("cxx11_abi")=bool(_GLIBCXX_USE_CXX11_ABI);
    py::class_<ScriptRunner>(m,"ScriptRunner")
        .def(py::init<py::bytes,int,std::vector<std::string>>(),
             py::arg("artifact"),py::arg("device"),py::arg("output_fields")=std::vector<std::string>{})
        .def("evaluate",&ScriptRunner::evaluate,py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("call_count",&ScriptRunner::call_count);
}
