#include <pybind11/pybind11.h>
#include "graph.h"
namespace py=pybind11;
void bind_device_graph(py::module_& m) {
    py::class_<DeviceGraph,std::shared_ptr<DeviceGraph>>(m,"DeviceGraph")
        .def(py::init<>()).def("begin",&DeviceGraph::begin).def("end",&DeviceGraph::end)
        .def_property_readonly("stream_ptr",&DeviceGraph::stream_ptr)
        .def("launch",[](DeviceGraph& g,py::object stream) {
            g.launch(reinterpret_cast<cudaStream_t>(py::cast<uintptr_t>(stream.attr("ptr"))));
        },py::arg("stream"));
}
