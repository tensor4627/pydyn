#include <pybind11/pybind11.h>
#include "graph.h"
#include "instruction_cursor.h"
#include <pybind11/stl.h>
#include <vector>
namespace py=pybind11;
// Slots >= 0 submit graphs; negative slots return an opaque boundary ID.
class ResumableProgram {
    std::vector<std::shared_ptr<DeviceGraph>> graphs;
    std::vector<int> code;
    InstructionCursor cursor;
    bool finished=true;
    std::size_t dispatches=0;
public:
    ResumableProgram(std::vector<std::shared_ptr<DeviceGraph>> g,std::vector<int> c):graphs(std::move(g)),code(std::move(c)){
        if(code.empty() || code.size()>4096)throw std::invalid_argument("Invalid instruction count");
        for(int slot:code)if(slot>=static_cast<int>(graphs.size()))throw std::invalid_argument("Invalid graph slot");
    }
    void begin(){if(!finished)throw std::runtime_error("Incomplete instruction step");cursor.reset();finished=false;}
    int resume(uintptr_t raw){
        if(finished)throw std::runtime_error("Begin a step before resuming");
        auto stream=reinterpret_cast<cudaStream_t>(raw);
        finished=cursor.resume(code,[&](int slot){
            if(slot<0)return false;
            graphs[slot]->launch(stream);++dispatches;return true;
        });
        return finished ? -1 : -code[cursor.position()]-1;
    }
    void acknowledge(){cursor.acknowledge();}
    void fail(){cursor.fail();}
    std::size_t position()const{return cursor.position();}
    std::size_t count()const{return dispatches;}
};
void bind_device_graph(py::module_& m) {
    m.attr("instruction_cursor_abi")=1;
    py::class_<ResumableProgram>(m,"ResumableProgram")
        .def(py::init<std::vector<std::shared_ptr<DeviceGraph>>,std::vector<int>>())
        .def("begin",&ResumableProgram::begin)
        .def("resume",&ResumableProgram::resume,py::call_guard<py::gil_scoped_release>())
        .def("acknowledge",&ResumableProgram::acknowledge).def("fail",&ResumableProgram::fail)
        .def_property_readonly("position",&ResumableProgram::position)
        .def_property_readonly("instruction_dispatches",&ResumableProgram::count);

    py::class_<DeviceGraph,std::shared_ptr<DeviceGraph>>(m,"DeviceGraph")
        .def(py::init<>()).def("begin",&DeviceGraph::begin).def("end",&DeviceGraph::end).def("synchronize",&DeviceGraph::synchronize)
        .def_property_readonly("stream_ptr",&DeviceGraph::stream_ptr)
        .def("wait",[](DeviceGraph& g,py::object stream) {
            g.wait(reinterpret_cast<cudaStream_t>(py::cast<uintptr_t>(stream.attr("ptr"))));
        },py::arg("stream"))
        .def("launch",[](DeviceGraph& g,py::object stream) {
            g.launch(reinterpret_cast<cudaStream_t>(py::cast<uintptr_t>(stream.attr("ptr"))));
        },py::arg("stream"));
}
