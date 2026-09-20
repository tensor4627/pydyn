#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "chains.h"
namespace py=pybind11;
class ChainExecutor {
 py::object cp,type,dtype,empty,sum,dts;
 py::list captured_storage;
 py::tuple atom_shape,mass_shape,chain_shape;
 std::vector<double> times;
 int64_t atoms;
 int length;
 uint64_t calls=0;
 static double* ptr(const py::object& a) {return reinterpret_cast<double*>(py::cast<uintptr_t>(a.attr("data").attr("ptr")));}
 bool valid(const py::object& a,const py::tuple& shape,int device) {
  return Py_TYPE(a.ptr())==reinterpret_cast<PyTypeObject*>(type.ptr())
   && py::object(a.attr("dtype")).equal(dtype) && py::object(a.attr("shape")).equal(shape)
   && py::cast<bool>(a.attr("flags").attr("c_contiguous"))
   && py::cast<int>(a.attr("device").attr("id"))==device;
 }
 cudaStream_t stream() {return reinterpret_cast<cudaStream_t>(py::cast<uintptr_t>(cp.attr("cuda").attr("get_current_stream")().attr("ptr")));}
 int device() {int d;auto e=cudaGetDevice(&d);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));return d;}
public:
 ChainExecutor(int64_t n,int chain,std::vector<double> dt):cp(py::module_::import("cupy")),
 type(cp.attr("ndarray")),dtype(cp.attr("dtype")("float64")),empty(cp.attr("empty")),sum(cp.attr("sum")),
 atom_shape(py::make_tuple(n,3)),mass_shape(py::make_tuple(n)),chain_shape(py::make_tuple(chain+1)),times(dt),atoms(n),length(chain) {
  if(n<1 || n>(INT32_MAX/3) || chain<1 || chain>1024 || dt.empty() || dt.size()>3072)throw py::value_error("Unsupported chain dimensions");
  dts=cp.attr("asarray")(times,dtype);
 }
 uint64_t call_count() const {return calls;}
 bool thermostat(py::object state,py::object chain,double dof,double kt,double units,py::object parameters=py::none()) {
  auto p=state.attr("p"),m=state.attr("m"),eta=chain.attr("eta"),q=chain.attr("Q"),pe=chain.attr("p_eta");int dev=device();
  if(py::cast<int64_t>(state.attr("N"))!=atoms || !valid(p,atom_shape,dev) || !valid(m,mass_shape,dev)
    || !valid(eta,chain_shape,dev) || !valid(q,chain_shape,dev) || !valid(pe,chain_shape,dev))return false;
  if(!parameters.is_none() && !valid(parameters,py::make_tuple(3),dev))return false;
  if(!parameters.is_none())captured_storage=py::list();
  // Per-call/current-stream scratch, reused only inside this validated call.
  py::object terms=empty(atom_shape,dtype),factor=empty(py::tuple(),dtype);auto st=stream();
  if(!parameters.is_none()){captured_storage.append(terms);captured_storage.append(factor);}
  launch_terms(ptr(p),ptr(m),ptr(terms),3*atoms,st);
  for(size_t step=0; step<times.size(); ++step) {
   double dt=times[step];
   py::object kinetic=sum(terms); // Preserve CuPy's reduction implementation/order.
   if(parameters.is_none())
    launch_chain(ptr(eta),ptr(pe),ptr(q),ptr(kinetic),ptr(factor),length,dof,kt,dt,units,st);
   else {
    captured_storage.append(kinetic);
    launch_chain_device(ptr(eta),ptr(pe),ptr(q),ptr(kinetic),ptr(factor),length,ptr(parameters),dt,st);
   }
   if(step+1<times.size())
    launch_scale_terms(ptr(p),ptr(factor),ptr(m),ptr(terms),3*atoms,st);
   else
    launch_scale(ptr(p),ptr(factor),3*atoms,st);
  }
  ++calls;return true;
 }
 bool barostat(py::object chain,double kt) {
  py::object xi=chain.attr("xi"),px=chain.attr("p_xi"),mass=chain.attr("R"),bp=chain.attr("box_p"),w=chain.attr("W");int dev=device();
  if(!valid(xi,chain_shape,dev)||!valid(px,chain_shape,dev)||!valid(mass,chain_shape,dev))return false;
  if(Py_TYPE(bp.ptr())!=reinterpret_cast<PyTypeObject*>(type.ptr()))return false;
  py::tuple shape=bp.attr("shape");if(shape.size()!=1)return false;
  int count=py::cast<int>(shape[0]);if(count<1 || count>3 || !valid(bp,shape,dev)||!valid(w,shape,dev)
    || py::cast<int>(dts.attr("device").attr("id"))!=dev)return false;
  launch_barostat(ptr(xi),ptr(px),ptr(mass),ptr(bp),ptr(w),length,count,
    py::cast<double>(chain.attr("pressure_dof")),kt,ptr(dts),times.size(),stream());
  ++calls;return true;
 }
};
void bind_chains(py::module_& m) {
 py::class_<ChainExecutor>(m,"ChainExecutor").def(py::init<int64_t,int,std::vector<double>>())
  .def("thermostat",&ChainExecutor::thermostat,py::arg("state"),py::arg("chain"),py::arg("dof"),py::arg("kt"),py::arg("units"),py::arg("parameters")=py::none()).def("barostat",&ChainExecutor::barostat)
  .def_property_readonly("call_count",&ChainExecutor::call_count);
}
