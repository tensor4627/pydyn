// SPDX-License-Identifier: GPL-3.0-or-later
// Thin device-memory bridge to GPUMD; built against an external source snapshot.
#include <cstring>
#include <stdexcept>
#include <string>
#include "force/nep.cuh"

namespace {
thread_local std::string last_error;
struct Engine {
  int n;
  NEP nep;
  Box box;
  GPU_Vector<int> types;
  GPU_Vector<double> positions, energy, forces, virial;
  Engine(const char* path, int count) : n(count), nep(path, count), types(count),
    positions(3*count), energy(count), forces(3*count), virial(9*count) {
    nep.N1 = 0;
    nep.N2 = count;
  }
};
__global__ void pack(int n, const double* r, double* out, Box box) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = r[3*i], y = r[3*i+1], z = r[3*i+2];
  double a = box.cpu_h[9]*x + box.cpu_h[10]*y + box.cpu_h[11]*z;
  double b = box.cpu_h[12]*x + box.cpu_h[13]*y + box.cpu_h[14]*z;
  double c = box.cpu_h[15]*x + box.cpu_h[16]*y + box.cpu_h[17]*z;
  a = box.pbc_x ? floor(a) : 0;
  b = box.pbc_y ? floor(b) : 0;
  c = box.pbc_z ? floor(c) : 0;
  out[i] = x - box.cpu_h[0]*a - box.cpu_h[1]*b - box.cpu_h[2]*c;
  out[n+i] = y - box.cpu_h[3]*a - box.cpu_h[4]*b - box.cpu_h[5]*c;
  out[2*n+i] = z - box.cpu_h[6]*a - box.cpu_h[7]*b - box.cpu_h[8]*c;
}
}
extern "C" {
const char* pydyn_nep_error() { return last_error.c_str(); }
void* pydyn_nep_create(const char* path, int n) {
  try { return new Engine(path, n); }
  catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}
void pydyn_nep_destroy(void* ptr) { delete static_cast<Engine*>(ptr); }
int pydyn_nep_configure(void* ptr, const double* cell, const int* pbc, const int* types) {
  try {
    auto& e = *static_cast<Engine*>(ptr);
    for (int i=0; i<3; ++i) for (int j=0; j<3; ++j)
      e.box.cpu_h[3*i+j] = cell[3*j+i];
    e.box.pbc_x=pbc[0]; e.box.pbc_y=pbc[1]; e.box.pbc_z=pbc[2];
    e.box.get_inverse();
    e.box.set_is_orthogonal();
    e.types.copy_from_host(types);
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
void* pydyn_nep_buffer(void* ptr, int which) {
  auto& e = *static_cast<Engine*>(ptr);
  if (which==0) return e.energy.data();
  if (which==1) return e.forces.data();
  return e.virial.data();
}
int pydyn_nep_compute(void* ptr, const double* r) {
  try {
    auto& e = *static_cast<Engine*>(ptr);
    pack<<<(e.n+127)/128,128>>>(e.n,r,e.positions.data(),e.box);
    e.energy.fill(0.0); e.forces.fill(0.0); e.virial.fill(0.0);
    e.nep.compute(e.box,e.types,e.positions,e.energy,e.forces,e.virial);
    CHECK(cudaGetLastError());
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
}
