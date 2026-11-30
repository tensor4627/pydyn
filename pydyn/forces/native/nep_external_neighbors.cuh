// SPDX-License-Identifier: GPL-3.0-or-later
// Convert PyDyn's full directed CSR/image offsets to GPUMD NEP's SoA planes.
#pragma once
template<bool integer_images, bool multiple_cells = false>
__global__ void pydyn_pack_neighbors(
  int n, int capacity, NEP::ParaMB params, const int* types,
  const double* positions, const int* neighbors, const long long* rows,
  const double* offsets, const long long* images, const double* cells, const int* replicas,
  int* nr, int* jr, int* na, int* ja, float* vectors) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n) return;
  const double* cell = multiple_cells ? cells + 9LL*replicas[i] : cells;
  int radial = 0, angular = 0, stride = n*capacity;
  for (long long e=rows[i]; e<rows[i+1]; ++e) {
    int j = neighbors[e];
    double offset[3];
    for (int k=0; k<3; ++k) {
      // Match the FP64, non-FMA Cartesian image conversion in image_geometry.
      if (integer_images)
        offset[k] = __dadd_rn(__dadd_rn(__dmul_rn((double)images[3*e],cell[k]),
          __dmul_rn((double)images[3*e+1],cell[3+k])),
          __dmul_rn((double)images[3*e+2],cell[6+k]));
      else offset[k] = offsets[3*e+k];
    }
    float x = (positions[3*j]-positions[3*i]) + offset[0];
    float y = (positions[3*j+1]-positions[3*i+1]) + offset[1];
    float z = (positions[3*j+2]-positions[3*i+2]) + offset[2];
    float d2 = x*x+y*y+z*z;
    float rr = (params.rc_radial[types[i]]+params.rc_radial[types[j]])*.5f;
    float ra = (params.rc_angular[types[i]]+params.rc_angular[types[j]])*.5f;
    if (d2 < rr*rr) {
      int slot = i + n*radial++;
      jr[slot]=j; vectors[slot]=x; vectors[stride+slot]=y; vectors[2*stride+slot]=z;
    }
    if (d2 < ra*ra) {
      int slot = i + n*angular++;
      ja[slot]=j; vectors[3*stride+slot]=x; vectors[4*stride+slot]=y; vectors[5*stride+slot]=z;
    }
  }
  nr[i]=radial; na[i]=angular;
}
