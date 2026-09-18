// SPDX-License-Identifier: GPL-3.0-or-later
// Device adaptation of GPUMD model/box.cu and force/nep.cu box algebra.
// Copyright 2017 Zheyong Fan and GPUMD development team (original formulas).
#pragma once
#include <climits>
#include <cmath>

template <typename T>
__device__ void pydyn_inverse(T* h) {
  h[9] = h[4]*h[8] - h[5]*h[7];
  h[10] = h[2]*h[7] - h[1]*h[8];
  h[11] = h[1]*h[5] - h[2]*h[4];
  h[12] = h[5]*h[6] - h[3]*h[8];
  h[13] = h[0]*h[8] - h[2]*h[6];
  h[14] = h[2]*h[3] - h[0]*h[5];
  h[15] = h[3]*h[7] - h[4]*h[6];
  h[16] = h[1]*h[6] - h[0]*h[7];
  h[17] = h[0]*h[4] - h[1]*h[3];
  double det = h[0]*(h[4]*h[8]-h[5]*h[7]) +
               h[1]*(h[5]*h[6]-h[3]*h[8]) +
               h[2]*(h[3]*h[7]-h[4]*h[6]);
  for (int i=9; i<18; ++i) h[i] /= det;
}

__global__ void pydyn_update_device_box(
  const double* cell, int px, int py, int pz, double rc, double bin_width,
  Box* box, NEP::ExpandedBox* expanded, int* control) {
  // control: error, small-box route, three integer cell-list dimensions.
  for (int i=0; i<5; ++i) control[i] = 0;
  box->pbc_x = px; box->pbc_y = py; box->pbc_z = pz;
  box->pydyn_device_box = nullptr;
  expanded->pydyn_device_box = nullptr;
  double* h = box->cpu_h; // GPUMD field name; this instance resides on GPU.
  for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) {
    double value = cell[3*j+i];
    if (!isfinite(value)) { control[0] = 1; return; }
    h[3*i+j] = value;
  }
  double det = h[0]*(h[4]*h[8]-h[5]*h[7]) +
               h[1]*(h[5]*h[6]-h[3]*h[8]) +
               h[2]*(h[3]*h[7]-h[4]*h[6]);
  if (!isfinite(det) || det <= 0) { control[0] = 1; return; }
  pydyn_inverse(h);
  for (int i=0; i<18; ++i) {
    if (!isfinite(h[i])) { control[0] = 1; return; }
    box->float_h[i] = h[i];
  }
  box->is_orthogonal = h[1]==0 && h[2]==0 && h[3]==0 && h[5]==0 && h[6]==0 && h[7]==0;
  double thickness[3];
  int periodic[3] = {px, py, pz};
  for (int d=0; d<3; ++d) {
    // 1 / norm(row_d(H^-1)) equals volume / face area.
    double a=h[9+3*d], b=h[10+3*d], c=h[11+3*d];
    thickness[d] = 1.0 / sqrt(a*a+b*b+c*c);
    double bins = periodic[d] ? floor(thickness[d]/bin_width) : 1;
    double cells = periodic[d] ? ceil(2.0*rc/thickness[d]) : 1;
    if (!isfinite(cells) || cells > INT_MAX || !isfinite(bins) || bins > INT_MAX) {
      control[0] = 3; return;
    }
    control[d+2] = (int)bins;
    expanded->num_cells[d] = (int)cells;
    if (periodic[d] && thickness[d] <= 2.5*(rc+1.0)) control[1] = 1;
  }
  box->thickness_x=thickness[0]; box->thickness_y=thickness[1]; box->thickness_z=thickness[2];
  if (control[1]) {
    if (thickness[0]>10*rc || thickness[1]>10*rc || thickness[2]>10*rc) {
      control[0]=2; return;
    }
    for (int i=0; i<3; ++i) for (int j=0; j<3; ++j)
      expanded->h[3*i+j] = h[3*i+j] * expanded->num_cells[j];
    pydyn_inverse(expanded->h);
  } else if (control[2]<1 || control[3]<1 || control[4]<1 ||
             double(control[2])*control[3]*control[4]>INT_MAX) {
    control[0]=3;
  }
}
