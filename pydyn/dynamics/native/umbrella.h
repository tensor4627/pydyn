#pragma once
#include <cuda_runtime.h>
#include <cstdint>
void launch_umbrella(int64_t n, int blocks, const double* r, const double* h,
    const int64_t* pairs, const int64_t* count, double center, double stiffness,
    double* inverse, double* partial, double* coefficient, double* cv, double* bias,
    double* force, double* virial, cudaStream_t stream);
