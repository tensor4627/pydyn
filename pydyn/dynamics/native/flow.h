#pragma once
#include <cuda_runtime.h>
#include <cstdint>
struct FlowConfig {
    int axes[3], count;
    int64_t n;
    double half_dt, dt, force_scale;
};
void launch_flow(const FlowConfig&, int, const double*, const double*, const double*,
                 const double*, const double*, const double*, double*, double*, cudaStream_t);
void launch_parameters(double*,double*,double*,double,double,double,const double*,cudaStream_t);
