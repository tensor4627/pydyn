#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
inline void check_chain_launch() {
 auto error=cudaGetLastError();
 if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void launch_terms(const double*,const double*,double*,int64_t,cudaStream_t);
void launch_scale(double*,const double*,int64_t,cudaStream_t);
void launch_chain(double*,double*,const double*,const double*,double*,int,double,double,double,double,cudaStream_t);
void launch_barostat(double*,double*,const double*,double*,const double*,int,int,double,double,const double*,int,cudaStream_t);

void launch_scale_terms(double*,const double*,const double*,double*,int64_t,cudaStream_t);

void launch_chain_device(double*,double*,const double*,const double*,double*,int,const double*,double,cudaStream_t);
