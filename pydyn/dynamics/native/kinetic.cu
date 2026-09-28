#include "chains.h"
// Compile this translation unit with default FMA flags, exactly as CuPy power.
__global__ void kinetic_terms(const double* p,const double* m,double* out,int64_t size) {
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(i<size) out[i]=pow(p[i],2.0)/m[i/3];
}
void launch_terms(const double* p,const double* m,double* out,int64_t size,cudaStream_t stream) {
 kinetic_terms<<<(size+255)/256,256,0,stream>>>(p,m,out,size);
 check_chain_launch();
}

// Publish exactly rounded momenta and form the next substep's kinetic terms.
// The CuPy reduction remains a separate, unchanged operation.
__global__ void scale_and_terms(double* p, const double* factor, const double* m,
                               double* terms, int64_t size) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        double updated = __dmul_rn(p[i], factor[0]);
        p[i] = updated;
        terms[i] = pow(updated, 2.0) / m[i/3];
    }
}
void launch_scale_terms(double* p, const double* factor, const double* m,
                        double* terms, int64_t size, cudaStream_t stream) {
    scale_and_terms<<<(size+255)/256,256,0,stream>>>(p,factor,m,terms,size);
    check_chain_launch();
}
