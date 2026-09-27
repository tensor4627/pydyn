#include "flow.h"
#include <stdexcept>
#include <string>

// Each block computes the same ordered FP64 coefficients. This trades a small
// amount of repeated scalar arithmetic for one launch and no coefficient array.
__global__ void advance(FlowConfig cfg, int mode, const double* x, const double* r,
        const double* f, const double* mass, const double* bp, const double* w,
        double* out, double* out_r, int64_t size) {
    __shared__ double c[12];
    int axis = threadIdx.x;
    if (axis < 3) {
        int index = cfg.axes[axis];
        double rate = index < 0 ? 0.0 : bp[index] / w[index];
        double correction = 0.0;
        for (int k=0; k<cfg.count; ++k) correction += bp[k] / w[k];
        correction /= (double)(cfg.count * cfg.n);
        double z = -(rate + correction) * cfg.half_dt;
        c[axis] = exp(z);
        c[3+axis] = fabs(z)<1e-12 ? 1.0+z/2.0+z*z/6.0 : expm1(z)/z;
        z = rate * cfg.dt;
        c[6+axis] = exp(z);
        c[9+axis] = fabs(z)<1e-12 ? 1.0+z/2.0+z*z/6.0 : expm1(z)/z;
    }
    __syncthreads();
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    axis = i % 3;
    if (mode == 0) {
        out[i] = x[i] * c[6+axis];
    } else if (mode == 3) {
        double pos = r[i] * c[6+axis];
        double b = x[i] / mass[i/3];
        pos += (cfg.dt * b) * c[9+axis];
        out[i] = pos;
    } else {
        double p = x[i] * c[axis];
        double b = cfg.force_scale * f[i];
        p += (cfg.half_dt * b) * c[3+axis];
        out[i] = p;
        if (mode == 1) {
            double pos = r[i] * c[6+axis];
            b = p / mass[i/3];
            pos += (cfg.dt * b) * c[9+axis];
            out_r[i] = pos;
        }
    }
}
void launch_flow(const FlowConfig& cfg, int mode, const double* x, const double* r,
        const double* f, const double* mass, const double* bp, const double* w,
        double* out, double* out_r, cudaStream_t stream) {
    int64_t size = mode == 0 ? 9 : 3 * cfg.n;
    advance<<<(size+255)/256,256,0,stream>>>(cfg,mode,x,r,f,mass,bp,w,out,out_r,size);
    auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(std::string("Native NPT launch: ")+cudaGetErrorString(error));
}

struct RuntimeParameters {double t[6];};
__global__ void resident_parameters(double* first,double* second,double* stress,double dof,double kt,double units,RuntimeParameters p) {
    first[0]=second[0]=dof;first[1]=second[1]=kt;first[2]=second[2]=units;
    for(int i=0;i<6;++i)stress[i]=p.t[i];
}
void launch_parameters(double* a,double* b,double* stress,double dof,double kt,double units,const double* values,cudaStream_t stream) {
    RuntimeParameters p;for(int i=0;i<6;++i)p.t[i]=values[i];
    resident_parameters<<<1,1,0,stream>>>(a,b,stress,dof,kt,units,p);
    auto status=cudaGetLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
