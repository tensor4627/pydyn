#include "chains.h"

__device__ void kick(double* p, const double* mass, int j,
                     double kinetic, double dof, double kt, double dt) {
    double scale = exp(-(dt / 4.0) * p[j+1] / mass[j+1]);
    p[j] *= scale;
    double force = j == 0 ? kinetic - dof * kt : p[j-1]*p[j-1]/mass[j-1] - kt;
    p[j] += (dt / 2.0) * force;
    p[j] *= scale;
}
extern "C" __global__ void chain_step(double* q, double* p, const double* mass,
    const double* kinetic, double* factor, int n, double dof, double kt, double dt, double kinetic_scale) {
    double ke = kinetic[0] * kinetic_scale;
    for (int j=n-1; j>=0; --j) kick(p, mass, j, ke, dof, kt, dt);
    for (int j=0; j<=n; ++j) q[j] += dt * p[j] / mass[j];
    double scale = exp(-dt * p[0] / mass[0]);
    ke *= scale * scale;
    factor[0] = scale;
    for (int j=0; j<n; ++j) kick(p, mass, j, ke, dof, kt, dt);
}
extern "C" __global__ void chain_step_device(double* q, double* p, const double* mass,
    const double* kinetic, double* factor, int n, const double* parameters, double dt) {
    double dof=parameters[0], kt=parameters[1], kinetic_scale=parameters[2];
    double ke = kinetic[0] * kinetic_scale;
    for (int j=n-1; j>=0; --j) kick(p, mass, j, ke, dof, kt, dt);
    for (int j=0; j<=n; ++j) q[j] += dt * p[j] / mass[j];
    double scale = exp(-dt * p[0] / mass[0]);
    ke *= scale * scale;
    factor[0] = scale;
    for (int j=0; j<n; ++j) kick(p, mass, j, ke, dof, kt, dt);
}
__device__ void barostat_substep(double* q, double* p, const double* mass,
    double* box_p, const double* w, int n, int count, double dof, double kt, double dt) {
    double ke = 0.0;
    for (int k=0; k<count; ++k) ke += box_p[k]*box_p[k]/w[k];
    for (int j=n-1; j>=0; --j) kick(p, mass, j, ke, dof, kt, dt);
    for (int j=0; j<=n; ++j) q[j] += dt * p[j] / mass[j];
    double scale = exp(-dt * p[0] / mass[0]);
    ke = 0.0;
    for (int k=0; k<count; ++k) {
        box_p[k] *= scale;
        ke += box_p[k]*box_p[k]/w[k];
    }
    for (int j=0; j<n; ++j) kick(p, mass, j, ke, dof, kt, dt);
}

__global__ void barostat_loop(double* q,double* p,const double* mass,double* bp,
 const double* w,int n,int count,double dof,double kt,const double* dts,int steps) {
 for(int s=0;s<steps;++s) barostat_substep(q,p,mass,bp,w,n,count,dof,kt,dts[s]);
}
__global__ void scale_atomic(double* p,const double* factor,int64_t size) {
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(i<size) p[i]*=factor[0];
}
void launch_barostat(double* q,double* p,const double* mass,double* bp,const double* w,
 int n,int count,double dof,double kt,const double* dts,int steps,cudaStream_t stream) {
 barostat_loop<<<1,1,0,stream>>>(q,p,mass,bp,w,n,count,dof,kt,dts,steps);
 check_chain_launch();
}
void launch_chain(double* q,double* p,const double* mass,const double* kinetic,double* factor,
 int n,double dof,double kt,double dt,double units,cudaStream_t stream) {
 chain_step<<<1,1,0,stream>>>(q,p,mass,kinetic,factor,n,dof,kt,dt,units);
 check_chain_launch();
}
void launch_scale(double* p,const double* factor,int64_t size,cudaStream_t stream) {
 scale_atomic<<<(size+255)/256,256,0,stream>>>(p,factor,size);
 check_chain_launch();
}

void launch_chain_device(double* q,double* p,const double* mass,const double* kinetic,double* factor,
 int n,const double* parameters,double dt,cudaStream_t stream) {
 chain_step_device<<<1,1,0,stream>>>(q,p,mass,kinetic,factor,n,parameters,dt);
 check_chain_launch();
}
