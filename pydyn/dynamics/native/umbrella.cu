#include "umbrella.h"
#include <cmath>

namespace {
constexpr int width=256;
__global__ void inverse_cell(const double* h,double* inv) {
    double co[9];
    for(int a=0;a<3;++a){int b=(a+1)%3,c=(a+2)%3;
        for(int k=0;k<3;++k){int j=(k+1)%3,l=(k+2)%3;
            co[3*k+a]=h[3*b+j]*h[3*c+l]-h[3*b+l]*h[3*c+j];}}
    double det=(h[0]*co[0]+h[1]*co[3])+h[2]*co[6];
    for(int i=0;i<9;++i)inv[i]=co[i]/det;
}
__device__ double vector(const double* r,const double* h,const double* inv,
                         const int64_t* pair,double* frac,double* v) {
    double d[3];for(int k=0;k<3;++k)d[k]=r[3*pair[1]+k]-r[3*pair[0]+k];
    for(int k=0;k<3;++k){double f=(d[0]*inv[k]+d[1]*inv[3+k])+d[2]*inv[6+k];frac[k]=f-nearbyint(f);}
    for(int k=0;k<3;++k)v[k]=(frac[0]*h[k]+frac[1]*h[3+k])+frac[2]*h[6+k];
    return sqrt((v[0]*v[0]+v[1]*v[1])+v[2]*v[2]);
}
__global__ void distances(const double* r,const double* h,const double* inv,
                          const int64_t* pairs,const int64_t* count,double* partial) {
    __shared__ double sums[width];double total=0.;
    for(int64_t e=int64_t(blockIdx.x)*width+threadIdx.x;e<*count;e+=int64_t(gridDim.x)*width){
        double f[3],v[3];total+=vector(r,h,inv,pairs+2*e,f,v);}
    sums[threadIdx.x]=total;__syncthreads();
    for(int s=width/2;s;s/=2){if(threadIdx.x<s)sums[threadIdx.x]+=sums[threadIdx.x+s];__syncthreads();}
    if(threadIdx.x==0)partial[blockIdx.x]=sums[0];
}
__global__ void energy(int blocks,const double* partial,const int64_t* count,double center,
                       double stiffness,double* cv,double* bias,double* coefficient) {
    __shared__ double sums[width];int t=threadIdx.x;sums[t]=t<blocks?partial[t]:0.;__syncthreads();
    for(int s=width/2;s;s/=2){if(t<s)sums[t]+=sums[t+s];__syncthreads();}
    if(t==0){double denominator=double(*count>0?*count:1);double value=sums[0]/denominator;
        double delta=value-center;double raw=(.5*stiffness)*(delta*delta);
        *cv=value;*bias=isnan(raw)?raw:fmin(fmax(raw,1.e-42),1.e84)-1.e-42;
        double upstream=(raw>=1.e-42 && raw<=1.e84)?(.5*stiffness):0.;
        *coefficient=(upstream*(2.*delta))/denominator;}
}
__global__ void derivatives(const double* r,const double* h,const double* inv,
    const int64_t* pairs,const int64_t* count,const double* coefficient,double* force,double* partial) {
    __shared__ double sums[9][width];double gradient[9]={};int t=threadIdx.x;
    for(int64_t e=int64_t(blockIdx.x)*width+t;e<*count;e+=int64_t(gridDim.x)*width){
        double f[3],v[3],g[3],u[3];double length=vector(r,h,inv,pairs+2*e,f,v);
        for(int k=0;k<3;++k)g[k]=length==0.?0.:*coefficient*(v[k]/length);
        // Preserve the detached-inverse chain rule, including the cell gradient.
        for(int a=0;a<3;++a)u[a]=(g[0]*h[3*a]+g[1]*h[3*a+1])+g[2]*h[3*a+2];
        for(int k=0;k<3;++k){double p=(u[0]*inv[3*k]+u[1]*inv[3*k+1])+u[2]*inv[3*k+2];
            atomicAdd(force+3*pairs[2*e]+k,p);atomicAdd(force+3*pairs[2*e+1]+k,-p);}
        for(int a=0;a<3;++a)for(int k=0;k<3;++k)gradient[3*a+k]+=f[a]*g[k];
    }
    for(int k=0;k<9;++k)sums[k][t]=gradient[k];__syncthreads();
    for(int s=width/2;s;s/=2){if(t<s)for(int k=0;k<9;++k)sums[k][t]+=sums[k][t+s];__syncthreads();}
    if(t==0)for(int k=0;k<9;++k)partial[9*blockIdx.x+k]=sums[k][0];
}
__global__ void stress(int blocks,const double* h,const double* partial,double* virial) {
    __shared__ double sums[9][width];int t=threadIdx.x;
    for(int k=0;k<9;++k)sums[k][t]=t<blocks?partial[9*t+k]:0.;__syncthreads();
    for(int s=width/2;s;s/=2){if(t<s)for(int k=0;k<9;++k)sums[k][t]+=sums[k][t+s];__syncthreads();}
    if(t<9){const int order[9]={0,4,8,1,2,5,3,6,7};int a=order[t]/3,b=order[t]%3;
        virial[t]=((h[a]*-sums[b][0])+(h[3+a]*-sums[3+b][0]))+h[6+a]*-sums[6+b][0];}
}
}
void launch_umbrella(int64_t n,int blocks,const double* r,const double* h,const int64_t* pairs,
    const int64_t* count,double center,double stiffness,double* inverse,double* partial,
    double* coefficient,double* cv,double* bias,double* force,double* virial,cudaStream_t stream) {
    cudaMemsetAsync(force,0,3*n*sizeof(double),stream);
    inverse_cell<<<1,1,0,stream>>>(h,inverse);
    distances<<<blocks,width,0,stream>>>(r,h,inverse,pairs,count,partial);
    energy<<<1,width,0,stream>>>(blocks,partial,count,center,stiffness,cv,bias,coefficient);
    derivatives<<<blocks,width,0,stream>>>(r,h,inverse,pairs,count,coefficient,force,partial);
    stress<<<1,width,0,stream>>>(blocks,h,partial,virial);
}
