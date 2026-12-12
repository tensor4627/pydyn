#pragma once
#include <torch/script.h>
#include <cuda.h>
#include <ATen/cuda/CUDAContext.h>
#include <map>
#include <tuple>
#include <array>
#include <cmath>
#include <limits>
#include <algorithm>
#include <stdexcept>

class NativeNeighbors {
    using Tensor=torch::Tensor;
    std::map<std::string,uintptr_t> kernels;
    Tensor r,h,ref_r,ref_h,ref_wind,ref_box;
    Tensor src,dst,images,rows,inv;
    Tensor pairs_,mask_,count_;
    int64_t n,capacity;
    double cutoff,skin,sampling,roundoff=1.;
    int maximum=1,cell_policy=0;
    bool reference_single_image=false;
    uint64_t builds=0,refreshes=0;
    Tensor longs(std::vector<int64_t> shape) {return torch::empty(shape,r.options().dtype(torch::kInt64));}
    Tensor ints(std::vector<int64_t> shape) {return torch::empty(shape,r.options().dtype(torch::kInt32));}
    template<class... Args> void launch(const std::string& name,unsigned grid,unsigned block,unsigned shared,Args... args) {
        auto values=std::make_tuple(args...);
        std::apply([&](auto&... x) {
            void* argv[]={reinterpret_cast<void*>(&x)...};
            auto result=cuLaunchKernel(reinterpret_cast<CUfunction>(kernels.at(name)),grid,1,1,block,1,1,
                shared,reinterpret_cast<CUstream>(at::cuda::getCurrentCUDAStream().stream()),argv,nullptr);
            if(result!=CUDA_SUCCESS){const char* error=nullptr;cuGetErrorString(result,&error);throw std::runtime_error(error?error:"Kernel launch failed");}
        },values);
    }
    static double absmax(const Tensor& a) {return a.abs().max().item<double>();}
    static double corner_motion(const Tensor& old,const Tensor& current) {
        auto a=old.contiguous(),b=current.contiguous();auto x=a.data_ptr<double>(),y=b.data_ptr<double>();
        bool diagonal=true;for(int i=0;i<9;++i)if(i%4 && (x[i]!=0 || y[i]!=0))diagonal=false;
        if(diagonal){double sum=0.;for(int i:{0,4,8}){double d=y[i]-x[i];sum+=d*d;}return std::sqrt(sum);}
        double first=0.,second=0.;
        for(int bits=0;bits<8;++bits){double sum=0.;for(int k=0;k<3;++k){double d=0.;for(int j=0;j<3;++j)if(bits&(1<<j))d+=y[3*j+k]-x[3*j+k];sum+=d*d;}
            double v=std::sqrt(sum);if(v>first){second=first;first=v;}else if(v>second)second=v;}
        return first+second;
    }
    Tensor heights(const Tensor& inverse) {return torch::reciprocal(torch::sqrt((inverse*inverse).sum(0)));}
    void rebuild(const Tensor& box,const Tensor& inverse);
public:
    NativeNeighbors(Tensor positions,Tensor cell,double radius,double pad,double sample,int64_t max_neighbors,
                    std::map<std::string,uintptr_t> functions)
        :kernels(std::move(functions)),r(positions),h(cell),n(positions.size(0)),capacity(max_neighbors),cutoff(radius),skin(pad),sampling(sample) {
        if(!r.is_cuda() || r.scalar_type()!=torch::kFloat64 || !r.is_contiguous() || r.dim()!=2 || r.size(1)!=3
            || !h.is_cuda() || h.device()!=r.device() || h.scalar_type()!=torch::kFloat64 || !h.is_contiguous()
            || h.sizes()!=torch::IntArrayRef({3,3}) || n<1 || n>INT32_MAX/32 || capacity<1
            || capacity>INT64_MAX/n || !std::isfinite(radius) || radius<=0 || !std::isfinite(pad) || pad<0
            || !std::isfinite(sample) || sample<=0 || sample>radius)
            throw std::invalid_argument("Unsupported native neighbor inputs");
        pairs_=torch::zeros({n*capacity,2},r.options().dtype(torch::kInt64));
        mask_=torch::zeros({n*capacity},r.options().dtype(torch::kBool));
        count_=torch::zeros({},r.options().dtype(torch::kInt64));
    }
    void set_policy(int value){if(value<0 || value>2)throw std::invalid_argument("Invalid cell policy");cell_policy=value;}
    void prepare(bool check_sampling_cell=true);
    void stage_hotpp(Tensor i, Tensor j, Tensor offsets, double cutoff2);
    void select();
    std::vector<Tensor> candidates() const {return {src,dst,images,rows};}
    std::vector<Tensor> packet() const {return {pairs_,mask_,count_};}
    uint64_t rebuild_count() const {return builds;}
    uint64_t refresh_count() const {return refreshes;}
    int max_neighbors() const {return maximum;}
};
