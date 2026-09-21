#pragma once
#include <algorithm>
#include <cmath>
#include <map>
#include <torch/script.h>
#include <ATen/cuda/CUDAContext.h>
#include "graph.h"
#include "umbrella.h"

// Private checked-prefix bridge. Neighbor validation owns count/index safety.
class ActiveUmbrella {
    using T=torch::Tensor;
    T r,h,pairs,count,inverse,partial,coefficient,cv,bias,force,virial;
    DeviceGraph graph;
    double center,stiffness;
    int blocks;
    void launch(const T& positions,const T& cell,const T& edge_count,double* output,cudaStream_t stream) {
        launch_umbrella(positions.size(0),blocks,positions.data_ptr<double>(),cell.data_ptr<double>(),
            pairs.data_ptr<int64_t>(),edge_count.data_ptr<int64_t>(),center,stiffness,inverse.data_ptr<double>(),
            partial.data_ptr<double>(),coefficient.data_ptr<double>(),cv.data_ptr<double>(),bias.data_ptr<double>(),
            output,virial.data_ptr<double>(),stream);
        cuda_checked(cudaGetLastError());
    }
public:
    ActiveUmbrella(T positions,T cell,T edges,T edge_count,double c,double k)
      :r(positions),h(cell),pairs(edges),count(edge_count),center(c),stiffness(k) {
        TORCH_CHECK(r.is_cuda() && r.scalar_type()==torch::kFloat64 && r.is_contiguous() && r.dim()==2 && r.size(1)==3,"Invalid umbrella positions");
        TORCH_CHECK(h.device()==r.device() && h.scalar_type()==r.scalar_type() && h.is_contiguous() && h.sizes()==torch::IntArrayRef({3,3}),"Invalid umbrella cell");
        TORCH_CHECK(pairs.device()==r.device() && pairs.scalar_type()==torch::kInt64 && pairs.is_contiguous() && pairs.dim()==2 && pairs.size(1)==2,"Invalid umbrella pairs");
        TORCH_CHECK(count.device()==r.device() && count.scalar_type()==torch::kInt64 && count.dim()==0,"Invalid umbrella count");
        TORCH_CHECK(std::isfinite(c) && std::isfinite(k) && k>=0,"Invalid umbrella parameters");
        blocks=int(std::min(int64_t(256),std::max(int64_t(1),(pairs.size(0)+255)/256)));
        inverse=torch::empty({9},r.options());partial=torch::empty({blocks,9},r.options());coefficient=torch::empty({},r.options());
        cv=torch::empty({1},r.options());bias=torch::empty({},r.options());force=torch::empty_like(r);virial=torch::empty({9},r.options());
        auto stream=at::cuda::getCurrentCUDAStream().stream();
        auto dummy=torch::zeros({1,3},r.options()),box=torch::eye(3,r.options()),zero=torch::zeros_like(count);
        launch(dummy,box,zero,dummy.data_ptr<double>(),stream);cuda_checked(cudaStreamSynchronize(stream));
        graph.begin();launch(r,h,count,force.data_ptr<double>(),reinterpret_cast<cudaStream_t>(graph.stream_ptr()));graph.end();
    }
    std::map<std::string,T> evaluate() {
        graph.launch(at::cuda::getCurrentCUDAStream().stream());
        return {{"cv_now",cv},{"bias",bias},{"forces",force},{"virial",virial}};
    }
};
