#pragma once
#include <torch/script.h>
#include <torch/version.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/jit/runtime/graph_executor.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sstream>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDAGuard.h>
namespace py=pybind11;

class ScriptRunner {
    torch::jit::Module model;
    int device;
    uint64_t calls=0;
    std::unique_ptr<at::cuda::CUDAGraph> graph;
    std::map<std::string,torch::Tensor> captured,bindings;
public:
    ScriptRunner(py::bytes artifact,int index):device(index) {
        std::string data=artifact;
        std::istringstream stream(data);
        model=torch::jit::load(stream,torch::Device(torch::kCUDA,index));
        model.eval();
    }
    std::map<std::string,torch::Tensor> evaluate(std::map<std::string,torch::Tensor> values) {
        if(graph) {
            if(values.size()!=bindings.size())throw std::invalid_argument("Captured model inputs changed");
            for(auto& item:bindings)if(values.at(item.first).data_ptr()!=item.second.data_ptr())throw std::invalid_argument("Captured model input address changed");
            graph->replay();++calls;return captured;
        }
        c10::Dict<std::string,torch::Tensor> input;
        for(auto& item:values) {
            if(!item.second.is_cuda() || item.second.device().index()!=device)
                throw std::invalid_argument("Native sampling inputs require the bound CUDA device");
            input.insert(item.first,item.second);
        }
        // Match the Python runtime's stable TorchScript interpreter mode.
        torch::jit::GraphOptimizerEnabledGuard guard(false);
        auto output=model.forward({input}).toGenericDict();
        std::map<std::string,torch::Tensor> result;
        for(const char* key:{"cv_now","bias","forces","virial"})
            result[key]=output.at(key).toTensor().detach().clone();
        ++calls;
        return result;
    }
    void prepare_capture(std::map<std::string,torch::Tensor> values) {
        if(graph)throw std::runtime_error("Model graph is instance-local and single-use");
        auto origin=c10::cuda::getCurrentCUDAStream(device);
        auto stream=c10::cuda::getStreamFromPool(false,device);
        cudaEvent_t ready;C10_CUDA_CHECK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        C10_CUDA_CHECK(cudaEventRecord(ready,origin.stream()));
        C10_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(),ready,0));
        C10_CUDA_CHECK(cudaEventDestroy(ready));
        c10::cuda::CUDAStreamGuard guard(stream);
        std::map<std::string,torch::Tensor> dummy;
        for(auto& item:values)dummy[item.first]=item.second.clone();
        for(int i=0;i<3;++i)evaluate(dummy);
        stream.synchronize();
        auto candidate=std::make_unique<at::cuda::CUDAGraph>();
        candidate->capture_begin({0,0},cudaStreamCaptureModeThreadLocal);
        try{captured=evaluate(values);candidate->capture_end();}
        catch(...){try{candidate->capture_end();}catch(...){}throw;}
        bindings=std::move(values);graph=std::move(candidate);calls=0;
    }
    uint64_t call_count() const {return calls;}
};
