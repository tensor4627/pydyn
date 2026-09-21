#pragma once
#include <cuda_runtime.h>
#include <stdexcept>
#include <memory>
inline void cuda_checked(cudaError_t result) {
    if(result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
class DeviceGraph {
    cudaStream_t capture_stream=nullptr;
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t executable=nullptr;
    cudaEvent_t last=nullptr;
    bool pending=false, capturing=false;
public:
    DeviceGraph() {
        cuda_checked(cudaStreamCreateWithFlags(&capture_stream,cudaStreamNonBlocking));
        cuda_checked(cudaEventCreateWithFlags(&last,cudaEventDisableTiming));
    }
    ~DeviceGraph() {
        if(pending)cudaEventSynchronize(last);
        if(capturing){cudaGraph_t discarded=nullptr;cudaStreamEndCapture(capture_stream,&discarded);if(discarded)cudaGraphDestroy(discarded);}
        if(executable)cudaGraphExecDestroy(executable);
        if(graph)cudaGraphDestroy(graph);
        if(last)cudaEventDestroy(last);
        if(capture_stream)cudaStreamDestroy(capture_stream);
    }
    void wait(cudaStream_t stream) {if(pending)cuda_checked(cudaStreamWaitEvent(stream,last,0));}
    void synchronize() {if(pending)cuda_checked(cudaEventSynchronize(last));}
    uintptr_t stream_ptr() const {return reinterpret_cast<uintptr_t>(capture_stream);}
    void begin() {
        if(graph || capturing)throw std::runtime_error("Graph capture is single-use");
        cuda_checked(cudaStreamBeginCapture(capture_stream,cudaStreamCaptureModeThreadLocal));
        capturing=true;
    }
    void end() {
        auto result=cudaStreamEndCapture(capture_stream,&graph);capturing=false;
        cuda_checked(result);
        cuda_checked(cudaGraphInstantiate(&executable,graph,nullptr,nullptr,0));
    }
    void launch(cudaStream_t stream) {
        if(!executable)throw std::runtime_error("Graph is not instantiated");
        wait(stream);
        cuda_checked(cudaGraphLaunch(executable,stream));
        cuda_checked(cudaEventRecord(last,stream));pending=true;
    }
};
