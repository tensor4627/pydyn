#include <pybind11/pybind11.h>
#include <cublas_v2.h>
#include <stdexcept>
namespace py=pybind11;
// CuPy 13 disallows BLAS calls during capture. This bounded bridge selects
// the same FP64 GEMM and pivoted, one-matrix batched LU operations explicitly.
class CaptureBlas {
    cublasHandle_t handle;
    static void check(cublasStatus_t s) {if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("Resident cuBLAS operation failed: "+std::to_string(s));}
public:
    CaptureBlas(){check(cublasCreate(&handle));}
    ~CaptureBlas(){cublasDestroy(handle);}
    void kinetic(uintptr_t p,uintptr_t velocity,uintptr_t out,int n,uintptr_t stream){
        check(cublasSetStream(handle,reinterpret_cast<cudaStream_t>(stream)));
        double one=1.,zero=0.;
        check(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_T,3,3,n,&one,
            reinterpret_cast<void*>(velocity),CUDA_R_64F,3,reinterpret_cast<void*>(p),CUDA_R_64F,3,
            &zero,reinterpret_cast<void*>(out),CUDA_R_64F,3,CUBLAS_COMPUTE_64F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void lu(uintptr_t addresses,uintptr_t piv,uintptr_t info,uintptr_t stream){
        check(cublasSetStream(handle,reinterpret_cast<cudaStream_t>(stream)));
        check(cublasDgetrfBatched(handle,3,reinterpret_cast<double**>(addresses),3,
            reinterpret_cast<int*>(piv),reinterpret_cast<int*>(info),1));
    }
};
void bind_capture_blas(py::module_& m){py::class_<CaptureBlas>(m,"CaptureBlas").def(py::init<>()).def("kinetic",&CaptureBlas::kinetic).def("lu",&CaptureBlas::lu);}
