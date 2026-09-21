cmake_minimum_required(VERSION 3.20)
project(pydyn_native_npt LANGUAGES CXX CUDA)
find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
if(NOT CUDA_ARCHES)
    set(CUDA_ARCHES 80)
endif()
pybind11_add_module(_native_npt binding.cpp graph_binding.cpp blas_binding.cpp flow.cu chain_binding.cpp chains.cu kinetic.cu)
set_target_properties(_native_npt PROPERTIES CUDA_ARCHITECTURES "${CUDA_ARCHES}" CXX_STANDARD 17 CUDA_STANDARD 17)
set_source_files_properties(flow.cu chains.cu umbrella.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
target_link_libraries(_native_npt PRIVATE CUDA::cudart CUDA::cublas)

option(PYDYN_WITH_TORCH "Build the optional device runner against the active Python Torch" OFF)
if(PYDYN_WITH_TORCH)
    execute_process(COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
        OUTPUT_VARIABLE PYDYN_TORCH_PREFIX OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    list(PREPEND CMAKE_PREFIX_PATH "${PYDYN_TORCH_PREFIX}")
    find_package(Torch REQUIRED CONFIG)
    pybind11_add_module(_native_device torch_runner.cpp native_neighbors.cpp resident_program.cpp umbrella.cu flow.cu chains.cu kinetic.cu)
    set_target_properties(_native_device PROPERTIES CUDA_ARCHITECTURES "${CUDA_ARCHES}" CXX_STANDARD 17 CUDA_STANDARD 17)
    target_compile_features(_native_device PRIVATE cxx_std_17)
    separate_arguments(PYDYN_TORCH_FLAGS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(_native_device PRIVATE ${PYDYN_TORCH_FLAGS}
        $<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>
        $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CONFIG:Debug>>>:-O3>)
    target_link_libraries(_native_device PRIVATE ${TORCH_LIBRARIES} torch_python CUDA::cudart CUDA::cuda_driver)
    target_link_directories(_native_device PRIVATE "${TORCH_INSTALL_PREFIX}/lib")
endif()
