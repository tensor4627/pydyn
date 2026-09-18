#!/usr/bin/env bash
# Reuse the existing CUDA stack without changing system configuration.
set -euo pipefail
sampling_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
sampling_env=${PYDYN_SAMPLING_ENV:-/home/tensor/pydyn-pygas-cu129}
sampling_stack=${PYDYN_TORCH_ENV:-/home/tensor/gpu-sampling-py213-cu129}
sampling_cuda=${PYDYN_CUDA_ROOT:-/home/tensor/toolchains/cuda-12.9.1}
sampling_site="$sampling_stack/lib/python3.10/site-packages"
sampling_libs="$sampling_site/torch/lib"
for sampling_dir in "$sampling_site"/nvidia/*/lib; do
    [[ ! -d "$sampling_dir" ]] || sampling_libs="$sampling_libs:$sampling_dir"
done
export CUDA_HOME="$sampling_cuda" CUDA_PATH="$sampling_cuda"
export CUDACXX="$sampling_cuda/bin/nvcc" CUDAToolkit_ROOT="$sampling_cuda"
export PATH="$sampling_env/bin:$sampling_cuda/bin:$PATH"
export LD_LIBRARY_PATH="$sampling_libs:$sampling_cuda/lib64:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/usr/lib/wsl/lib:$sampling_libs:$sampling_cuda/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONPATH="$sampling_root:$sampling_site${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_MODULE_LOADING=LAZY
if [[ $# -eq 0 ]]; then
    echo 'usage: bash tools/run_sampling_wsl.sh COMMAND [ARGS ...]' >&2
    exit 2
fi
exec "$@"
