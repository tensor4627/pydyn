#!/usr/bin/env bash
# Use caller-selected matching Python/Torch/CUDA paths, without system changes.
set -euo pipefail
if [[ $# -eq 0 ]]; then
    echo 'usage: PYDYN_SAMPLING_ENV=... PYDYN_CUDA_ROOT=... bash tools/run_sampling_wsl.sh COMMAND [ARGS ...]' >&2
    exit 2
fi
sampling_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
sampling_env=${PYDYN_SAMPLING_ENV:?Set PYDYN_SAMPLING_ENV to the Python environment}
sampling_stack=${PYDYN_TORCH_ENV:-$sampling_env}
sampling_cuda=${PYDYN_CUDA_ROOT:-${CUDA_HOME:-}}
[[ -n "$sampling_cuda" ]] || { echo 'Set PYDYN_CUDA_ROOT or CUDA_HOME' >&2; exit 2; }
sampling_python="$sampling_env/bin/python"
[[ -x "$sampling_python" ]] || { echo 'Python environment has no executable bin/python' >&2; exit 2; }
sampling_version=$("$sampling_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
sampling_site="$sampling_stack/lib/python$sampling_version/site-packages"
[[ -d "$sampling_site/torch/lib" ]] || { echo 'Torch environment must match the selected Python version' >&2; exit 2; }
sampling_libs="$sampling_site/torch/lib"
for sampling_dir in "$sampling_site"/nvidia/*/lib "$sampling_cuda/lib64" "$sampling_cuda/lib"; do
    [[ ! -d "$sampling_dir" ]] || sampling_libs="$sampling_libs:$sampling_dir"
done
export CUDA_HOME="$sampling_cuda" CUDA_PATH="$sampling_cuda"
export CUDACXX="$sampling_cuda/bin/nvcc" CUDAToolkit_ROOT="$sampling_cuda"
export PATH="$sampling_env/bin:$sampling_cuda/bin:$PATH"
export LD_LIBRARY_PATH="$sampling_libs:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="/usr/lib/wsl/lib:$sampling_libs${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONPATH="$sampling_root:$sampling_site${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_MODULE_LOADING=LAZY
exec "$@"
