#!/usr/bin/env bash
# Install both resident backends in an isolated Linux/WSL environment.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
if (( $# > 1 )); then echo "Usage: bash install.sh [--hotpp]" >&2; exit 2; fi
case "${1:---hotpp}" in
    --hotpp) ;;
    -h|--help)
        echo "Usage: bash install.sh [--hotpp]"
        echo "Optional: PYDYN_ENV, PYTHON, CUDA_HOME, CMAKE_BUILD_PARALLEL_LEVEL, HOTPP_SOURCE"
        exit 0 ;;
    *) echo "Usage: bash install.sh [--hotpp]" >&2; exit 2 ;;
esac
fail() { echo "Installation failed: $*" >&2; exit 1; }
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail "Use Linux x86_64 or WSL2."
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV HOTPP_NATIVE_LIBRARY
export PYTHONNOUSERSITE=1
python=${PYTHON:-python3.12}
command -v "$python" >/dev/null || fail "Install Python 3.12 with venv and development headers."
"$python" -c 'import sys, sysconfig, pathlib
assert sys.version_info[:2] == (3,12) and (pathlib.Path(sysconfig.get_path("include"))/"Python.h").is_file()' ||
    fail "Python 3.12 with Python.h required."
if [[ -z ${CUDA_HOME:-} ]]; then
    if [[ -x /usr/local/cuda-12.8/bin/nvcc ]]; then
        CUDA_HOME=/usr/local/cuda-12.8
    else
        command -v nvcc >/dev/null || fail "Set CUDA_HOME to CUDA Toolkit 12.8."
        CUDA_HOME=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
    fi
fi
export CUDA_HOME CUDA_PATH="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDACXX" --version | grep -q 'release 12\.8,' || fail "Select CUDA Toolkit 12.8 with CUDA_HOME."
command -v g++ >/dev/null || fail "Install a CUDA-compatible g++."
envdir=$(realpath -m "${PYDYN_ENV:-$root/.venv}")
marker="$envdir/.pydyn-hotpp-env"
if [[ -e $envdir && ! -f $marker ]]; then
    fail "$envdir already exists. Set PYDYN_ENV to a new directory."
fi
if [[ ! -f $marker ]]; then
    "$python" -m venv "$envdir"
    touch "$marker"
fi
export PATH="$envdir/bin:$PATH" VIRTUAL_ENV="$envdir"
py="$envdir/bin/python"
if ! command -v uv >/dev/null; then
    "$py" -m pip install --disable-pip-version-check uv
fi
if [[ -n ${HOTPP_SOURCE:-} ]]; then HOTPP_SOURCE=$(realpath "$HOTPP_SOURCE"); fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$tmp"
rev=3db3ad3a6400992581cb6c8f97ef190f13ee99bf
mkdir hotpp-src pydyn-src
if [[ -n ${HOTPP_SOURCE:-} ]]; then
    tar -C "$HOTPP_SOURCE" --exclude='*.so' --exclude=__pycache__ -cf - hotpp README.md setup.py requirements.txt | tar -C hotpp-src -xf -
else
    digest=cdf4e79e9def26ce741a43619fb16f8b3c413560bec1666fe0f671f07b270ea6
    cache="${XDG_CACHE_HOME:-$HOME/.cache}/pydyn"
    archive="$cache/hotpp-$rev.tar.gz"
    mkdir -p "$cache"
    verify() { printf '%s  %s\n' "$digest" "$1" | sha256sum --check --status; }
    if [[ ! -f $archive ]] || ! verify "$archive"; then
        echo "Downloading HotPP native_cuda $rev"
        curl -fSL --retry 3 --connect-timeout 20 --speed-limit 1024 --speed-time 60 \
            "https://codeload.github.com/tensor4627/HotPP/tar.gz/$rev" -o hotpp.tar.gz
        verify hotpp.tar.gz || fail "HotPP source checksum mismatch."
        mv hotpp.tar.gz "$archive"
    fi
    tar -xzf "$archive" --strip-components=1 -C hotpp-src
fi
echo "Installing CUDA 12.8 dependencies into $envdir"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
uv pip install --python "$py" --torch-backend=cu128 -r hotpp-src/requirements.txt \
    'numpy<2' cupy-cuda12x==13.6.0 'cmake>=3.20,<4' pybind11 'setuptools<82' wheel
arches=$("$py" -I - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("No visible CUDA GPU. Check the driver and CUDA_VISIBLE_DEVICES.")
caps = sorted({torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})
print(";".join(f"{a}.{b}" for a, b in caps))
PY
)
export TORCH_CUDA_ARCH_LIST="$arches" CUDA_ARCHES="${arches//./}" PYDYN_WITH_TORCH=ON
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-3}
echo "Building for CUDA_ARCHES=$CUDA_ARCHES TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"
for sm in ${CUDA_ARCHES//;/ }; do
    "$CUDACXX" --list-gpu-code | grep -Fxq "sm_$sm" || fail "nvcc cannot build sm_$sm."
done
# Keep previous in-tree builds and local models out of the wheels.
tar -C "$root" --exclude='*.so' --exclude=__pycache__ -cf - pydyn pyproject.toml setup.py README.md |
    tar -C pydyn-src -xf -
site=$("$py" -I -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
libs="$site/torch/lib"
for dir in "$site"/nvidia/*/lib "$CUDA_HOME/lib64" /usr/lib/wsl/lib; do
    if [[ -d $dir ]]; then libs="$libs:$dir"; fi
done
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$libs${LIBRARY_PATH:+:$LIBRARY_PATH}"
uv pip install --python "$py" --no-deps --no-build-isolation --reinstall ./hotpp-src ./pydyn-src
uv pip check --python "$py"
# The runtime needs the same toolkit path and shared libraries in new shells.
{
    printf 'source %q\n' "$envdir/bin/activate"
    printf 'export CUDA_HOME=%q CUDA_PATH=%q\n' "$CUDA_HOME" "$CUDA_HOME"
    printf 'export PATH=%q/bin:"$PATH"\n' "$CUDA_HOME"
    printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$libs"
    echo 'unset HOTPP_NATIVE_LIBRARY PYTHONPATH PYTHONHOME'
} > "$envdir/activate-pydyn"
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-2}
"$py" -I "$root/tests/gpu_checks/installed_hotpp.py"
printf 'Ready. Run: source %q\n' "$envdir/activate-pydyn"
