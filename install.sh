#!/usr/bin/env bash
# Install both resident backends on a Linux GPU node.
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
usage="Usage: bash install.sh [--hotpp|--prepare|--offline]"
if (( $# > 1 )); then echo "$usage" >&2; exit 2; fi
mode=${1:---hotpp}
case "$mode" in
    --hotpp|--prepare) ;;
    --offline) export UV_OFFLINE=1 PIP_NO_INDEX=1 ;;
    -h|--help)
        echo "$usage"
        echo "Default: build and test both backends on a GPU node."
        echo "--prepare: download dependencies on a login node. --offline: finish on a GPU node."
        echo "Optional: PYDYN_ENV, PYTHON, CUDA_HOME, CMAKE_BUILD_PARALLEL_LEVEL, HOTPP_SOURCE"
        exit 0 ;;
    *) echo "$usage" >&2; exit 2 ;;
esac
fail() { echo "Installation failed: $*" >&2; exit 1; }
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail "Use Linux x86_64."
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV HOTPP_NATIVE_LIBRARY
export PYTHONNOUSERSITE=1
envdir=$(realpath -m "${PYDYN_ENV:-$root/.venv}")
marker="$envdir/.pydyn-hotpp-env"
if [[ $mode == --offline && ! -f $marker ]]; then
    fail "Run --prepare first with the same shared PYDYN_ENV."
fi
if [[ -e $envdir && ! -f $marker ]]; then
    fail "$envdir already exists. Set PYDYN_ENV to a new directory."
fi
usable_python() {
    command -v "$1" >/dev/null && "$1" -I -c '
import sys, sysconfig, pathlib, venv, ensurepip
sys.exit(not (sys.implementation.name == "cpython" and (3,10) <= sys.version_info[:2] <= (3,12)
              and (pathlib.Path(sysconfig.get_path("include")) / "Python.h").is_file()))' 2>/dev/null
}
python=${PYTHON:-}
if [[ -f $marker ]]; then
    if [[ -n $python ]]; then
        version='import sys; print(sys.version_info[:2])'
        [[ $("$python" -I -c "$version") == "$("$envdir/bin/python" -I -c "$version")" ]] ||
            fail "Select a new PYDYN_ENV to change Python versions."
    fi
    python="$envdir/bin/python"
elif [[ -z $python ]]; then
    for candidate in python3 python python3.12 python3.11 python3.10; do
        if usable_python "$candidate"; then python=$candidate; break; fi
    done
    if [[ -z $python ]] && command -v uv >/dev/null; then
        uv python install 3.10 --no-bin
        python=$(uv python find --managed-python --no-project 3.10)
    fi
fi
usable_python "$python" || fail "Load CPython 3.10–3.12 with venv, ensurepip and headers, or set PYTHON."
"$python" -I -c 'import sys; print("Using", sys.executable, sys.version.split()[0])'
if [[ $mode != --prepare ]]; then
    if [[ -z ${CUDA_HOME:-} ]]; then
        if command -v nvcc >/dev/null && nvcc --version | grep -q 'release 12\.8,'; then
            CUDA_HOME=$(dirname "$(dirname "$(realpath "$(command -v nvcc)")")")
        else
            CUDA_HOME=/usr/local/cuda-12.8
        fi
    fi
    [[ -x $CUDA_HOME/bin/nvcc ]] || fail "Load CUDA Toolkit 12.8 or set CUDA_HOME."
    export CUDA_HOME CUDA_PATH="$CUDA_HOME" CUDACXX="$CUDA_HOME/bin/nvcc"
    export PATH="$CUDA_HOME/bin:$PATH"
    "$CUDACXX" --version | grep -q 'release 12\.8,' || fail "Select CUDA Toolkit 12.8 with CUDA_HOME."
    command -v g++ >/dev/null || fail "Install a CUDA-compatible g++."
    command -v make >/dev/null || fail "Install make."
fi
if [[ ! -f $marker ]]; then
    "$python" -m venv "$envdir"
    touch "$marker"
fi
export PATH="$envdir/bin:$PATH" VIRTUAL_ENV="$envdir"
py="$envdir/bin/python"
if [[ ! -x $envdir/bin/uv ]]; then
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
        [[ $mode != --offline ]] || fail "HotPP cache missing or invalid. Run --prepare again."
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
if [[ $mode == --prepare ]]; then
    echo "Dependencies prepared. Run bash install.sh --offline on a GPU node with the same environment and caches."
    exit 0
fi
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
for dir in "$site"/nvidia/*/lib "$CUDA_HOME/lib64"; do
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
