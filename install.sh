#!/usr/bin/env bash
# PyDyn HotPP resident installer. Run on Linux x86-64 from this checkout.
set -euo pipefail
fail() { printf 'PyDyn: %s\n' "$*" >&2; exit 1; }
root=$(cd "$(dirname "$0")" && pwd)

mode=install
gpu=${PYDYN_GPU:-}
cuda=${PYDYN_CUDA:-}
while (( $# )); do
    case "$1" in
        --hotpp) ;;
        --prepare|--offline|--plan)
            [[ $mode == install ]] || fail "Choose one installation mode."
            mode=${1#--} ;;
        --gpu|--cuda)
            (( $# >= 2 )) && [[ -n $2 ]] || fail "Missing value for $1"
            if [[ $1 == --gpu ]]; then gpu=$2; else cuda=$2; fi
            shift ;;
        -h|--help)
            cat <<'HELP'
bash install.sh [--plan|--prepare|--offline] [--gpu MODEL|sm_NN] [--cuda 12.6|12.8|12.9]
Default    Install and verify on an allocated GPU. Uses CUDA_VISIBLE_DEVICES.
--plan     Preview selection only. No install, network or CUDA compilation.
--prepare  Connected login node. Specify target via --gpu and load CUDA or pass --cuda.
--offline  Build and test on allocated GPU with shared environment and Python.
Examples: P100 V100 2080Ti A100 A800 3090 4090 H100 H200 B100 B200 5090
Options: PYDYN_ENV, PYDYN_ENV_ROOT, PYTHON, HOTPP_SOURCE, CMAKE_BUILD_PARALLEL_LEVEL.
HELP
            exit 0 ;;
        *) fail "Unknown argument $1. Use --help." ;;
    esac
    shift
done
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail "Use Linux x86_64."
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV HOTPP_NATIVE_LIBRARY
export PYTHONNOUSERSITE=1
if [[ $mode == offline ]]; then export UV_OFFLINE=1 PIP_NO_INDEX=1; fi
target=
if [[ -n $gpu ]]; then
    key=$(printf '%s' "$gpu" | tr '[:upper:]' '[:lower:]' | tr -d ' ._-' | sed -E 's/^(nvidia)?(geforce|tesla)?(rtx|gtx|sm|compute)?//')
    case "$key" in
        p100|60) target=60 ;;
        p40|p4|1080ti|1080|1070|61) target=61 ;;
        v100|v100s|70) target=70 ;;
        t4|2080ti|2080|2070|2060|75) target=75 ;;
        a100|a800|a30|80) target=80 ;;
        a10|a40|a6000|3090ti|3090|3080ti|3080|3070|3060|86) target=86 ;;
        l4|l40|l40s|4090|4090d|4080|4070|4060|89) target=89 ;;
        h100|h200|h800|h20|gh200|90) target=90 ;;
        b100|b200|gb200|100) target=100 ;;
        5090|5090d|5080|5070|5060|120) target=120 ;;
        *) fail "Unknown GPU '$gpu'. Use --gpu sm_NN or omit --gpu on a GPU node." ;;
    esac
fi
nvcc=$(command -v nvcc || true)
if [[ -z $nvcc && -n ${CUDA_HOME:-} ]]; then nvcc="$CUDA_HOME/bin/nvcc"; fi
if [[ -z $nvcc && $mode != prepare ]]; then
    for dir in /usr/local/cuda /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12.6; do
        if [[ -x $dir/bin/nvcc ]]; then nvcc="$dir/bin/nvcc"; break; fi
    done
fi
if [[ -x $nvcc ]]; then
    nvcc=$(realpath "$nvcc")
    detected=$("$nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\),.*/\1/p')
    if [[ $mode == install || $mode == offline ]]; then
        [[ -z $cuda || $cuda == "$detected" ]] || fail "Requested CUDA $cuda but loaded nvcc $detected."
    fi
    cuda=${cuda:-$detected}
elif [[ $mode == install || $mode == offline ]]; then
    fail "Load a CUDA Toolkit with nvcc."
fi
if [[ -z $cuda ]]; then
    case "$target" in 60|61|70) cuda=12.6 ;; *) cuda=12.8 ;; esac
    echo "No nvcc detected. Assuming CUDA $cuda. Override with --cuda."
fi
case "$cuda" in 12.6|12.8|12.9) ;; *) fail "Unsupported CUDA $cuda. Load 12.6, 12.8 or 12.9." ;; esac
# Query the CUDA driver before selecting a Torch wheel, respecting scheduler visibility.
probe_gpu() {
    "$1" -I - <<'PY'
import ctypes as c
try:
    driver = c.CDLL("libcuda.so.1")
except OSError:
    raise SystemExit("No NVIDIA driver. Use --prepare on a login node.")
def call(name, *args):
    code = getattr(driver, name)(*args)
    if code:
        raise SystemExit(f"{name} failed ({code}). Check GPU allocation and driver.")
call("cuInit", 0)
count = c.c_int()
call("cuDeviceGetCount", c.byref(count))
caps = set()
for i in range(count.value):
    dev, major, minor = c.c_int(), c.c_int(), c.c_int()
    call("cuDeviceGet", c.byref(dev), i)
    call("cuDeviceComputeCapability", c.byref(major), c.byref(minor), dev)
    caps.add(10*major.value + minor.value)
if not caps:
    raise SystemExit("No visible GPU. Use --prepare on the login node.")
if len(caps) != 1:
    raise SystemExit(f"Mixed architectures {sorted(caps)}. Allocate one GPU type per install.")
print(caps.pop())
PY
}
if [[ $mode == install || $mode == offline || ( $mode == plan && -z $target ) ]]; then
    probe=${PYTHON:-$(command -v python3 || command -v python || true)}
    if [[ -n $probe ]]; then
        visible=$(probe_gpu "$probe")
        [[ -z $target || $target == "$visible" ]] || fail "Requested sm_$target but allocated sm_$visible."
        target=$visible
    elif [[ -z $target ]]; then
        fail "Provide --gpu MODEL for selection without a system Python."
    fi
fi
case "$target" in
    60|61|70|75|80|86|89|90|100|120|'') ;;
    *) fail "Unvalidated GPU architecture sm_$target." ;;
esac
if [[ $cuda == 12.6 && ( $target == 100 || $target == 120 ) ]]; then
    fail "Blackwell requires CUDA 12.8 or 12.9 for this installer."
fi
runtime=$cuda
routes=flash,native_cuda
case "$target" in
    60|61|70) runtime=12.6; routes=native_cuda ;;
    75) routes=native_cuda ;;
    '') routes=detect-on-gpu ;;
esac
if [[ $routes == native_cuda ]]; then
    echo "Experimental pre-Ampere: Native CUDA only, no torch.compile or compensated projections."
fi
if [[ $runtime != "$cuda" ]]; then
    echo "Experimental mixed CUDA minors. For a matched toolchain use CUDA 12.6."
fi
backend="cu${runtime//./}"
envbase=${PYDYN_ENV_ROOT:-$root/workspace/hotpp-envs}
prefix="$envbase/cuda${cuda//./}-$backend"
envdir=$(realpath -m "${PYDYN_ENV:-$prefix-sm${target:-auto}}")
if [[ $mode == offline && -z ${PYDYN_ENV:-} && ! -f $envdir/.pydyn-hotpp-env && -f $prefix-smauto/.pydyn-hotpp-env ]]; then
    envdir=$(realpath "$prefix-smauto")
fi
echo "Target sm_${target:-auto} | CUDA $cuda | Torch 2.11.0+$backend | $routes"
echo "Environment $envdir"
[[ $mode != plan ]] || exit 0
[[ -f $root/tests/gpu_checks/installed_hotpp.py && -f $root/pydyn/__init__.py ]] ||
    fail "Run in the PyDyn HotPP resident checkout with installed_hotpp.py."
if [[ $mode != prepare ]]; then
    export CUDA_HOME=$(dirname "$(dirname "$nvcc")")
    export CUDA_PATH="$CUDA_HOME" CUDACXX="$nvcc" CUDAToolkit_ROOT="$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
    command -v gcc >/dev/null && command -v g++ >/dev/null || fail "Load GCC with g++."
    export CC=$(command -v gcc) CXX=$(command -v g++) CUDAHOSTCXX=$(command -v g++)
    echo "nvcc=$nvcc g++=$CXX ($("$CXX" -dumpfullversion))"
    codes=$("$nvcc" --list-gpu-code)
    grep -Fxq "sm_$target" <<< "$codes" || fail "nvcc $cuda cannot compile sm_$target."
fi
marker="$envdir/.pydyn-hotpp-env"
[[ $mode != offline || -f $marker ]] || fail "Prepare this target first: bash install.sh --prepare --gpu sm_$target --cuda $cuda"
[[ ! -e $envdir || -f $marker ]] || fail "Existing unmanaged environment. Set PYDYN_ENV to a new directory."
mkdir -p "$(dirname "$envdir")"
command -v flock >/dev/null || fail "Install util-linux flock for shared environment safety."
exec 9>>"$envdir.lock"
flock -n 9 || fail "Another installation owns $envdir."
if [[ -f $marker ]]; then
    read -r toolkit wheel arch < "$marker" || fail "Use a new environment for this installer."
    [[ $toolkit == "$cuda" && $wheel == "$backend" && ( $arch == auto || $arch == "$target" || ( $mode == prepare && -z $target ) ) ]] ||
        fail "Environment mismatch ($toolkit/$wheel/sm_$arch). Choose a fresh PYDYN_ENV."
fi
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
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
    if [[ -z $python ]]; then
        echo "Bootstrapping CPython 3.10 with uv"
        curl -fsSL --retry 3 --connect-timeout 20 \
            https://github.com/astral-sh/uv/releases/download/0.13.15/uv-x86_64-unknown-linux-gnu.tar.gz -o "$tmp/uv.tgz"
        echo "0bfe1e1319fcf977189b2cae1e39de6525f9412714a580b5c6d209d03e7dceab  $tmp/uv.tgz" | sha256sum -c -
        tar -xzf "$tmp/uv.tgz" -C "$tmp" --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
        export UV_PYTHON_INSTALL_DIR="$envdir.python"
        "$tmp/uv" python install 3.10 --no-bin
        python=$("$tmp/uv" python find --managed-python --no-project 3.10)
    fi
fi
usable_python "$python" || fail "Load CPython 3.10–3.12 with venv, ensurepip and headers, or set PYTHON."
"$python" -I -c 'import sys; print("Using", sys.executable, sys.version.split()[0])'
if [[ ! -f $marker ]]; then
    "$python" -m venv "$envdir"
    echo "$cuda $backend ${target:-auto}" > "$marker"
    if [[ -x $tmp/uv ]]; then cp "$tmp/uv" "$envdir/bin/uv"; fi
fi
export PATH="$envdir/bin:$PATH" VIRTUAL_ENV="$envdir"
py="$envdir/bin/python"
if [[ ! -x $envdir/bin/uv ]]; then
    [[ $mode != offline ]] || fail "Missing uv. Rerun --prepare."
    "$py" -m pip install --disable-pip-version-check uv==0.13.15
fi
if [[ -n ${HOTPP_SOURCE:-} ]]; then HOTPP_SOURCE=$(realpath "$HOTPP_SOURCE"); fi
if [[ $mode == offline ]]; then
    [[ -z ${HOTPP_SOURCE:-} ]] || fail "Use the prepared source snapshot without HOTPP_SOURCE."
    if [[ -f $envdir/inputs/local.tar ]]; then HOTPP_SOURCE=prepared; fi
fi
cd "$tmp"
rev=3db3ad3a6400992581cb6c8f97ef190f13ee99bf
mkdir hotpp-src pydyn-src
if [[ -n ${HOTPP_SOURCE:-} ]]; then
    if [[ $mode != offline ]]; then
        mkdir -p "$envdir/inputs"
        tar -C "$HOTPP_SOURCE" --exclude='*.so' --exclude=__pycache__ -cf "$envdir/inputs/local.tar" hotpp README.md setup.py requirements.txt
    fi
    tar --no-same-owner -xf "$envdir/inputs/local.tar" -C hotpp-src
else
    [[ ! -f $envdir/inputs/local.tar ]] || fail "Local-source environment. Set HOTPP_SOURCE or use a new environment."
    digest=cdf4e79e9def26ce741a43619fb16f8b3c413560bec1666fe0f671f07b270ea6
    cache="$envdir/inputs"
    archive="$cache/hotpp-$rev.tar.gz"
    mkdir -p "$cache"
    verify() { printf '%s  %s\n' "$digest" "$1" | sha256sum --check --status; }
    if [[ ! -f $archive ]] || ! verify "$archive"; then
        [[ $mode != offline ]] || fail "HotPP cache missing or invalid. Run --prepare again."
        echo "Downloading HotPP native_cuda $rev"
        curl -fSL --retry 3 --connect-timeout 20 --speed-limit 1024 --speed-time 60 \
            "https://codeload.github.com/tensor4627/HotPP/tar.gz/$rev" -o hotpp.tar.gz
        verify hotpp.tar.gz || fail "HotPP source checksum mismatch."
        mv hotpp.tar.gz "$archive"
    fi
    tar --no-same-owner -xzf "$archive" --strip-components=1 -C hotpp-src
fi
# Only substitute the tested HotPP torch pin. Never silently change a different release.
sed "s/^torch==2\\.11\\.0+cu128$/torch==2.11.0+$backend/" hotpp-src/requirements.txt > requirements.txt
grep -Fxq "torch==2.11.0+$backend" requirements.txt || fail "Expected HotPP torch==2.11.0+$backend."
echo "Checking dependencies in $envdir"
export UV_HTTP_TIMEOUT=${UV_HTTP_TIMEOUT:-300}
if [[ $mode != offline ]]; then
    uv pip install --python "$py" --torch-backend="$backend" -r requirements.txt ninja \
        'numpy<2' cupy-cuda12x==13.6.0 'cmake>=3.20,<4' pybind11 'setuptools<82' wheel
    uv pip check --python "$py"
fi
if [[ $mode == prepare ]]; then
    echo "Dependencies prepared. Run bash install.sh --offline on a GPU node with shared paths and the same modules."
    exit 0
fi
export CMAKE_GENERATOR=Ninja
installed=$("$py" -I -c 'import torch; print(torch.version.cuda)')
[[ $installed == "$runtime" ]] || fail "Expected PyTorch CUDA $runtime, got $installed."
visible=$(probe_gpu "$py")
[[ $visible == "$target" ]] || fail "CUDA driver reports sm_$visible, expected sm_$target."
"$py" -I - "$target" "$backend" <<'PY'
import sys, torch
sm = int(sys.argv[1])
if torch.__version__ != "2.11.0+" + sys.argv[2]:
    raise SystemExit(f"Unexpected Torch {torch.__version__}")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() != divmod(sm,10):
    raise SystemExit("Torch cannot use the allocated GPU")
print(torch.cuda.get_device_name(), torch.__version__, torch.cuda.get_arch_list())
assert torch.ones(1, device="cuda").add_(1).item() == 2
PY
export TORCH_CUDA_ARCH_LIST="$((target/10)).$((target%10))" CUDA_ARCHES="$target" PYDYN_WITH_TORCH=ON
jobs=${SLURM_CPUS_PER_TASK:-3}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || jobs=3
if (( jobs > 3 )); then jobs=3; fi
export CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-$jobs}
echo "$cuda $backend $target" > "$marker"
echo "Building sm_$target with $CMAKE_BUILD_PARALLEL_LEVEL jobs"
# Keep previous in-tree builds and local models out of the wheels.
tar -C "$root" --exclude='*.so' --exclude=__pycache__ -cf - pydyn pyproject.toml setup.py README.md |
    tar --no-same-owner -C pydyn-src -xf -
site=$("$py" -I -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
libs="$site/torch/lib"
for dir in "$site"/nvidia/*/lib "$CUDA_HOME/lib64"; do
    if [[ -d $dir ]]; then libs="$libs:$dir"; fi
done
export LD_LIBRARY_PATH="$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBRARY_PATH="$libs${LIBRARY_PATH:+:$LIBRARY_PATH}"
uv pip install --python "$py" --no-index --no-deps --no-build-isolation --reinstall ./hotpp-src ./pydyn-src
uv pip check --python "$py"
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-$jobs}
"$py" -I "$root/tests/gpu_checks/installed_hotpp.py"
if [[ $routes == native_cuda ]]; then
    echo "Flash skipped on sm_$target. Use --resident --backend native_cuda --no-compile."
fi
# The runtime needs the same toolkit path and shared libraries in new shells.
{
    printf 'source %q\n' "$envdir/bin/activate"
    printf 'export CUDA_HOME=%q CUDA_PATH=%q\n' "$CUDA_HOME" "$CUDA_HOME"
    printf 'export PATH=%q/bin:"$PATH"\n' "$CUDA_HOME"
    printf 'export LD_LIBRARY_PATH=%q${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}\n' "$libs"
    echo 'unset HOTPP_NATIVE_LIBRARY PYTHONPATH PYTHONHOME'
    printf 'export PYDYN_TESTED_BACKENDS=%q\n' "$routes"
} > "$envdir/activate-pydyn"
printf 'Ready. Run: source %q\n' "$envdir/activate-pydyn"
