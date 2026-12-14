#!/usr/bin/env bash
# Offline selection checks. No packages, drivers or GPU required.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
unset PYDYN_ENV PYDYN_CUDA PYDYN_GPU
bash -n install.sh
reject() {
    local reason=$1 msg
    shift
    if msg=$(bash install.sh --plan "$@" 2>&1); then
        echo "Unexpected success for $*" >&2
        exit 1
    fi
    [[ $msg == *"$reason"* ]] || { echo "$msg" >&2; exit 1; }
}
for pair in P100:60 V100:70 "RTX 2080 Ti:75" A100:80 A800:80 3090:86 4090:89 H100:90 H200:90 B100:100 B200:100 5090:120; do
    gpu=${pair%:*}
    sm=${pair#*:}
    for cuda in 12.6 12.8 12.9; do
        if (( sm >= 100 )) && [[ $cuda == 12.6 ]]; then
            reject Blackwell --gpu "$gpu" --cuda "$cuda"
            continue
        fi
        wheel=cu${cuda//./}
        routes=flash,native_cuda
        if (( sm < 75 )); then wheel=cu126; fi
        if (( sm < 80 )); then routes=native_cuda; fi
        plan=$(bash install.sh --plan --gpu "$gpu" --cuda "$cuda")
        grep -Fxq "Target sm_$sm | CUDA $cuda | Torch 2.11.0+$wheel | $routes" <<< "$plan"
        [[ $plan == *"/cuda${cuda//./}-$wheel-sm$sm" ]]
    done
done
reject 'Unknown GPU' --gpu invalid --cuda 12.9
reject 'Unsupported CUDA' --gpu P100 --cuda 13.0
reject 'Choose one installation mode' --offline
echo "PASS 36 GPU/toolkit combinations and invalid inputs"
