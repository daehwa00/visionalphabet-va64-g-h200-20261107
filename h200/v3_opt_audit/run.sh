#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run_id=v3-hopper-opt-20261207
root="/app/output/$run_id"
mkdir -p "$root/logs" "$root/cache/cuda"
exec > >(tee -a "$root/logs/launch-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
exec 9>"$root/audit.lock"
flock -n 9

export H200_AUDIT_ROOT="$root" H200_RUN_ID="${H200_RUN_ID:-$run_id}"
export H200_AUDIT_COMMIT="$(git rev-parse HEAD)"
export H200_KILL_SWITCH_URL="${H200_KILL_SWITCH_URL:-https://raw.githubusercontent.com/daehwa00/visionalphabet-va64-g-h200-20261107/h200/v3-superstack-opt-audit-20261207/h200/v3_opt_audit/STOP}"
export CUDA_CACHE_PATH="$root/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor" TRITON_CACHE_DIR="$root/cache/triton"
export LNET_LAUNCH_CACHE="$root/cache/launch" ALPHABET_LAUNCH_CACHE="$root/cache/launch"
export ALPHABET_ALLOW_FP8=0 ALPHABET_SCAN_SPLIT_BF16=1
export ALPHABET_FUSED_FACTORIZED_READER=1 ALPHABET_GENERAL_SCANS=1
export LNET_FUSED_FACTORIZED_READER=1 LNET_GENERAL_SCANS=1
export ALPHABET_COMPILER_FEATURES=single_threaded_backward,async_h2d_prefetch
export TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$PWD/../pico:$PWD/../../scripts:$PWD/../../src"
unset ALPHABET_SCAN_SPLIT_FP8 ALPHABET_SCAN_SMALL_SPATIAL_FP8 LNET_CUDAGRAPHS_ACTIVE LNET_COMPILE_MODE
unset LNET_DATALOADER_WORKERS LNET_PERSISTENT_WORKERS
export PYTHONDONTWRITEBYTECODE=1

if ! python3 -c 'import sys, torch, torchvision, triton; sys.exit((torch.__version__, torchvision.__version__, triton.__version__) != ("2.9.1+cu128", "0.24.1+cu128", "3.5.1"))' 2>/dev/null; then
    envdir="$root/runtime"
    mkdir -p "$envdir"
    python3 -m pip install --disable-pip-version-check --target "$envdir/bootstrap" uv==0.11.26
    launch_path="$PYTHONPATH"
    export UV_PYTHON_INSTALL_DIR="$envdir/python" PYTHONPATH="$envdir/bootstrap"
    python3 -m uv python install 3.13.11
    python3 -m uv venv --allow-existing --python 3.13.11 "$envdir/venv"
    python3 -m uv pip install --python "$envdir/venv/bin/python" -r requirements.txt
    export PATH="$envdir/venv/bin:$PATH" PYTHONPATH="$launch_path"
fi

export PATH="/usr/local/cuda/bin:$PATH"
if ! command -v nvcc >/dev/null || ! command -v ptxas >/dev/null; then
    toolkit="$root/cache/cuda-toolkit"
    if python3 install_cuda_tools.py "$toolkit"; then
        export CUDA_HOME="$toolkit" PATH="$toolkit/bin:$PATH"
        export CPATH="$toolkit/include${CPATH:+:$CPATH}"
    else
        printf '%s\n' 'Pinned CUDA toolkit bootstrap failed. The audit will report the affected checks.'
    fi
fi

c++ -O3 -std=c++17 -fPIC -shared ../pico/imagenet_uint8_bicubic.cpp -o ../pico/imagenet_uint8_bicubic.so
mkdir -p "$root/baseline"
git -C "$(git rev-parse --show-toplevel)" archive 4daf0bc3532431e436719dc5f0a4ba9dd9f47ee4 src scripts | tar -x -C "$root/baseline"
exec python3 -u paired.py
