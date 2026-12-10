#!/usr/bin/env bash
set -euo pipefail
export H200_SUITE_STARTED="${H200_SUITE_STARTED:-$(date +%s)}"
cd "$(dirname "$0")"
run_id=v8-fast-n2late-axial-suite-20261211
root="/app/output/$run_id"
mkdir -p "$root/logs"
exec > >(tee -a "$root/logs/launch-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
exec 9>"$root/training.lock"
flock -n 9
scratch="$(mktemp -d "/app/scratch/$run_id.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
# Remove an incomplete dependency installation from the first launch.
rm -rf -- "$root/runtime"
mkdir -p "$scratch/cache/cuda"
df -Pk /app/scratch /app/output

export H200_AUDIT_ROOT="$root" H200_RUN_ID="${H200_RUN_ID:-$run_id}"
export H200_AUDIT_COMMIT="$(git rev-parse HEAD)"
export H200_KILL_SWITCH_URL="${H200_KILL_SWITCH_URL:-https://raw.githubusercontent.com/daehwa00/visionalphabet-va64-g-h200-20261107/h200/v8-fast-n2late-axial-suite-20261211/h200/multihead/STOP}"
export CUDA_CACHE_PATH="$scratch/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$scratch/cache/inductor" TRITON_CACHE_DIR="$scratch/cache/triton"
export LNET_LAUNCH_CACHE="$scratch/cache/launch" ALPHABET_LAUNCH_CACHE="$scratch/cache/launch"
export ALPHABET_ALLOW_FP8=0 ALPHABET_SCAN_SPLIT_BF16=1
export ALPHABET_FUSED_FACTORIZED_READER=1 ALPHABET_GENERAL_SCANS=1
export LNET_FUSED_FACTORIZED_READER=1 LNET_GENERAL_SCANS=1
export ALPHABET_COMPILER_FEATURES=single_threaded_backward,async_h2d_prefetch
export TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD:$PWD/..:$PWD/../pico_golden:$PWD/../saturation:$PWD/../../scripts:$PWD/../../src"
unset ALPHABET_SCAN_SPLIT_FP8 ALPHABET_SCAN_SMALL_SPATIAL_FP8 LNET_CUDAGRAPHS_ACTIVE LNET_COMPILE_MODE
unset LNET_DATALOADER_WORKERS LNET_PERSISTENT_WORKERS H2_DEPTH H2_RATIO
export PYTHONDONTWRITEBYTECODE=1

if ! python3 -c 'import sys, torch, torchvision, triton; sys.exit((torch.__version__, torchvision.__version__, triton.__version__) != ("2.9.1+cu128", "0.24.1+cu128", "3.5.1"))' 2>/dev/null; then
    envdir="$scratch/runtime"
    mkdir -p "$envdir"
    python3 -m pip install --disable-pip-version-check --target "$envdir/bootstrap" uv==0.11.26
    launch_path="$PYTHONPATH"
    export UV_PYTHON_INSTALL_DIR="$envdir/python" PYTHONPATH="$envdir/bootstrap"
    python3 -m uv python install 3.13.11
    python3 -m uv venv --allow-existing --python 3.13.11 "$envdir/venv"
    python3 -m uv pip install --python "$envdir/venv/bin/python" -r ../saturation/requirements.txt
    export PATH="$envdir/venv/bin:$PATH" PYTHONPATH="$launch_path"
fi

export PATH="/usr/local/cuda/bin:$PATH"
if ! command -v nvcc >/dev/null || ! command -v ptxas >/dev/null; then
    toolkit="$scratch/cache/cuda-toolkit"
    if python3 ../saturation/install_cuda_tools.py "$toolkit"; then
        export CUDA_HOME="$toolkit" PATH="$toolkit/bin:$PATH"
        export CPATH="$toolkit/include${CPATH:+:$CPATH}"
    else
        printf '%s\n' 'Pinned CUDA toolkit bootstrap failed.' >&2
        exit 1
    fi
fi

export ALPHABET_V8_LIBRARY="$scratch/cache/cuda/v8-pass3-sm90.so"
export ALPHABET_AXIAL_LIBRARY="$scratch/cache/cuda/v8-axial-sm90.so"
export ALPHABET_V83_LIBRARY="$scratch/cache/cuda/v83-sm90.so"

compile_library() {
    nvcc --std=c++17 --shared -O3 -Xcompiler=-fPIC -Xptxas=-v --threads 2 \
        -gencode arch=compute_90,code=sm_90 "$1" -o "$2"
}
compile_library v8_late.cu "$ALPHABET_V8_LIBRARY"
compile_library v8_axial.cu "$ALPHABET_AXIAL_LIBRARY"
compile_library v83.cu "$ALPHABET_V83_LIBRARY"
python3 -u suite.py
