#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
df -h /app/scratch /app/data /dev/shm
export VA_REVISION="$(git rev-parse HEAD)"
scratch="$(mktemp -d /app/scratch/hp30.XXXXXXXX)"
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/cache/cuda" "$scratch/results"
started=$(date +%s)
export CUDA_CACHE_PATH="$scratch/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$scratch/cache/inductor" TRITON_CACHE_DIR="$scratch/cache/triton"
export LNET_LAUNCH_CACHE="$scratch/cache/launch" ALPHABET_LAUNCH_CACHE="$scratch/cache/launch"
export ALPHABET_READER_KERNEL_POLICY=register_sliding_window_all
export ALPHABET_FUSED_FACTORIZED_READER=1 ALPHABET_GENERAL_SCANS=1
export LNET_FUSED_FACTORIZED_READER=1 LNET_GENERAL_SCANS=1
export ALPHABET_COMPILER_FEATURES=single_threaded_backward,async_h2d_prefetch
export TORCHINDUCTOR_COMPILE_THREADS=8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$PWD/../pico:$PWD:$PWD/..:$PWD/../pico_golden:$PWD/../saturation:$PWD/../../scripts:$PWD/../../src"
unset ALPHABET_FAST_BACKBONE ALPHABET_SCAN_SPLIT_FP8 ALPHABET_SCAN_SMALL_SPATIAL_FP8 LNET_CUDAGRAPHS_ACTIVE LNET_COMPILE_MODE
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
export ALPHABET_ALLOW_FP8=0 ALPHABET_SCAN_SPLIT_BF16=1
export TORCHINDUCTOR_SHAPE_PADDING=0 LNET_PERSISTENT_WORKERS=1
export ALPHABET_V10_LIBRARY="$scratch/cache/va_v10_quadrature.so"
export ALPHABET_V10_SERIAL_LIBRARY="$scratch/cache/va_v10_serial.so"
export ALPHABET_V12_OPT_LIBRARY="$scratch/cache/va_v12_optimizer.so"
export MPLCONFIGDIR="$scratch/cache/mpl"
source_dir="$PWD"
cd ../..
git apply --check --whitespace=error h200/master.patch h200/load.patch
git apply --whitespace=error h200/master.patch h200/load.patch
git apply --whitespace=error h200/align.patch
git apply --whitespace=error h200/lite.patch
git apply --whitespace=error h200/ip180.patch
cd "$source_dir"
c++ -O3 -march=native -ffp-contract=off -std=c++17 -fPIC -shared ../pico/imagenet_uint8_bicubic.cpp -o ../pico/imagenet_uint8_bicubic.so
for mod in va_v10_quadrature va_v10_serial va_v12_optimizer; do
  flags=()
  if [[ "$mod" != va_v12_optimizer ]]; then flags+=(--use_fast_math); fi
  nvcc -Xptxas=-v -O3 "${flags[@]}" -std=c++17 -shared -Xcompiler=-fPIC -gencode arch=compute_90,code=sm_90 "$mod.cu" -o "$scratch/cache/$mod.so" 2>"$scratch/cache/$mod.log" || { tail -c 1200 "$scratch/cache/$mod.log"; exit 1; }
done
cd "$scratch"
export VA_PASS10_REPEAT_SERIES=1 VA_FULLSTACK_POLICY=autotune VA_PROFILE_REPEATS=3 VA_BENCH_VARIANT=VA-V10-Nano12 PYTORCH_ALLOC_CONF=expandable_segments:True
python3 -u -m ip_parity
touch heartbeat
python3 -u -m ip180 "$1" >run.log 2>&1 &
pid=$!
while kill -0 "$pid" 2>/dev/null; do
  if (( $(date +%s) - $(stat -c %Y heartbeat) > 1200 )); then
    echo 'No progress for 1200s'
    kill -KILL "$pid" || true
    break
  fi
  sleep 2
done
rc=0
wait "$pid" || rc=$?
tail -c 17000 run.log
exit "$rc"
