#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rrc_scale_min=0.20
NR4_FEATURE_STAGES=""
run_id=pico-lindblad-anchored4x4-postcohg-300-lr40-wd020-rrc20-cd281-20261205
root="/app/output/in1k-va-$run_id"
mkdir -p "$root/logs" "$root/cache/cuda"
export CUDA_CACHE_PATH="$root/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor" TRITON_CACHE_DIR="$root/cache/triton"
export LNET_LAUNCH_CACHE="$root/cache/lnet"
exec > >(tee -a "$root/logs/launch-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
exec 9>"$root/train.lock"
flock -n 9
envdir=$(mktemp -d)
python3 -m pip install --disable-pip-version-check --target "$envdir/bootstrap" uv==0.11.26
export UV_PYTHON_INSTALL_DIR="$envdir/python" PYTHONPATH="$envdir/bootstrap"
python3 -m uv python install 3.13.11
python3 -m uv venv --python 3.13.11 "$envdir/venv"
python3 -m uv pip install --python "$envdir/venv/bin/python" -r requirements.txt
export PATH="$envdir/venv/bin:$PATH" PYTHONPATH="$PWD:$PWD/../../scripts:$PWD/../../src"
export ALPHABET_ALLOW_FP8=0 ALPHABET_SCAN_SPLIT_BF16=1
export H200_RUN_ID="${H200_RUN_ID:-$run_id}"
export H200_TELEMETRY_URL="${H200_TELEMETRY_URL:-}"
export H200_KILL_SWITCH_URL="${H200_KILL_SWITCH_URL:-https://raw.githubusercontent.com/daehwa00/visionalphabet-va64-g-h200-20261107/h200/pico-lindblad-anchored4x4-postcohg-300-lr40-wd020-rrc20-cd281-20261205/h200/pico/STOP}"
unset ALPHABET_SCAN_SPLIT_FP8 ALPHABET_SCAN_SMALL_SPATIAL_FP8 LNET_CUDAGRAPHS_ACTIVE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -O3 -std=c++17 -fPIC -shared imagenet_uint8_bicubic.cpp -o imagenet_uint8_bicubic.so
workers=$(python -c 'import os; print(max(1,min(24,len(os.sched_getaffinity(0))-2)))')
train_args=(
  --root "$root" --data-root /app/data/ImageNet-2012 --run-seeds 501
  --terminal-coherent-mixing --epochs 300 --workers "$workers" --prefetch-factor 2 --batch-size 1024
  --gradient-accumulation-steps 1 --lr 0.004 --wd 0.020 --compact-manifest --clean-loader-workers
  --clean-augment-from-epoch 281 --rrc-scale-min "$rrc_scale_min"
  --nr4-feature-stages "$NR4_FEATURE_STAGES"
  --fast-gpu-augment --tensor-crop --gpu-randaugment --compile --precision bfloat16
  --eval-every 10 --eval-dense-from 280 --checkpoint-every 20 --progress-every 250
  --no-val-persistent-workers --dual-eval --resume
)
python -u preflight.py "${train_args[@]}"
exec python -u train.py "${train_args[@]}"
