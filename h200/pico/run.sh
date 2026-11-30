#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rrc_scale_min=${RRC_SCALE_MIN:-0.08}
nr4_stages=${NR4_FEATURE_STAGES:-}
case "$nr4_stages" in
  '') feature_label=baseline ;;
  3) feature_label=s3nr4gcorr ;;
  4) feature_label=s4nr4gcorr ;;
  3,4) feature_label=s34nr4gcorr ;;
  *) echo 'NR4_FEATURE_STAGES must be empty, 3, 4, or 3,4' >&2; exit 2 ;;
esac
if ! [[ $rrc_scale_min =~ ^(0[.][0-9]*[1-9][0-9]*|1([.]0+)?)$ ]]; then
  echo 'RRC_SCALE_MIN must be a decimal in (0, 1], for example 0.20' >&2
  exit 2
fi
run_id="pico-600-lightA-lr40-wd015-rrc${rrc_scale_min#0.}-cooldown541-${feature_label}-20261130"
root="/app/output/in1k-va-$run_id"
mkdir -p "$root/logs"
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
export ALPHABET_ALLOW_FP8=0 ALPHABET_SCAN_SPLIT_BF16=1 LNET_CUDAGRAPHS_ACTIVE=1
export H200_RUN_ID="${H200_RUN_ID:-$run_id}"
export H200_TELEMETRY_URL="${H200_TELEMETRY_URL:-}"
export H200_KILL_SWITCH_URL="${H200_KILL_SWITCH_URL:-https://raw.githubusercontent.com/daehwa00/visionalphabet-va64-g-h200-20261107/h200/pico-v11-600-lightA-lr40-wd015-rrc20-cooldown541-s34nr4gcorr-20261130/h200/pico/STOP}"
unset ALPHABET_SCAN_SPLIT_FP8 ALPHABET_SCAN_SMALL_SPATIAL_FP8
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
c++ -O3 -std=c++17 -fPIC -shared imagenet_uint8_bicubic.cpp -o imagenet_uint8_bicubic.so
workers=$(python -c 'import os; print(max(1,min(24,len(os.sched_getaffinity(0))-2)))')
python -u preflight.py --nr4-feature-stages "$nr4_stages"
exec python -u train.py --root "$root" --data-root /app/data/ImageNet-2012 \
  --epochs 600 --workers "$workers" --prefetch-factor 2 --batch-size 1024 \
  --gradient-accumulation-steps 1 --compact-manifest --clean-loader-workers \
  --clean-augment-from-epoch 541 --nr4-feature-stages "$nr4_stages" --rrc-scale-min "$rrc_scale_min" \
  --fast-gpu-augment --tensor-crop --gpu-randaugment --compile --precision bfloat16 \
  --eval-every 10 --eval-dense-from 570 --checkpoint-every 20 --progress-every 250 \
  --no-val-persistent-workers --dual-eval --resume
