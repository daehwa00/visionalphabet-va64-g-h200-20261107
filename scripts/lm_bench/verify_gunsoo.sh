#!/usr/bin/env bash
# Run from the experiment root on gunsoo.
set -euo pipefail
[[ $(hostname) == alphabet-3080ti-2 ]]
PYTHON=./env/bin/python
DATA=/home/qai/daehwa/data/lm_fineweb_edu
export CUDA_VISIBLE_DEVICES=GPU-59ac9312-a871-9763-fc47-5d800262961d
export OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p metrics
exec 9>gpu0.lock
flock -n 9
phase=${1:-all}
if [[ $phase != synthetic && ! -s $DATA/data_manifest.json ]]; then
    echo "FineWeb-Edu manifest is missing" >&2
    exit 1
fi
snapshot() {
    ps -eo pid,ppid,user,comm,args > "metrics/$phase.$1.ps"
    awk '
        $4 ~ /^(python[0-9.]*|torchrun|accelerate|cuda.*|nvidia-smi)$/ &&
        $0 !~ /unattended-upgrade-shutdown/ &&
        $0 !~ /supervise_dense_transfer.py --config config.json --interval 15$/ &&
        $0 !~ /\.\/env\/bin\/python -u prepare_fineweb.py$/ {print; found=1}
        END {exit found}
    ' "metrics/$phase.$1.ps"
}
snapshot acquisition
trap 'status=$?; snapshot exit || status=1; exit "$status"' EXIT

run() {
    local name=$1
    shift
    "$PYTHON" -m scripts.lm_bench.train_lm --metrics "metrics/$name.jsonl" "$@"
}
case "${1:-all}" in
    synthetic|all)
        for pairs in 32 64; do
            run "mqar_$pairs" --task mqar --variant "$pairs" --batch 16 --microbatch 8 \
                --steps 120 --eval-every 120 --eval-batches 8
        done
        for mod in 2 3 5; do
            run "state_$mod" --task state --variant "$mod" --batch 16 --microbatch 8 \
                --steps 120 --eval-every 120 --eval-batches 8
        done
        run recall --task recall --length 4096 --batch 8 --microbatch 4 \
            --steps 120 --eval-every 120 --eval-batches 8
        ;;
    fineweb) ;;
    *) exit 2 ;;
esac
if [[ ${1:-all} != synthetic ]]; then
    run speed_1024 --task fineweb --data "$DATA" --length 1024 --batch 16 \
        --microbatch 2 --steps 12 --skip-eval
    run speed_2048 --task fineweb --data "$DATA" --length 2048 --batch 8 \
        --microbatch 1 --steps 12 --skip-eval
    run smoke_fineweb --task fineweb --data "$DATA" --length 1024 --batch 16 \
        --microbatch 2 --steps 100 --eval-every 25 --eval-batches 4 \
        --checkpoint checkpoints/llama_fineweb_100.pt
fi
