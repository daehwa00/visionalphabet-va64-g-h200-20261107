#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/scripts:$PWD/h200:$PWD/h200/multihead:$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
out=/app/output
if [[ ${1:-} == --trap-test ]]; then out=${VA_TEST_LOG_DIR:?}; fi
if [[ ${1:-} != --trap-test ]]; then
    export VA_PREFLIGHT=0 VA_EPOCHS=300 VA_CKPT_EVERY=10 VA_HOOK_MODULE=va_v1.h200_client
    extra=()
    if [[ ${1:-} == --preflight ]]; then
        export VA_PREFLIGHT=1 VA_MAX_RUNTIME_SEC=300 VA_EPOCHS=1
        extra+=(--preflight --steps 20)
        shift
    fi
    model=${1:?specify a VA model}
    shift
    case "$model" in VA-Pico|VA-Nano|VA-Tiny|VA-Small) ;; *) exit 2;; esac
    if [[ ${1:-} == --ckpt-every ]]; then
        [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || exit 2
        export VA_CKPT_EVERY=$2
        shift 2
    fi
    dataset=in1k
    micro=1024
    seen=" "
    while (( $# )); do
        [[ $# -ge 2 && -n $2 && $2 != -* && $seen != *" $1 "* ]] || exit 2
        case "$1" in
            --dataset) [[ $2 == in1k || $2 == in100 ]] || exit 2; dataset=$2 ;;
            --micro-batch-size) [[ $2 =~ ^[1-9][0-9]{0,3}$ ]] || exit 2; micro=$2 ;;
            --workers|--prefetch-factor) [[ $2 =~ ^[0-9]+$ ]] || exit 2 ;;
            --manifest-hash) [[ $2 =~ ^[0-9a-f]{64}$ ]] || exit 2 ;;
            --data-root) ;;
            --resume) [[ $VA_PREFLIGHT == 0 ]] || exit 2 ;;
            *) echo "Unsupported option" >&2; exit 2 ;;
        esac
        seen+="$1 "
        extra+=("$1" "$2")
        shift 2
    done
    if [[ $seen != *" --micro-batch-size "* ]]; then extra+=(--micro-batch-size "$micro"); fi
fi
mkdir -p "$out"
pipe=$(mktemp -d "$out/.pipe.XXXXXXXX")
mkfifo "$pipe/log"
stdbuf -oL -eL tee -a "$out/run.log" < "$pipe/log" &
logger=$!
exec 3>&1 4>&2 > "$pipe/log" 2>&1
child= timer= signal=none
finish() {
    rc=$?
    trap - EXIT
    trap '' INT TERM
    set +e
    [[ -z $timer ]] || kill "$timer" 2>/dev/null
    echo "exit=$rc signal=$signal"
    exec 1>&3 2>&4
    wait "$logger" || rc=1
    if [[ ${VA_PREFLIGHT:-0} == 1 && $rc != 0 ]]; then
        rm -f "$out/preflight_receipt.json"
    fi
    tail -n 60 "$out/run.log" > "$out/final_tail.log"
    printf 'exit=%s signal=%s\n' "$rc" "$signal" > "$out/exit.status"
    rm -f "$pipe/log"
    rmdir "$pipe"
    exit "$rc"
}
watchdog() {
    [[ -z $timer ]] || kill "$timer" 2>/dev/null || true
    python3 -c 'import os,signal,sys,time
time.sleep(float(sys.argv[1]))
pid=int(sys.argv[2])
os.kill(pid,signal.SIGTERM)
time.sleep(40)
if os.getppid()==int(sys.argv[3]):os.kill(pid,signal.SIGKILL)' "$1" "$child" "$$" >/dev/null 2>&1 &
    timer=$!
}
stop() {
    signal=$1
    trap '' INT TERM
    echo "received $signal"
    touch "$out/STOP"
    if [[ -n $child ]]; then
        watchdog 0
        wait "$child" || true
    fi
    exit "$2"
}
trap finish EXIT
trap 'stop TERM 143' TERM
trap 'stop INT 130' INT
if [[ ${1:-} == --trap-test ]]; then
    python3 -u -c 'import pathlib,sys,time
from va_v1.safety import install_term
term=install_term()
p=pathlib.Path(sys.argv[1])
print("ready")
while not term:time.sleep(.02)
assert (p/"STOP").exists()
time.sleep(.25)
print("cooperative SIGTERM")
print("tail flushed")' "$out" &
    child=$!
    wait "$child"
    exit
fi
[[ ! -e "$out/STOP" ]]
[[ $(uname -s) == Linux ]] || exit 2
df -h "$out"
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/app/cache/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/app/cache/torchinductor}
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
unset VA_STARTED
python3 -u -m va_v1.h200_client guard
python3 -u -c 'import torch
if not torch.cuda.is_available() or "H200" not in torch.cuda.get_device_name():raise SystemExit("Expected H200")'
source h200/va_v1/env.sh
native_dir=$(dirname "$ALPHABET_V10_SERIAL_LIBRARY")
timeout --kill-after=20s "${VA_BUILD_TIMEOUT_SEC:-900}" python3 -m va_v10_build --architectures 90,90a --output-dir "$native_dir"
export VA_STARTED=$(date +%s)
python3 -u -m va_v1.train --model "$model" --epochs "$VA_EPOCHS" --batch-size 2048 --ckpt-every "$VA_CKPT_EVERY" --output-dir "$out" "${extra[@]}" &
child=$!
watchdog "$VA_MAX_RUNTIME_SEC"
wait "$child"
child=
kill "$timer" 2>/dev/null || true
timer=
if [[ $VA_PREFLIGHT == 1 ]]; then
    [[ ! -e "$out/STOP" && -s "$out/latest.pt" ]]
    python3 -m va_v1.safety "$out" "$model" "$dataset" "$micro"
    [[ ! -e "$out/STOP" && $(date +%s) -lt $((VA_STARTED + VA_MAX_RUNTIME_SEC)) ]]
    echo "verified preflight receipt, telemetry and backup"
fi
