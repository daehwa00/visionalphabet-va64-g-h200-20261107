#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export VA_REVISION="$(git rev-parse HEAD)"
scratch="$(mktemp -d /app/scratch/va13c.XXXXXXXX)"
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
export PYTHONPATH="$PWD:$PWD/..:$PWD/../pico_golden:$PWD/../saturation:$PWD/../../scripts:$PWD/../../src"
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
cd "$scratch"
python3 - <<'PY'
import json,os,torch,triton,subprocess
from pathlib import Path
p=torch.cuda.get_device_properties(0)
assert torch.cuda.device_count()==1 and (p.major,p.minor)==(9,0) and "H200" in p.name and p.total_memory>130*2**30
info=dict(name=p.name,capability=[p.major,p.minor],sm_count=p.multi_processor_count,
          gib=p.total_memory/2**30,torch=torch.__version__,triton=triton.__version__,
          revision=os.environ['VA_REVISION'],nvcc=subprocess.check_output(['nvcc','--version'],text=True))
print(info)
Path("results/hardware.json").write_text(json.dumps(info))
PY
run_stage() {
    local name=$1 limit=$2 rc=0 left
    shift 2
    left=$((1170-$(date +%s)+started))
    if (( left<=0 ));then echo "$name expired" >>status;return;fi
    if (( limit>left )); then limit=$left;fi
    timeout -k 8 "$limit" "$@" >"$name.log" 2>&1 || rc=$?
    echo "$name $rc $(($(date +%s)-started))" | tee -a status
    if (( rc!=0 ));then tail -c 1100 "$name.log";fi
}
export ALPHABET_V10_LIBRARY="$scratch/build/v103/va_v10_quadrature.so"
export ALPHABET_V12_OPT_LIBRARY="$scratch/build/opt11/va_v12_optimizer.so"
if [[ "${1:-}" == "--verify-fallback" ]];then
    export ALPHABET_V10_SERIAL_LIBRARY="$scratch/build/v103/va_v10_serial.so"
    export ALPHABET_V10_LIBRARY="$ALPHABET_V10_SERIAL_LIBRARY"
    run_stage linked 140 python3 -m va_v10_build --linked-only --architectures 90 --output-dir build/v103
    cp build/v103/compiler_resources.csv results/
    run_stage optimizer 35 python3 -m va_v12_optimizer_build --architectures 90 --output-dir build/opt11
    run_stage checks_carry 120 python3 -u -m va_pass13c_checks carry
    run_stage carry 115 python3 -u -m va_pass13c_sweep carry 128
    python3 -m va_pass13c_pack "$started" "$(date +%s)"
    exit
fi
run_stage scan 180 python3 -m va_v10_build --architectures 90 --output-dir build/v103
run_stage optimizer 60 python3 -m va_v12_optimizer_build --architectures 90 --output-dir build/opt11
select_library() {
    export ALPHABET_V10_SERIAL_LIBRARY="$scratch/build/v103/va_v10_serial.so"
    if [[ "$1" == single ]]; then
        export ALPHABET_V10_SERIAL_LIBRARY="$scratch/build/v103/va_bd_serial.so"
    fi
}
for group in single carry;do
    select_library "$group"
    run_stage "$group" 250 python3 -u -m va_pass13c_collect "$group" 128 256 512 1024 2048
    run_stage "checks_$group" 120 python3 -u -m va_pass13c_checks "$group"
done
run_stage resources 90 python3 -m va_pass13c_resources
# Choose a single fusion follow-up from the measured kernel mix.
if python3 - <<'PY'
import json,sys
from pathlib import Path
x=json.loads(Path("results/single_direct_bf16_2048.json").read_text())["groups_ns"]
sys.exit(0 if sum(t for k,_,_,t in x if k=="Other")>.4*sum(r[-1] for r in x) else 1)
PY
then
    export VA_ENGINE=inductor
    for group in single carry; do
        if (( $(date +%s)-started>880 ));then break;fi
        select_library "$group"
        run_stage "fusion_$group" 255 python3 -u -m va_pass13c_collect "$group" 2048
    done
    run_stage resources_fused 80 python3 -m va_pass13c_resources
fi
python3 -m va_pass13c_pack "$started" "$(date +%s)"
