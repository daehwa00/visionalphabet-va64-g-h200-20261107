#!/usr/bin/env bash
set -euo pipefail

repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$repo"
: "${H200_LM_EXPECTED_COMMIT:?Set the final winning commit from the scheduler request}"
: "${H200_TELEMETRY_URL:?Set the port 52250 tunnel route}"
: "${H200_KILL_SWITCH_URL:?Set the branch STOP URL}"
export H200_LM_COMMIT="$(git rev-parse HEAD)"
test "$H200_LM_COMMIT" = "$H200_LM_EXPECTED_COMMIT"
test -f h200/lm_suite/STOP
test ! -s h200/lm_suite/STOP
candidate="${H200_LM_CANDIDATE:-h200/lm_suite/candidate.json}"
test -s "$candidate"

run=alphabet-lm-v31-1b-20261211
output="/app/output/$run"
scratch="/app/scratch/$run"
mkdir -p "$scratch"
exec 9>"$scratch/training.lock"
flock -n 9
output_choice="$scratch/output-path"
if [ -s "$output_choice" ]; then
    read -r output < "$output_choice"
elif [ "$(df -Pk /app/output | awk 'NR==2 {print $4}')" -lt 8388608 ]; then
    output="$scratch/output"
fi
printf '%s\n' "$output" > "$output_choice"
budget="${H200_LM_TRAIN_TOKENS:-1000000000}"
size="${H200_LM_SIZE:-125m}"
mkdir -p "$output/logs" "$scratch"/{torch_extensions,inductor,triton,cuda,launch,hf,tokenizer,tmp}
exec > >(tee -a "$output/logs/launch-$(date -u +%Y%m%dT%H%M%SZ).log") 2>&1
df -Pk /app/scratch /app/output

export TORCH_EXTENSIONS_DIR="$scratch/torch_extensions" TORCH_CUDA_ARCH_LIST=9.0
export TORCHINDUCTOR_CACHE_DIR="$scratch/inductor" TRITON_CACHE_DIR="$scratch/triton"
export CUDA_CACHE_PATH="$scratch/cuda" HF_HOME="$scratch/hf" TIKTOKEN_CACHE_DIR="$scratch/tokenizer"
export UV_CACHE_DIR=/app/scratch/cache/uv PIP_CACHE_DIR=/app/scratch/cache/pip TMPDIR="$scratch/tmp"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TORCHINDUCTOR_COMPILE_THREADS=8 MAX_JOBS=4
export ALPHABET_LM_CUDA_ARCH=90
export PYTHONPATH="$repo/src:$repo"
export PATH="/usr/local/cuda/bin:$PATH"

runtime="$scratch/runtime"
if ! "$runtime/venv/bin/python" -c 'import torch,huggingface_hub,pyarrow,tiktoken,ninja; assert torch.__version__ == "2.9.1+cu128"' >/dev/null 2>&1; then
    mkdir -p "$runtime"
    python3 -m pip install --disable-pip-version-check --target "$runtime/bootstrap" uv==0.11.26
    export UV_PYTHON_INSTALL_DIR="$runtime/python"
    PYTHONPATH="$runtime/bootstrap" python3 -m uv python install 3.13.11
    PYTHONPATH="$runtime/bootstrap" python3 -m uv venv --allow-existing --python 3.13.11 "$runtime/venv"
    PYTHONPATH="$runtime/bootstrap" python3 -m uv pip install --python "$runtime/venv/bin/python" \
        -r h200/lm_suite/requirements.txt
fi
export PATH="$runtime/venv/bin:$PATH"
preflight() { python -u -m h200.lm_suite.pod_preflight "$@"; }
trap 'status=$?; if [ "$status" -ne 3 ]; then preflight launch_error "$output" --status "$status" || true; fi' ERR
preflight allocated "$output"
if ! command -v nvcc >/dev/null || ! command -v ptxas >/dev/null || ! nvcc --version | grep -q 'release 12\.'; then
    export CUDA_HOME="$scratch/cuda-toolkit"
    python h200/saturation/install_cuda_tools.py "$CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
fi
export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
export TORCH_EXTENSIONS_DIR="$(mktemp -d "$scratch/torch_extensions/launch.XXXXXX")"
build_log="$output/logs/$(basename "$TORCH_EXTENSIONS_DIR")-sm90-build.log"
ALPHABET_LM_VERBOSE_BUILD=1 preflight build "$output" 2>&1 | tee "$build_log"
preflight verify "$output" --build-log "$build_log"
corpus="$scratch/fineweb-$budget"
preflight tokenization "$output"
python -u -m h200.lm_suite.tokenize --output "$corpus" --train-tokens "$budget" \
    --workers "${H200_LM_TOKENIZER_WORKERS:-16}" --events "$output/events.jsonl"
exec python -u -m h200.lm_suite.suite --data "$corpus" --output "$output" \
    --candidate "$candidate" --size "$size" --train-tokens "$budget" \
    --tokens-per-update "${H200_LM_TOKENS_PER_UPDATE:-262144}" \
    --microbatch "${H200_LM_MICROBATCH:-8}" --eval-every "${H200_LM_EVAL_EVERY:-250}"
