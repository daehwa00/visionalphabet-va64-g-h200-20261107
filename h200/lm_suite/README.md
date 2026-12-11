# Whole H200 NVL language-model comparison

The launcher runs ALPHABET-LM and matched Llama against the same FineWeb-Edu token stream. The default 125M preset has 12 layers. The optional 350M preset has 24 layers and audits every layer.

## Candidate and CPU smoke

The checked-in manifest selects ALPHABET-LM-125M v3.1 with 256 modes,
per-mode delta and exact Quadrature Coupling. Its 123,361,536 trainable
parameters compare with 123,587,328 in Llama-125M. One sequence uses
288 KiB of FP32 recurrent state plus a separate 72 KiB causal-convolution
history across 12 layers.

```sh
PYTHONPATH="$PWD/src:$PWD" python -m h200.lm_suite.smoke
```

The smoke uses synthetic local parquet shards and tests ordered token
bytes, progress events, HTTP STOP polling, finite updates with an exact
partial final update, five reduced sequence lengths, and 12-layer FP32
audits. The two loss graphs use full-graph Dynamo capture. The pod
launcher checks the exact commit and empty STOP marker before startup.

## Telemetry and scheduler request

From the Mac, use a persistent Python interpreter for the dedicated launchd receiver. These commands install port 52250 only when the run has been approved.

```sh
artifacts=/Users/daehwa/Projects/VisionAlphabet/artifacts
prep="$artifacts/h200-alphabet-lm-v31-1b-20261211/telemetry"
live="$prep/live.jsonl"
python3 -m h200.lm_suite.mac_telemetry start "$prep" "$live"
python3 -m h200.lm_suite.mac_telemetry verify "$prep" "$live"
```

`verify` checks HTTP 200 for health and the exact SHA-256 receipt for a persisted 12,288-byte POST on each route. Use the secret POST endpoint formed from `tunnel.url`, `/report/`, and the private `.telemetry-token` as `H200_TELEMETRY_URL`. Keep the token out of the source branch and public text. Configure `H200_KILL_SWITCH_URL` to the branch's raw STOP path and `H200_LM_EXPECTED_COMMIT` to the full commit. The scheduler invokes `bash h200/lm_suite/run.sh` from that checkout on one Whole H200 NVL with an NVCC-capable PyTorch runtime.

## Run defaults

| Setting | Default | Configuration |
| --- | --- | --- |
| Model size | 125M | `H200_LM_SIZE=350m` with matching manifest |
| Training corpus | 1B tokens | `H200_LM_TRAIN_TOKENS` accepts 1B–2B |
| Training length | 2,048 | Fixed |
| Tokens per update | 262,144 | `H200_LM_TOKENS_PER_UPDATE=131072` |
| Sequences per microbatch | 8 | `H200_LM_MICROBATCH` must divide the logical batch |
| Validation interval | 250 updates and final update | `H200_LM_EVAL_EVERY` |
| Tokenizer processes | 16 | `H200_LM_TOKENIZER_WORKERS` |

The shard cache and CUDA build live under `/app/scratch/alphabet-lm-v31-1b-20261211`. Model checkpoints, JSONL telemetry, benchmark results, and evaluation summaries live under `/app/output/alphabet-lm-v31-1b-20261211`. A repeated run can resume checkpointed updates with the same commit, data and schedule. Stage 0 times five warmups and 25 measured updates per requested shape in fresh subprocesses. An exact-shape CUDA allocation failure emits `benchmark_oom` with the attempted dimensions. Each successful row records throughput and peak allocation/reservation.

Periodic L2048 perplexity uses the first 1,048,576 validation targets. Final L1K/L2K/L4K/L8K/L16K perplexities use the same first 2,097,152 validation targets. The per-layer FP32 audit uses the first 131,072 targets at L2048. Training uses Seed 501, BF16 autocast, full-graph Inductor, fused AdamW, and exact supervision through the requested token budget. The 1B-token
schedule has 3,814 full updates of 262,144 targets and a final update of 182,784
targets. A separate lookahead token supplies the last label.

Tokenization loads sorted sample-10BT parquet shards at the pinned Hub
revision into pod scratch and encodes local Arrow batches with 16 ordered
workers. It publishes progress at each 50M validated or training tokens
written. STOP is checked at shard boundaries, progress thresholds, and
approximately every four seconds while downloading or encoding. Training
starts only after the corpus manifest and shard checksums verify.

The v3.1 FP32 audit records delta and eigenangles by pole, inversion
fractions, modal residual ratio, the maximum squared-coupling identity
defect, pole half-lives, Q and L RMS, Cayley condition number, dead
SwiGLU gates, and nonfinite counts.
