# Whole H200 NVL language-model comparison

The launcher runs ALPHABET-LM and matched Llama against the same FineWeb-Edu token stream. The default 125M preset has 12 layers. The optional 350M preset has 24 layers and audits every layer.

## Apply the approved candidate

Apply the winning model and CUDA patch to the prepared branch. Create `h200/lm_suite/candidate.json` with the approved `candidate_id`, `size` (`125m` or `350m`), and an `alphabet_config` mapping for the winning `AlphabetLMConfig` overrides. The runner locks vocabulary and activation checkpointing to the comparison settings and checks that the models differ in parameter count by less than 5%.

```sh
PYTHONPATH="$PWD/src:$PWD" python -m h200.lm_suite.smoke \
  --candidate h200/lm_suite/candidate.json --size 125m
```

The audit adapter uses the block's `_causal_context`, `_project_evolution`, `evolution`, and `readout` methods. When the winner changes the recurrent controls, verify the adapter still measures the intended per-layer interaction, phase, gate, and pole quantities. The launcher checks its exact commit, candidate manifest, and empty STOP marker before preparing the pod. After authorization, check the pushed branch tip and HTTP 200 with zero bytes for `h200/lm_suite/STOP`.

## Telemetry and scheduler request

From the Mac, use a persistent Python interpreter for the dedicated launchd receiver. These commands install port 52250 only when the run has been approved.

```sh
artifacts=/Users/daehwa/Projects/VisionAlphabet/artifacts
prep="$artifacts/h200-alphabet-lm-prep-20261211"
live="$artifacts/h200_live/alphabet-lm-fineweb-suite-20261211.jsonl"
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

The shard cache and CUDA build live under `/app/scratch/alphabet-lm-fineweb-suite-20261211`. Model checkpoints, JSONL telemetry, benchmark results, and evaluation summaries live under `/app/output/alphabet-lm-fineweb-suite-20261211`. A repeated run can resume checkpointed updates with the same commit, data and schedule. Stage 0 times five warmups and 25 measured updates per requested shape in fresh subprocesses. An exact-shape CUDA allocation failure emits `benchmark_oom` with the attempted dimensions. Each successful row records throughput and peak allocation/reservation.

Periodic L2048 perplexity uses the first 1,048,576 validation targets. Final L1K/L2K/L4K/L8K/L16K perplexities use the same first 2,097,152 validation targets. The per-layer FP32 audit uses the first 131,072 targets at L2048. Training uses Seed 501, BF16 autocast, full-graph Inductor, fused AdamW, and full logical updates through the requested token budget.
