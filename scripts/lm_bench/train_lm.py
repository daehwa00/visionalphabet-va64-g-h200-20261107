"""Run with python -m scripts.lm_bench.train_lm from the repository root."""
import argparse
import importlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .llama_baseline import LlamaBaseline
from .model_protocol import ModelConfig
from .synthetic_tasks import SEED, VOCAB, make_batch

EVAL_LENGTHS = {"fineweb": (1024, 2048, 4096), "state": (256, 512),
                "recall": (512, 2048, 4096), "mqar": (512,)}


class TokenStream:
    def __init__(self, root, split):
        manifest = json.loads((root / "data_manifest.json").read_text())
        shards = manifest["train"] if split == "train" else [manifest["validation"]]
        if manifest["dtype"] != "<u2" or not shards:
            raise ValueError("expected little-endian uint16 shards")
        self.shards = []
        for shard in shards:
            file = root / Path(shard["path"]).name
            if file.stat().st_size != 2 * shard["tokens"]:
                raise ValueError(f"wrong size for {file}")
            self.shards.append(np.memmap(file, dtype="<u2", mode="r"))
        self.index = self.position = 0

    def take(self, batch, length):
        remaining = batch * length + 1
        parts = []
        while remaining:
            shard = self.shards[self.index]
            take = min(remaining, len(shard) - self.position)
            parts.append(shard[self.position:self.position + take])
            remaining -= take
            self.position += take
            if self.position == len(shard):
                self.index = (self.index + 1) % len(self.shards)
                self.position = 0
        # Retain the next-token boundary as the next batch's first input.
        if self.position == 0:
            self.index = (self.index - 1) % len(self.shards)
            self.position = len(self.shards[self.index])
        self.position -= 1
        tokens = torch.from_numpy(np.concatenate(parts, dtype=np.int64))
        return tokens[:-1].reshape(batch, length), tokens[1:].reshape(batch, length)


class AlphabetBenchmarkModel(nn.Module):
    """Expose the native Alphabet model through the shared benchmark interface."""

    def __init__(self, native):
        super().__init__()
        self.native = native

    def count_parameters(self):
        return self.native.count_parameters()

    def forward(self, input_ids, labels=None):
        logits = self.native(input_ids)
        if labels is None:
            return logits, None
        active = labels.ne(-100)
        logits = logits[active]
        return logits, F.cross_entropy(logits, labels[active])

    @torch.no_grad()
    def step(self, input_ids, state=None):
        logits, next_state = self.native.step(input_ids, state)
        return logits.unsqueeze(1), next_state

    def state_dict(self, *args, **kwargs):
        return self.native.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        return self.native.load_state_dict(*args, **kwargs)


def build_model(name, config, iso=False):
    if name == "llama":
        return LlamaBaseline(config)
    module = importlib.import_module("alphabet.lm")
    common = dict(vocab_size=config.vocab_size, dim=config.dim, layers=config.layers,
                  heads=config.heads)
    alphabet_config = (module.AlphabetLMConfig.iso_125m(**common) if iso else
                       module.AlphabetLMConfig(ffn_hidden=config.hidden_dim, **common))
    return AlphabetBenchmarkModel(module.AlphabetLM(alphabet_config))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("llama", "alphabet_lm"), default="llama")
    parser.add_argument("--task", choices=EVAL_LENGTHS, required=True)
    parser.add_argument("--variant", type=int)
    parser.add_argument("--length", type=int)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=2)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dim", type=int)
    parser.add_argument("--layers", type=int)
    parser.add_argument("--heads", type=int)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--load-weights", type=Path)
    args = parser.parse_args()
    if min(args.batch, args.microbatch, args.eval_every, args.eval_batches) < 1:
        parser.error("batch and evaluation sizes must be positive")
    if args.steps < 0 or args.warmup < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("invalid training schedule")
    if args.task == "fineweb" and args.data is None:
        parser.error("--data is required for FineWeb-Edu")
    variants = {"state": (2, 3, 5), "mqar": (32, 64)}
    if args.task in variants and args.variant not in variants[args.task]:
        parser.error(f"--variant must be one of {variants[args.task]}")
    args.length = args.length or EVAL_LENGTHS[args.task][0]
    if args.length not in EVAL_LENGTHS[args.task] or (args.task == "state" and args.length != 256):
        parser.error("invalid training length for this task")
    return args


def run(args, emit):
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("native CUDA BF16 is required")
    fineweb = args.task == "fineweb"
    native = args.model == "alphabet_lm"
    iso = fineweb and native and all(
        value is None for value in (args.dim, args.layers, args.heads, args.hidden)
    )
    heads = args.heads or ((32 if native else 12) if fineweb else 4)
    config = ModelConfig(50304 if fineweb else VOCAB, args.dim or (768 if fineweb else 128),
                         args.layers or (12 if fineweb else 2), heads,
                         args.hidden or (2048 if fineweb else 384))
    model = build_model(args.model, config, iso).to(device)
    if native:
        model.native.prepare_cuda()
    if args.load_weights:
        model.load_state_dict(torch.load(args.load_weights, weights_only=True, map_location="cpu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, fused=True, weight_decay=0.1)
    train_rng = torch.Generator().manual_seed(args.seed)
    train_stream = TokenStream(args.data, "train") if fineweb else None
    emit(event="config", model=args.model, task=args.task, variant=args.variant, length=args.length,
         batch=args.batch, microbatch=args.microbatch, seed=args.seed, steps=args.steps,
         warmup=args.warmup, peak_lr=args.lr, parameters=model.count_parameters(),
         config=vars(model.native.config if native else config),
         device=torch.cuda.get_device_name(device),
         capability=torch.cuda.get_device_capability(device), torch_version=torch.__version__)

    def batch_at(size, length, stream, rng):
        pair = stream.take(size, length) if fineweb else make_batch(
            args.task, size, length, args.variant, rng
        )
        return tuple(item.to(device) for item in pair)

    @torch.no_grad()
    def evaluate(step):
        model.eval()
        for length in EVAL_LENGTHS[args.task]:
            rng = torch.Generator().manual_seed(args.seed + 1)
            stream = TokenStream(args.data, "validation") if fineweb else None
            total_loss = correct = count = 0
            size = min(args.microbatch, max(1, args.microbatch * args.length // length))
            for _ in range(args.eval_batches):
                x, y = batch_at(size, length, stream, rng)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits, loss = model(x, y)
                valid = y.ne(-100)
                n = int(valid.sum())
                total_loss += float(loss) * n
                if not fineweb:
                    predictions = logits.argmax(dim=-1)
                    if logits.ndim == 3:
                        predictions = predictions[valid]
                    correct += int((predictions == y[valid]).sum())
                count += n
            mean = total_loss / count
            if not math.isfinite(mean):
                raise FloatingPointError(f"non-finite validation loss at step {step}, L={length}")
            scores = {"ppl": math.exp(mean)} if fineweb else {"accuracy": correct / count}
            emit(event="eval", step=step, length=length, loss=mean, targets=count, **scores)
        model.train()

    if not args.skip_eval:
        evaluate(0)
    for step in range(1, args.steps + 1):
        if step <= args.warmup:
            multiplier = step / args.warmup
        else:
            progress = (step - args.warmup) / max(1, args.steps - args.warmup)
            multiplier = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = args.lr * multiplier
        torch.cuda.synchronize()
        begin = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        # Generate the full batch once so examples are invariant to microbatching.
        x, y = batch_at(args.batch, args.length, train_stream, train_rng)
        batch_loss = torch.zeros((), device=device)
        for micro_x, micro_y in zip(x.split(args.microbatch), y.split(args.microbatch)):
            fraction = micro_x.size(0) / args.batch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(micro_x, micro_y)
            (loss * fraction).backward()
            batch_loss += loss.detach() * fraction
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - begin
        loss = float(batch_loss)
        if not math.isfinite(loss):
            raise FloatingPointError(f"non-finite training loss at step {step}")
        tokens = args.batch * args.length
        emit(event="train", step=step, loss=loss, grad_norm=float(grad), lr=args.lr * multiplier,
             seconds=seconds, tokens=tokens, tokens_per_second=tokens / seconds,
             peak_bytes=torch.cuda.max_memory_allocated(device))
        if not args.skip_eval and (step % args.eval_every == 0 or step == args.steps):
            evaluate(step)

    if args.checkpoint:
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.checkpoint.with_suffix(".partial")
        torch.save(model.state_dict(), temporary)
        temporary.replace(args.checkpoint)


def main():
    args = arguments()
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics.open("x", buffering=1) as log:
        def emit(**record):
            log.write(json.dumps(record, allow_nan=False) + "\n")
        run(args, emit)


if __name__ == "__main__":
    main()
