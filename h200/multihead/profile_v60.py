"""Bounded, isolated B=128 training replay comparison for three pinned checkouts."""

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

BASELINE = "5f823357a288343a14afa9bae23062cdc5840263"
FUSED = "dd7c1b8794e56183cd3d12bd9544594da4bbe3d7"
BATCH = 128
GIB = 2**30


def block_replay(model, name, device, generator, mode):
    import torch
    from architecture import early_blocks
    from alphabet.training_compiler import FullTrainingCudaGraph, backward_training_loss

    _, block, coarse, _ = next(row for row in early_blocks(model) if row[0] == name)
    width = 56 if name in ("S1", "stage1") else 28
    reader = block.pole_input_projection if coarse else block.reader
    inputs = torch.randn(BATCH, width, width, reader.input_channels, device=device,
                         dtype=torch.bfloat16, generator=generator)
    params = tuple(p for p in block.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=0.0006, fused=True, capturable=True)

    def forward(x):
        return block._forward_packed(x, emit_descriptor=False)[0] if coarse else block._forward_packed(x)

    runtime = torch.compile(forward, fullgraph=True, dynamic=False) if mode == "compiled" else forward

    def step(batch):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = runtime(batch[0]).float().square().mean()
        backward_training_loss(loss)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
        optimizer.step()
        return loss.detach(), norm.detach()

    batch = (inputs,)
    return batch, lambda: FullTrainingCudaGraph(block, optimizer, batch, step)


def worker(case, mode, warmups, steps, block):
    import torch
    from torch._dynamo.utils import counters
    from alphabet.training_compiler import FullTrainingCudaGraph
    from pico_golden.train import make_step, update_lrs
    import recipe
    import suite

    device = suite.configure_runtime()
    torch.manual_seed(501)
    generator = torch.Generator(device=device).manual_seed(501)
    model = recipe.build(recipe.TRAIN_VARIANTS[0], device).train()
    if block:
        batch, capture = block_replay(model, block, device, generator, mode)
    else:
        optimizer = recipe.build_optimizer(model)
        update_lrs(optimizer, recipe.learning_rate(0))
        images = torch.randn(BATCH, 3, 224, 224, device=device, generator=generator)
        images = images.contiguous(memory_format=torch.channels_last)
        labels = torch.arange(BATCH, device=device) % 100
        weight, smoothing = recipe.graph_scalars(device)
        weight.fill_(0.6)
        smoothing.fill_(0.05)
        batch = images, labels, labels.roll(1), weight, smoothing

        def capture():
            if mode == "compiled":
                return suite.capture(model, optimizer, batch)[0]
            return FullTrainingCudaGraph(model, optimizer, batch,
                                         make_step(optimizer, tuple(model.parameters()), model))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    capture_start = time.monotonic()
    graph = capture()
    torch.cuda.synchronize()
    capture_seconds = time.monotonic() - capture_start
    capture_peak = torch.cuda.max_memory_allocated()
    capture_reserved = torch.cuda.max_memory_reserved()
    try:
        for _ in range(warmups):
            graph(batch)
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        clocks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(steps)]
        for start, finish in clocks:
            start.record()
            loss, norm = graph(batch)
            finish.record()
        torch.cuda.synchronize()
        times = [start.elapsed_time(finish) for start, finish in clocks]
        if not bool(torch.isfinite(loss) & torch.isfinite(norm)) or graph.capture_count != 1:
            raise RuntimeError("Training replay was nonfinite or capture count was invalid")
        median = statistics.median(times)
        breaks = sum(counters["graph_break"].values()) if mode == "compiled" else None
        report = dict(case=case, mode=mode, scope=block or "full", architecture=model.suite_variant, batch=BATCH,
                      warmups=warmups, steps=steps, torch=torch.__version__,
                      gpu=torch.cuda.get_device_name(device), capture_seconds=capture_seconds,
                      capture_count=graph.capture_count, graph_breaks=breaks,
                      capture_peak_allocated_gib=capture_peak / GIB,
                      capture_peak_reserved_gib=capture_reserved / GIB,
                      resident_allocated_gib=resident / GIB,
                      replay_peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                      replay_peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB,
                      median_ms=median, min_ms=min(times), max_ms=max(times),
                      throughput_img_s=BATCH * 1000 / median)
        print("PROFILE " + json.dumps(report, allow_nan=False), flush=True)
    finally:
        graph.graph.reset()


def verify(root, pin):
    cmd = ("git", "-C", str(root))
    head = subprocess.check_output((*cmd, "rev-parse", "HEAD"), text=True).strip()
    if head != pin:
        raise ValueError(f"Expected {pin} in {root}, found {head}")
    if subprocess.check_output((*cmd, "status", "--porcelain"), text=True).strip():
        raise ValueError(f"Checkout has local changes: {root}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v51", type=Path)
    parser.add_argument("--v60", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--candidate-pin")
    parser.add_argument("--device", help="CUDA_VISIBLE_DEVICES selector for the exclusively assigned GPU")
    parser.add_argument("--mode", choices=("compiled", "eager-graph"), default="eager-graph")
    parser.add_argument("--block", choices=("S1", "stage1", "S2", "stage2"),
                        help="Use an Early block when full-model capture cannot fit")
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.warmups < 1 or args.steps < 3:
        parser.error("Need at least one warmup and three measured replays")
    if args.worker:
        worker(args.worker, args.mode, args.warmups, args.steps, args.block)
        return 0
    if any(v is None for v in (args.v51, args.v60, args.candidate, args.candidate_pin, args.device)):
        parser.error("Provide three checkouts, the candidate pin and one authorized GPU selector")
    if "," in args.device or not args.device:
        parser.error("Select exactly one GPU")

    cases = (("997", args.v51, BASELINE), ("999", args.v60, FUSED),
             ("remat", args.candidate, args.candidate_pin))
    for _, root, pin in cases:
        verify(root, pin)
    deadline = time.monotonic() + 120
    results = []
    for index, (name, root, pin) in enumerate(cases):
        root = root.resolve()
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=args.device, PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join(str(root / path) for path in (
                       "h200/multihead", "h200", "h200/pico_golden", "h200/saturation", "scripts", "src",
                   )),
                   ALPHABET_SCAN_SPLIT_BF16="1", ALPHABET_ALLOW_FP8="0",
                   ALPHABET_FUSED_FACTORIZED_READER="1", ALPHABET_GENERAL_SCANS="1",
                   LNET_FUSED_FACTORIZED_READER="1", LNET_GENERAL_SCANS="1",
                   ALPHABET_COMPILER_FEATURES="single_threaded_backward,async_h2d_prefetch",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1",
                   TORCHINDUCTOR_COMPILE_THREADS="8")
        for key in ("ALPHABET_SCAN_SPLIT_FP8", "ALPHABET_SCAN_SMALL_SPATIAL_FP8",
                    "LNET_CUDAGRAPHS_ACTIVE", "LNET_COMPILE_MODE"):
            env.pop(key, None)
        timeout = (deadline - time.monotonic() - 1) / (len(cases) - index)
        if timeout <= 0:
            break
        scope_args = ["--block", args.block] if args.block else []
        with subprocess.Popen(
            [sys.executable, "-P", str(Path(__file__).resolve()), "--worker", name,
             "--mode", args.mode, "--warmups", str(args.warmups), "--steps", str(args.steps), *scope_args],
            cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True,
        ) as child:
            try:
                output, _ = child.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.communicate()
                results.append(dict(case=name, commit=pin, error="case timed out"))
                continue
        line = next((line for line in output.splitlines() if line.startswith("PROFILE ")), None)
        if child.returncode or line is None:
            results.append(dict(case=name, commit=pin, error="worker failed",
                                diagnostic="\n".join(output.splitlines()[-12:])))
        else:
            results.append(dict(commit=pin, **json.loads(line.removeprefix("PROFILE "))))
    print(json.dumps(results, indent=2, allow_nan=False))
    return 0 if len(results) == len(cases) and not any("error" in r for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
