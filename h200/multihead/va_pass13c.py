"""Bounded full-step benchmark for both scan schedules."""
import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median
import time

import torch
from torch._dynamo.utils import counters

import recipe
import suite
from alphabet.training_compiler import Even42StemMap, FullTrainingCudaGraph
from v8_backbone import COHERENT_CARRY, TRIG_RESINIT


def direct_capture(model, optimizer, batch):
    # Preserve the fixed block exponential and the complete #997 step while
    # avoiding repeated Inductor code generation across the shape sweep.
    stems = [name for name, mod in model.named_modules()
             if getattr(getattr(mod, "orthogonal_map", None), "name", None) == "matrix_exp"]
    assert len(stems) <= 1
    if stems:
        model.set_submodule(stems[0], Even42StemMap(model.get_submodule(stems[0]).base))
    step = suite.make_step(optimizer, tuple(model.parameters()), model)
    return FullTrainingCudaGraph(model, optimizer, batch, step)


def profile_one(graph, batch):
    from torch.profiler import profile, ProfilerActivity
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        begin.record()
        graph(batch)
        end.record()
        torch.cuda.synchronize()
    events = [(event.name, event.time_range.elapsed_us() / 1000)
              for event in trace.events() if event.device_type == torch.autograd.DeviceType.CUDA]
    assert events
    return dict(profile_ms=begin.elapsed_time(end), events=events)


def bench(variant, batch_size, fp8=False, engine="direct", samples=25):
    suite.configure_runtime()
    torch.manual_seed(501)
    model = recipe.build(variant, "cuda", classes=1000).train()
    if fp8:
        from va_pass11_fp8 import enable_fp8_backbone
        enable_fp8_backbone(model)
    optimizer = recipe.build_optimizer(model)
    params = tuple(model.parameters())
    linked = [p for group in optimizer.param_groups for p in group["params"]]
    assert set(linked) == set(params) and len(linked) == len(params)
    assert any(type(m).__name__ == "LivePolewiseComplexRMS" for m in model.modules())
    assert any(n.endswith("standardizer.ema_weight") for n in model.state_dict())
    images = torch.randn(batch_size, 3, 224, 224, device="cuda").contiguous(
        memory_format=torch.channels_last)
    labels = torch.arange(batch_size, device="cuda") % 1000
    weight, smoothing = recipe.graph_scalars("cuda")
    batch = (images, labels, labels, weight.fill_(1), smoothing.fill_(.05))
    torch.cuda.reset_peak_memory_stats()
    counters.clear()
    start = time.monotonic()
    graph = (suite.capture(model, optimizer, batch)[0] if engine == "inductor"
             else direct_capture(model, optimizer, batch))
    try:
        torch.cuda.synchronize()
        capture_seconds = time.monotonic() - start
        checks = []
        for step in range(5):
            loss, norm = graph(batch)
            if step < 2:
                grads = [p.grad for p in params if p.requires_grad]
                assert all(g is not None for g in grads)
                norms = torch.stack(torch._foreach_norm(grads))
                checks.append(dict(step=step+1, live=len(grads), finite=bool(norms.isfinite().all()),
                                   zero=int((norms == 0).sum()), loss=loss.item(), norm=norm.item()))
        marks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                 for _ in range(samples)]
        for a, b in marks:
            a.record()
            loss, norm = graph(batch)
            b.record()
        torch.cuda.synchronize()
        times = [a.elapsed_time(b) for a, b in marks]
        result = dict(variant=variant, batch=batch_size, fp8=fp8, engine=engine, samples=times,
                      ms=median(times), captures=graph.capture_count, capture_s=capture_seconds,
                      breaks=sum(counters["graph_break"].values()) if engine == "inductor" else None,
                      peak=torch.cuda.max_memory_allocated()/2**30,
                      reserved=torch.cuda.max_memory_reserved()/2**30, gradients=checks,
                      finite=bool(loss.isfinite() & norm.isfinite()), loss=float(loss), norm=float(norm))
        result.update(profile_one(graph, batch))
        return result
    finally:
        graph.graph.reset()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--carry", action="store_true")
    parser.add_argument("--fp8-backbone", action="store_true")
    parser.add_argument("--engine", choices=("direct", "inductor"), default="direct")
    parser.add_argument("--samples", type=int, default=25)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    row = bench(COHERENT_CARRY if args.carry else TRIG_RESINIT, args.batch,
                args.fp8_backbone, args.engine, args.samples)
    print(json.dumps({k:v for k,v in row.items() if k != "events"}))
