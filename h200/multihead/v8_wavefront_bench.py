"""Measure isolated B=128 forward and adjoint CUDA Graph replays."""

import gc
import json
import statistics

import torch

from v8_wavefront import wavefront


def bench(mode, size, heads, crop):
    def loss(u, p, c):
        return wavefront(u, p, c, mode, crop, size >= 28).square().mean()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    u = torch.randn(128, size, size, heads, 2, device="cuda") * 0.15
    poles = torch.randn(heads, 4, 3, 2, device="cuda") * 0.2
    poles[:, :, :2] *= 0.85 / poles[:, :, :2].norm(dim=-1, keepdim=True)
    control = torch.tensor([0.0001, 0.0002, 0.0, 1.0], device="cuda").repeat(heads, 1)
    inputs = tuple(t.requires_grad_() for t in (u, poles, control))
    compiled = torch.compile(loss, fullgraph=True)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            torch.autograd.grad(compiled(*inputs), inputs)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.autograd.grad(compiled(*inputs), inputs)
    for _ in range(5):
        graph.replay()
    samples = []
    for _ in range(3):
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(15):
            graph.replay()
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) / 15)
    if not all(t.isfinite().all().item() for t in captured):
        raise RuntimeError("non-finite captured adjoint")
    print(json.dumps(dict(mode=mode, size=size, heads=heads, crop=crop, batch=128,
                          ms=statistics.median(samples), windows_ms=samples,
                          alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                          reserved_gib=torch.cuda.max_memory_reserved() / 2**30)), flush=True)


if __name__ == "__main__":
    torch.manual_seed(138)
    for n, heads, crop in ((56, 8, False), (28, 16, True), (14, 32, False), (7, 32, False)):
        for mode in range(3):
            bench(mode, n, heads, crop)
            gc.collect()
            torch._dynamo.reset()
