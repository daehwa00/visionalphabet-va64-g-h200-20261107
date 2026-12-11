"""Full-model origin, gradient, and B=128 replay gates for V8."""

import argparse
import json
import statistics

import torch
from torch._dynamo.utils import counters

from architecture import PASS5_VARIANTS, SCALED, WAVEFRONT_VARIANTS, early_blocks, late_blocks
import recipe


def origin(device, bf16=False, require=False, variants=WAVEFRONT_VARIANTS):
    torch.manual_seed(812)
    images = torch.randn(2, 3, 224, 224, device=device).contiguous(memory_format=torch.channels_last)
    baseline = recipe.build(SCALED, device, classes=1000).train()
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16):
        expected = baseline(images)[0]
        for variant in variants:
            model = recipe.build(variant, device, classes=1000).train()
            output = model(images)[0]
            finite = bool(output.isfinite().all())
            exact = torch.equal(output.view(torch.int32), expected.view(torch.int32))
            abs_max = (output - expected).abs().max().item()
            print("origin", variant, device, "bf16" if bf16 else "fp32", finite, exact, abs_max, expected.abs().max().item(), flush=True)
            if require:
                assert finite and (exact if device.type == "cpu" else abs_max <= 1e-5)


def corpus(device, dataset_root):
    from torchvision import datasets, transforms
    from v8_wavefront import wavefront

    records = {}
    model = recipe.build(WAVEFRONT_VARIANTS[2], device).train()
    def observe(module, args, tag):
        records[tag] = max(records.get(tag, 0), args[0].detach().norm(dim=-1).amax().item())
    hooks = [block.v8_controls.register_forward_pre_hook(
        lambda module, args, tag=tag: observe(module, args, tag))
        for tag, block in [(t, b) for t, b, *_ in early_blocks(model)] + list(late_blocks(model))]
    transform = transforms.Compose((
        transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ))
    dataset = datasets.ImageFolder(dataset_root, transform=transform)
    with torch.no_grad():
        for indices in torch.linspace(0, len(dataset) - 1, 32).long().split(4):
            images = torch.stack([dataset[i][0] for i in indices]).to(device, memory_format=torch.channels_last)
            model(images)
    for hook in hooks:
        hook.remove()
    envelope = max(1, max(records.values()))
    print("measured_envelopes", json.dumps(records), flush=True)
    torch.manual_seed(501)
    n = 56
    u = torch.randn(1, n, n, 2, 2, device=device)
    u = envelope * u / u.norm(dim=-1, keepdim=True).clamp_min(1)
    pole = torch.zeros(2, 4, 3, 2, device=device)
    pole[..., :2, 0], pole[..., 2, 0] = .95, 1.
    influence = ((1 - .95**n) / .05)**2 - 1
    values = [.99*.25/(4*envelope*influence), -.99/(8*influence), .23, .251]
    controls = torch.tensor(values, device=device).expand(2, -1).contiguous()
    inputs = tuple(t.requires_grad_() for t in (u, pole, controls))
    output = wavefront(*inputs, 2, False)
    grads = torch.autograd.grad(output.mean(), inputs)
    static = wavefront(*inputs, 0, False)
    static_grads = torch.autograd.grad(static.mean(), inputs)
    assert all(v.isfinite().all() for v in (output, *grads))
    float64 = tuple(v.detach().double().requires_grad_() for v in inputs)
    accurate = wavefront(*float64, 2, False)
    accurate_grads = torch.autograd.grad(accurate.mean(), float64)
    errors = [(v.double() - expected).abs().max().item()
              for v, expected in zip((output, *grads), (accurate, *accurate_grads))]
    print("stress_111", envelope, values, output.detach().norm(dim=-1).amax().item(),
          [grad.norm().item() for grad in grads], [grad.norm().item() for grad in static_grads],
          "fp32_vs_fp64", errors, flush=True)


def gradients(variant, device, require=False):
    torch.manual_seed(812)
    model = recipe.build(variant, device).train()
    controls = {name: value for name, value in model.named_parameters() if ".v8_controls." in name}
    optimizer = recipe.build_optimizer(model)
    compiled = torch.compile(model, fullgraph=True)
    peak = {}
    hooks = []
    for tag, block in [(t, b) for t, b, *_ in early_blocks(model)] + list(late_blocks(model)):
        def record(module, args, tag=tag):
            drive = args[0]
            peak[tag] = drive.detach().norm(dim=-1).amax().item()
        hooks.append((block.v8_controls, record))
    handles = [m.register_forward_pre_hook(f) for m, f in hooks]
    with torch.no_grad():
        source = torch.randn(2, 3, 224, 224, device=device).contiguous(memory_format=torch.channels_last)
        model(source)
    for handle in handles:
        handle.remove()
    print("drive_envelopes", variant, json.dumps(peak), flush=True)
    counters.clear()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        source = torch.randn(2, 3, 224, 224, device=device).contiguous(memory_format=torch.channels_last)
        output = compiled(source)[0]
        loss = torch.nn.functional.cross_entropy(output.float(), torch.tensor([0, 1], device=device))
        loss.backward()
        bad = [name for name, value in model.named_parameters()
               if value.grad is None or not value.grad.isfinite().all()]
        zero_inherited = [name for name, value in model.named_parameters()
                          if name not in controls and value.grad is not None and not value.grad.count_nonzero()]
        zero = [name for name, value in controls.items()
                if value.grad is None or (value.grad == 0).any()]
        print("gradient", variant, step + 1, "loss", loss.item(), "bad", bad,
              "zero_control", zero, "zero_inherited", zero_inherited, "breaks", sum(counters["graph_break"].values()), flush=True)
        if require:
            assert loss.isfinite() and not bad and not sum(counters["graph_break"].values())
            if step == 1:
                assert not zero and not zero_inherited
        optimizer.step()


def benchmark(variant, device, kernel_summary=False):
    from suite import capture

    model = recipe.build(variant, device, classes=1000).train()
    optimizer = recipe.build_optimizer(model)
    images = torch.randn(128, 3, 224, 224, device=device).contiguous(memory_format=torch.channels_last)
    targets = torch.arange(128, device=device)
    weight, smoothing = recipe.graph_scalars(device)
    weight.fill_(1)
    smoothing.fill_(0.05)
    batch = images, targets, targets, weight, smoothing
    torch.cuda.reset_peak_memory_stats()
    counters.clear()
    graph, compile_sec = capture(model, optimizer, batch)
    try:
        for _ in range(5):
            graph(batch)
        clocks = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(25)]
        for begin, end in clocks:
            begin.record()
            loss, norm = graph(batch)
            end.record()
        torch.cuda.synchronize()
        print(json.dumps(dict(variant=variant, ms=statistics.median(a.elapsed_time(b) for a, b in clocks),
                              compile_sec=compile_sec, alloc_gib=torch.cuda.max_memory_allocated()/2**30,
                              reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                              finite=bool(torch.isfinite(loss) & torch.isfinite(norm)),
                              graph_breaks=sum(counters["graph_break"].values()))), flush=True)
        if kernel_summary:
            from collections import defaultdict
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
                graph(batch)
                torch.cuda.synchronize()
            names = defaultdict(float)
            for event in trace.events():
                if event.device_type == torch.autograd.DeviceType.CUDA:
                    names[event.name] += event.time_range.elapsed_us() / 1000
            groups = dict(early=sum(t for k,t in names.items() if "early_scan" in k),
                          late=sum(t for k,t in names.items() if "late_scan" in k),
                          all_kernels=sum(names.values()),
                          largest=sorted(names.items(), key=lambda item: -item[1])[:12])
            print(json.dumps({"kernel_summary_ms": groups}), flush=True)
    finally:
        graph.graph.reset()


if __name__ == "__main__":
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=("origin", "gradient", "replay", "corpus"))
    ap.add_argument("--require", action="store_true")
    ap.add_argument("--pass5", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--kernel-summary", action="store_true")
    ap.add_argument("--dataset-root", default="/home/qai/data/ImageNet100_ext4/train")
    ap.add_argument("--variant", default=WAVEFRONT_VARIANTS[1])
    args = ap.parse_args()
    device = torch.device("cpu" if args.cpu else "cuda:0")
    if args.case == "origin":
        origin(device, args.bf16, args.require, PASS5_VARIANTS if args.pass5 else WAVEFRONT_VARIANTS)
    elif args.case == "corpus":
        corpus(device, args.dataset_root)
    elif args.case == "gradient":
        gradients(args.variant, device, args.require)
    else:
        benchmark(args.variant, device, args.kernel_summary)
