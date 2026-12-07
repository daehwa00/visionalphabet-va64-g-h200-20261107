"""Whole H200 benchmark with per-case isolation and immediate telemetry."""
import argparse
from contextlib import nullcontext
import hashlib
from itertools import chain, repeat
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import traceback

from telemetry import AuditStopped, RUN_ID, Telemetry, encode, redact

ROOT = Path(os.getenv("H200_AUDIT_ROOT", "/app/output/" + RUN_ID))
DATASET = Path("/app/data/ImageNet-2012")
DEFAULT = "compile_default"
GRAPH = "compile_even42_cudagraph"
AUTOTUNE = "compile_max_autotune_no_cg"
REDUCE = "compile_reduce_overhead"
SYNTHETIC_CASES = {
    512: ("eager_bf16", DEFAULT, GRAPH, AUTOTUNE, REDUCE),
    1024: (DEFAULT, GRAPH, AUTOTUNE),
    2048: (DEFAULT, GRAPH),
}
DATASET_IMAGES = 1_281_167
WARMUP = 5
SYNTHETIC_STEPS = 25
REAL_STEPS = 50
PROFILE_STEPS = 5


def project(images_per_s):
    return {str(epochs): DATASET_IMAGES * epochs / images_per_s / 3600 for epochs in (300, 600)}


def finite_number(value):
    return value if math.isfinite(value) else None


def preflight():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("CPU preflight requires CUDA_VISIBLE_DEVICES=''")
    import torch
    from model_contract import build, optimizer_contract

    torch.set_num_threads(1)
    _, contract = optimizer_contract(build("cpu"))
    Telemetry(run_id=f"{RUN_ID}-dry-run").report("cpu_preflight", contract)
    return 0


def real_batches(workers, batch_size):
    import numpy as np
    import torch
    from gpu_audit import GIB
    from model_contract import SEED
    import imagenet100_data_runtime as data
    import shutil

    depth = int(os.environ.get("LOADER_DEPTH", "4"))
    loader, _ = data.loaders(
        DATASET, batch_size=batch_size, workers=workers, prefetch_factor=depth, chunk_training_batches=True,
        training_generator=torch.Generator().manual_seed(SEED), clean_loader_workers=True,
        fast_gpu_augment=True, compact_manifest=True, tensor_crop=True, gpu_randaugment=True,
        rrc_scale_min=0.20, randaugment_num_ops=2, randaugment_magnitude=3, random_erasing_prob=0.0,
    )
    if len(loader.dataset) != DATASET_IMAGES or len(loader.dataset.classes) != 1000:
        raise RuntimeError(f"ImageNet train manifest is {len(loader.dataset)} images / {len(loader.dataset.classes)} classes")
    shm = shutil.disk_usage("/dev/shm").free
    one_batch = batch_size * 3 * 224 * 224
    if shm < one_batch * 2:
        raise RuntimeError(f"/dev/shm has {shm / GIB:.2f} GiB free, less than two uint8 training batches")
    print(f"ImageNet workers={workers}, prefetch_factor={depth}, task_images={loader.batch_size}, /dev/shm free={shm / GIB:.2f} GiB", flush=True)
    decisions = np.random.default_rng(SEED)
    permutation_generator = torch.Generator(device="cuda").manual_seed(SEED + 1)
    batches = data.device_batches(loader, torch.device("cuda", 0), channels_last=True)
    try:
        for x, target in batches:
            partner = target
            weight = 1.0
            if decisions.random() < 0.3:
                weight = float(decisions.beta(0.1, 0.1))
                permutation = torch.randperm(batch_size, device=x.device, generator=permutation_generator)
                x = torch.lerp(x, x[permutation], 1.0 - weight).contiguous(memory_format=torch.channels_last)
                partner = target[permutation]
            return_weight = torch.full((), weight, device=x.device)
            yield x, target, partner, return_weight
    finally:
        batches.close()
        data.close_persistent_loader(loader)


def synthetic_batch(batch_size):
    import torch
    from model_contract import SEED

    generator = torch.Generator(device="cuda").manual_seed(SEED + 2)
    x = torch.randn((batch_size, 224, 224, 3), generator=generator, device="cuda").permute(0, 3, 1, 2)
    target = torch.randint(1000, (batch_size,), generator=generator, device="cuda")
    return x, target


def training_step(model, optimizer, mode, first_batch, real, profiling):
    import torch
    from torch.nn import functional as F
    from torch.profiler import record_function
    from alphabet.training_compiler import Even42TrainingCudaGraph, backward_training_loss

    params = tuple(model.parameters())

    def make_step(runtime):
        check_initial = mode == DEFAULT and not real and os.getenv("H200_VERIFY_RAW_GRADS") == "1"
        def step(batch):
            nonlocal check_initial
            if mode == REDUCE:
                torch.compiler.cudagraph_mark_step_begin()
            optimizer.zero_grad(set_to_none=True)
            x, target, *mix = batch
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = runtime(x)
                logits = out if isinstance(out, torch.Tensor) else out[0]
                loss = F.cross_entropy(logits, target, label_smoothing=0.05)
                if mix:
                    partner, weight = mix
                    other = F.cross_entropy(logits, partner, label_smoothing=0.05)
                    loss = torch.lerp(other, loss, weight)
            backward_training_loss(loss)
            if check_initial:
                check_initial = False
                checks = torch.stack([torch.isfinite(p.grad).all() for p in params]).tolist()
                if not all(checks):
                    names = [name for (name, _), ok in zip(model.named_parameters(), checks) if not ok]
                    raise FloatingPointError(f"Before clipping: loss={loss.item()}, nonfinite grads={names}")
            with record_function("audit.update") if profiling else nullcontext():
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, foreach=True)
                optimizer.step()
            return loss.detach(), norm.detach()
        return step

    if mode == GRAPH:
        return Even42TrainingCudaGraph(
            model, optimizer, first_batch, make_step,
        )
    if mode == "eager_bf16":
        return make_step(model)
    options = {"fullgraph": True, "dynamic": False}
    if mode == DEFAULT:
        options["options"] = {"triton.cudagraphs": False}
    elif mode == AUTOTUNE:
        options["mode"] = "max-autotune-no-cudagraphs"
    elif mode == REDUCE:
        options["mode"] = "reduce-overhead"
    return make_step(torch.compile(model, **options))


def finite_after_window(model, optimizer):
    import torch

    state = [v for group in optimizer.state.values() for v in group.values() if isinstance(v, torch.Tensor)]
    tracked = [*model.parameters(), *state]
    return bool(torch.stack([torch.isfinite(t).all() for t in tracked]).all().item())


def gradient_probe(model, mode, batch_size, scratch):
    import numpy as np
    import torch

    parameters = list(model.parameters())
    grads = [p.grad for p in parameters if p.grad is not None]
    coverage = len(grads)
    if coverage != len(parameters):
        raise RuntimeError(f"Step 0 has {coverage}/{len(parameters)} gradient tensors")
    if batch_size not in (512, 1024) or mode not in (DEFAULT, GRAPH):
        return dict(step0_grad_tensors=coverage)
    # clip_grad_norm_ applies the same coefficient to both arms. Keep actual full
    # gradients on the H200 solely through the parity comparison.
    flat = torch.cat([grad.detach().flatten().float() for grad in grads]).cpu().numpy()
    np.save(scratch / f"{batch_size}-{mode}.npy", flat, allow_pickle=False)
    return dict(step0_grad_tensors=coverage, gradient_sizes=[p.numel() for p in grads], step0_grad_sha256=hashlib.sha256(flat.tobytes()).hexdigest())


def measure(args, emit):
    import torch
    from torch._dynamo.utils import counters
    from torch.profiler import record_function
    from gpu_audit import GIB, Utilization, profile_steps
    from model_contract import build, optimizer_contract

    mode, batch_size, workers = args.mode, args.batch_size, args.workers
    real = args.kind in ("real", "worker_sweep") or args.kind == "profile" and workers > 0
    profiling = args.kind == "profile"
    profile_after = real and not profiling and os.getenv("H200_PROFILE_AFTER") == "1"
    model = build("cuda")
    optimizer, _ = optimizer_contract(model)
    counters.clear()
    torch.cuda.reset_peak_memory_stats()
    batches = real_batches(workers, batch_size) if real else repeat(synthetic_batch(batch_size))
    graph = None
    try:
        setup_start = time.perf_counter()
        first = next(batches)
        reference_path = ROOT / f"reference-{os.getenv('VALIDATION_ARCH')}-{batch_size}.pt"
        if os.getenv("SAVE_BASELINE_REFERENCE") == "1":
            torch.save(tuple(t.cpu() for t in first), reference_path.with_suffix(".batch"))
            # Archive the actual #976 graph update at the same fixed parameters and first image batch.
            ref_step = training_step(model, optimizer, GRAPH, first, real, False)
            try:
                loss, _ = ref_step(first)
                grads = torch.cat([p.grad.detach().flatten() for p in model.parameters()]).cpu()
                torch.save((loss.item(), grads), reference_path)
                emit("baseline_reference", dict(loss=loss.item(), gradients=grads.numel(),
                     capture_count=ref_step.capture_count, graph_breaks=sum(counters["graph_break"].values())))
            finally:
                ref_step.graph.reset()
            return
        control_path=ROOT / f"wave2-control-{os.getenv('VALIDATION_ARCH')}-{batch_size}.pt"
        record_control=os.getenv("WAVE3_RECORD_CONTROL")=="1"
        compare_control=os.getenv("WAVE3_COMPARE_CONTROL")=="1" and control_path.is_file()
        if (record_control or compare_control) and reference_path.with_suffix(".batch").is_file():
            first=tuple(t.cuda() for t in torch.load(reference_path.with_suffix(".batch")))
        external_reference = None
        if os.getenv("COMPARE_BASELINE_REFERENCE") == "1" and reference_path.is_file() and reference_path.with_suffix(".batch").is_file():
            first = tuple(t.cuda() for t in torch.load(reference_path.with_suffix(".batch")))
            external_reference = torch.load(reference_path)
        elif os.getenv("COMPARE_BASELINE_REFERENCE") == "1":
            emit("reference_unavailable", dict(reason="Archived reference failed; continue independent selected-mode and timing measurements"))
        if os.getenv("H200_NCU_CHILD")=="1":
            step=training_step(model,optimizer,mode,first,True,False)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            step(first)
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        mode_reference=ROOT/f"wave3-compiled-default-{os.getenv('VALIDATION_ARCH')}-{batch_size}.pt"
        reference=torch.load(mode_reference) if os.getenv("WAVE3_READ_MODE_REF")=="1" and mode_reference.exists() else None
        if os.getenv("H200_SAME_BATCH_PARITY")=="1":
            baseline = build("cuda")
            baseline_optimizer, _ = optimizer_contract(baseline)
            baseline_step = training_step(baseline,baseline_optimizer,DEFAULT,first,True,False)
            baseline_loss, _ = baseline_step(first)
            reference = (baseline_loss.item(), torch.cat([p.grad.detach().flatten() for p in baseline.parameters()]).cpu())
            if os.getenv("WAVE3_SAVE_MODE_REF")=="1":torch.save(reference,mode_reference)
            del baseline, baseline_optimizer, baseline_step, baseline_loss
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        source = chain((first,), batches)
        compile_start = time.perf_counter()
        step = training_step(model, optimizer, mode, first, real, profiling or profile_after)
        torch.cuda.synchronize()
        compile_capture_seconds = time.perf_counter() - compile_start
        if mode == GRAPH:
            graph = step

        fetch_seconds = []
        def one_step():
            with record_function("audit.data") if profiling or profile_after else nullcontext():
                before_fetch = time.perf_counter()
                batch = next(source)
                fetch_seconds.append(time.perf_counter()-before_fetch)
            return step(batch)

        warm = []
        grad_hashes = []
        for i in range(WARMUP):
            warm.append(tuple(v.clone() for v in one_step()))
            if i == 0 and not profiling:
                probe = gradient_probe(model, mode, batch_size, args.scratch)
                if record_control or compare_control:
                    actual=torch.cat([p.grad.detach().flatten() for p in model.parameters()]).cpu()
                    loss0=warm[0][0].item()
                    if record_control:torch.save((loss0,actual),control_path)
                    if compare_control:
                        base_loss,control=torch.load(control_path)
                        diff=actual-control
                        emit("prior_parity",dict(loss_delta=loss0-base_loss,max_abs_grad_delta=diff.abs().max().item(),
                            relative_grad_l2=(diff.norm()/control.norm()).item(),exact_gradient=torch.equal(actual,control)))
                    del actual
                if external_reference is not None:
                    grad = torch.cat([p.grad.detach().flatten() for p in model.parameters()]).cpu()
                    base_loss, base_grad = external_reference
                    diff = grad - base_grad
                    offset = 0
                    mismatches = {}
                    for name, param in model.named_parameters():
                        length = param.numel()
                        error = diff[offset:offset+length].abs().max().item()
                        if error:
                            mismatches[name] = error
                        offset += length
                    emit("kernel_parity", dict(parameter_max_abs=mismatches, loss_delta=warm[0][0].item()-base_loss,
                        max_abs_grad_delta=diff.abs().max().item(),
                        relative_grad_l2=(diff.norm()/base_grad.norm()).item(),
                        exact_gradient=torch.equal(grad,base_grad)))
                    del external_reference, grad, base_grad, diff
                if reference is not None:
                    active = torch.cat([p.grad.detach().flatten() for p in model.parameters()]).cpu()
                    delta = active - reference[1]
                    emit("parity",dict(batch_size=batch_size, mode=mode,
                        loss_delta=float(warm[0][0])-reference[0],
                        exact_gradient=torch.equal(active,reference[1]),
                        max_abs_grad_delta=float(delta.abs().max()),
                        relative_grad_norm_pct=float(100*delta.norm()/reference[1].norm()),
                        finite=bool(torch.isfinite(active).all()) and bool(torch.isfinite(reference[1]).all())))
                    del active,delta,reference
                    reference=None
            if i < 4 and not real and not profiling and batch_size in (512, 1024):
                grads = torch.cat([p.grad.detach().flatten().float() for p in model.parameters()])
                if not torch.isfinite(grads).all().item():
                    raise FloatingPointError(f"Nonfinite gradient on warmup step {i}")
                grad_hashes.append(hashlib.sha256(grads.cpu().numpy().tobytes()).hexdigest())
        torch.cuda.synchronize()
        if getattr(args, "hash_only", False):
            emit("replay", {"warmup_gradient_hashes":grad_hashes,
                            "warmup_losses":[float(v[0]) for v in warm[:4]]})
            return
        warmup_and_setup_s = time.perf_counter() - setup_start
        setup_gib = torch.cuda.max_memory_allocated() / GIB
        setup_reserved_gib = torch.cuda.max_memory_reserved() / GIB
        torch.cuda.reset_peak_memory_stats()
        if profiling:
            input_kind = "imagenet" if real else "synthetic"
            destination = ROOT / f"trace-{mode}-{input_kind}.json"
            prof = profile_steps(one_step, PROFILE_STEPS, destination)
            emit("profile", dict(mode=mode, batch_size=batch_size, input=input_kind,
                                 workers=workers, trace_remote_path=str(destination), **prof))
            return

        steps = SYNTHETIC_STEPS if args.kind == "synthetic" else REAL_STEPS
        if args.kind == "worker_sweep":
            steps = 12
        with Utilization() as util:
            torch.cuda.synchronize()
            start = time.perf_counter()
            fetch_seconds.clear()
            timed = []
            windows = []
            for _ in range(steps):
                before = time.perf_counter()
                timed.append(tuple(v.clone() for v in one_step()))
                torch.cuda.synchronize()
                windows.append(time.perf_counter()-before)
            torch.cuda.synchronize()
            finish = time.perf_counter()
        elapsed = finish - start
        peak_alloc = torch.cuda.max_memory_allocated() / GIB
        peak_reserved = torch.cuda.max_memory_reserved() / GIB
        # Reading scalar results after timing avoids one device synchronization per batch.
        metrics = torch.stack([torch.stack(o) for o in (*warm, *timed)]).cpu()
        images_per_s = batch_size * steps / elapsed
        picture = dict(status="ok", mode=mode, batch_size=batch_size, warmup_steps=WARMUP,
                       timed_steps=steps, compile_capture_seconds=compile_capture_seconds,
                       compiler_forward_seconds=getattr(graph, "compiler_seconds", None), ms_per_step=1000 * elapsed / steps,
                       images_per_s=images_per_s, elapsed_s=elapsed, peak_alloc_gib=peak_alloc,
                       host_fetch_seconds=fetch_seconds.copy(), peak_reserved_gib=peak_reserved, setup_peak_alloc_gib=setup_gib,
                       setup_peak_reserved_gib=setup_reserved_gib, warmup_and_setup_s=warmup_and_setup_s,
                       step0_loss=finite_number(float(metrics[0, 0])),
                       step0_grad_norm=finite_number(float(metrics[0, 1])),
                       warmup_gradient_hashes=grad_hashes, warmup_losses=metrics[:4, 0].tolist(), step3_loss=finite_number(float(metrics[3, 0])),
                       all_finite=bool(torch.isfinite(metrics).all()) and finite_after_window(model, optimizer),
                       dynamo_graph_breaks=sum(counters["graph_break"].values()),
                       dynamo_unique_graphs=counters["stats"]["unique_graphs"],
                       inductor_cudagraph_skips=counters["inductor"]["cudagraph_skips"],
                       capture_count=graph.capture_count if graph else None,
                       projected_hours=project(images_per_s), **probe)
        if batch_size==2048:
            from alphabet.channel_cayley import cayley
            modules=[m for m in model.modules() if hasattr(m,"channel_cayley_raw")]
            with torch.no_grad():
                raw=torch.cat([m.channel_cayley_raw for m in modules])
                # Include a nonzero deterministic stress probe alongside actual post-window weights.
                sample=torch.randn((256,16),device=raw.device,generator=torch.Generator(device=raw.device).manual_seed(713))*.2
                def gram(q):
                    re,im=cayley(q)
                    eye=torch.eye(4,device=re.device,dtype=torch.complex128)
                    w=torch.complex(re.double(),im.double())+eye
                    return torch.linalg.matrix_norm(w.mH@w-eye).max().item()
                emit("gram",dict(trained_frobenius=gram(raw),stress_frobenius=gram(sample),groups=raw.shape[0]))
        if real:
            samples = [value for when, value in util.samples if start <= when <= finish]
            picture.update(workers=workers, prefetch_factor=int(os.environ.get("LOADER_DEPTH", "4")),
                           )
        picture.update(step_seconds=windows, smi=[(t-start,v) for t,v in util.samples if start<=t<=finish])
        emit(args.kind, picture)
        if profile_after:
            destination = ROOT / ("trace-" + os.environ["H200_ARM"] + "-imagenet.json")
            prof = profile_steps(one_step, PROFILE_STEPS, destination)
            emit("profile", dict(mode=mode, batch_size=batch_size, input="imagenet", workers=workers,
                                 trace_remote_path=str(destination), **prof))
    finally:
        if graph is not None:
            torch.cuda.synchronize()
            graph.graph.reset()
        if real:
            batches.close()


