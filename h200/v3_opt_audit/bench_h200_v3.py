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
SYNTHETIC_STEPS = 30
REAL_STEPS = 20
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

    loader, _ = data.loaders(
        DATASET, batch_size=batch_size, workers=workers, prefetch_factor=4,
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
    print(f"ImageNet workers={workers}, prefetch_factor=4, /dev/shm free={shm / GIB:.2f} GiB", flush=True)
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

    if real:
        from va_model_ema import ModelEMA

        ema = ModelEMA(model, 0.9998, warmup=False)
    else:
        ema = None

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
                if ema is not None:
                    ema.update()
            return loss.detach(), norm.detach()
        return step

    if mode == GRAPH:
        return Even42TrainingCudaGraph(
            model, optimizer, first_batch, make_step,
            mutable_state=tuple(ema.ema_params) if ema is not None else (),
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
    profile_after = real and mode == DEFAULT and workers == 16 and not profiling and os.getenv("H200_PROFILE_AFTER") == "1"
    model = build("cuda")
    optimizer, _ = optimizer_contract(model)
    counters.clear()
    torch.cuda.reset_peak_memory_stats()
    batches = real_batches(workers, batch_size) if real else repeat(synthetic_batch(batch_size))
    graph = None
    try:
        setup_start = time.perf_counter()
        first = next(batches)
        source = chain((first,), batches)
        step = training_step(model, optimizer, mode, first, real, profiling or profile_after)
        if mode == GRAPH:
            graph = step

        def one_step():
            with record_function("audit.data") if profiling or profile_after else nullcontext():
                batch = next(source)
            return step(batch)

        warm = []
        grad_hashes = []
        for i in range(WARMUP):
            warm.append(tuple(v.clone() for v in one_step()))
            if i == 0 and not profiling:
                probe = gradient_probe(model, mode, batch_size, args.scratch)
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
        with Utilization() if real else nullcontext() as util:
            torch.cuda.synchronize()
            start = time.perf_counter()
            timed = [one_step() for _ in range(steps)]
            torch.cuda.synchronize()
            finish = time.perf_counter()
        elapsed = finish - start
        peak_alloc = torch.cuda.max_memory_allocated() / GIB
        peak_reserved = torch.cuda.max_memory_reserved() / GIB
        # Reading scalar results after timing avoids one device synchronization per batch.
        metrics = torch.stack([torch.stack(o) for o in (*warm, *timed)]).cpu()
        images_per_s = batch_size * steps / elapsed
        picture = dict(status="ok", mode=mode, batch_size=batch_size, warmup_steps=WARMUP,
                       timed_steps=steps, ms_per_step=1000 * elapsed / steps,
                       images_per_s=images_per_s, elapsed_s=elapsed, peak_alloc_gib=peak_alloc,
                       peak_reserved_gib=peak_reserved, setup_peak_alloc_gib=setup_gib,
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
        if real:
            samples = [value for when, value in util.samples if start <= when <= finish]
            picture.update(workers=workers, prefetch_factor=4, gpu_util_samples_pct=samples,
                           gpu_util_pct=sum(samples) / len(samples) if samples else None)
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


def child(args):
    import torch

    def emit(event, data):
        with args.result.open("ab") as stream:
            stream.write(encode(dict(event=event, data=data)) + b"\n")

    torch.set_num_threads(1)
    if args.kind == "environment":
        from gpu_audit import hardware
        from model_contract import build, optimizer_contract
        environment = hardware()
        _, environment["model"] = optimizer_contract(build("cpu"))
        emit("environment", environment)
    elif args.kind == "static_build":
        from gpu_audit import static_check
        emit("static_build", static_check())
    else:
        measure(args, emit)


def kill_process_group(process):
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


class Supervisor:
    def __init__(self, telemetry, scratch):
        self.telemetry = telemetry
        self.scratch = scratch
        self.rows = {}
        self.errors = []
        self.synthetic = {}
        self.results = ROOT / "case-results.jsonl"

    def invoke(self, kind, mode="", batch=0, workers=0, timeout=120):
        self.telemetry.check_stop()
        key = f"{kind}/{batch}/{mode}/{workers}"
        self.telemetry.report("case_started", dict(case=key, timeout_s=timeout))
        self.results.unlink(missing_ok=True)
        args = [sys.executable, "-u", __file__, "--child", kind, "--mode", mode,
                "--batch-size", str(batch), "--workers", str(workers),
                "--result", str(self.results), "--scratch", str(self.scratch)]
        start = time.perf_counter()
        process = subprocess.Popen(args, start_new_session=True)
        try:
            while process.poll() is None and time.perf_counter() - start < timeout:
                time.sleep(0.25)
            code = process.poll()
            if code is None:
                raise TimeoutError(f"{timeout}s case budget exceeded")
            if code != 0:
                detail = self.results.read_text() if self.results.is_file() else ""
                raise RuntimeError(f"Child exit status {code}. {detail[-3000:]}")
            result = json.loads(self.results.read_text())
            data = result["data"]
            self.rows[key] = data
            if kind == "synthetic":
                self.synthetic[(batch, mode)] = data
            if kind in ("real", "worker_sweep"):
                matched = self.synthetic.get((batch, mode))
                peak = max((row["images_per_s"] for (size, _), row in self.synthetic.items()
                            if size == batch and eligible(row)), default=None)
                data["pct_of_same_mode_synthetic"] = 100 * data["images_per_s"] / matched["images_per_s"] if matched else None
                data["pct_of_peak_synthetic"] = 100 * data["images_per_s"] / peak if peak else None
            self.telemetry.report(result["event"], data)
            return data
        except (OSError, ValueError, RuntimeError) as error:
            data = dict(case=key, status="timeout" if isinstance(error, TimeoutError) else "error",
                        detail=redact(str(error)), elapsed_s=time.perf_counter() - start)
            self.errors.append(data)
            self.telemetry.report("case_failed", data)
            return None
        finally:
            kill_process_group(process)


def parity(supervisor):
    import numpy as np

    a = supervisor.synthetic.get((512, DEFAULT))
    b = supervisor.synthetic.get((512, GRAPH))
    if not a or not b:
        return dict(status="unavailable", reason="Both B512 compiled modes are required")
    baseline = np.load(supervisor.scratch / f"{DEFAULT}.npy", allow_pickle=False)
    candidate = np.load(supervisor.scratch / f"{GRAPH}.npy", allow_pickle=False)
    all_finite = bool(np.isfinite(baseline).all() and np.isfinite(candidate).all()) and a["all_finite"] and b["all_finite"]
    delta = baseline.astype(np.float64) - candidate
    loss_delta = abs(a["step0_loss"] - b["step0_loss"]) if all_finite else None
    grad_delta = finite_number(float(np.linalg.norm(delta) / max(np.linalg.norm(baseline.astype(np.float64)), 1e-30)))
    return dict(status="ok" if all_finite else "nonfinite", comparison="post-clip parameter gradients at step 0",
                loss_abs_diff=loss_delta,
                grad_norm_abs_diff=abs(a["step0_grad_norm"] - b["step0_grad_norm"]) if all_finite else None,
                grad_max_abs_diff=finite_number(float(np.max(np.abs(delta)))),
                grad_relative_l2=grad_delta, grad_exact_hash_equal=a["step0_grad_sha256"] == b["step0_grad_sha256"],
                all_finite=all_finite, within_tolerance=bool(all_finite and loss_delta <= 1e-3 and grad_delta <= 0.02))


def eligible(row):
    return row and row["all_finite"] and row["dynamo_graph_breaks"] == 0


def markdown(summary):
    print("\n# Whole H200 NVL V3 Super-Stack optimization audit")
    print(f"\nAudit state: {summary['status']} | sweep time: {summary['runtime_s']:.1f} seconds\n")
    print("| Phase / B / mode | ms/step | images/s | Peak alloc / reserved GiB | 300ep / 600ep hours |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for key, row in summary["cases"].items():
        if "images_per_s" not in row:
            continue
        hours = row["projected_hours"]
        print(f"| {key} | {row['ms_per_step']:.3f} | {row['images_per_s']:.1f} | "
              f"{row['peak_alloc_gib']:.2f} / {row['peak_reserved_gib']:.2f} | "
              f"{hours['300']:.2f} / {hours['600']:.2f} |")
    for key, row in summary["cases"].items():
        if not key.startswith("profile/"):
            continue
        print(f"\n## {row['mode']} CUDA timeline ({row['input']})\n")
        print("| Subsystem | ms/step | Percent |\n| --- | ---: | ---: |")
        for name, stats in row["subsystems"].items():
            pct = stats.get("pct_summed_gpu_activity", stats.get("pct_wall"))
            print(f"| {name} | {stats['ms_per_step']:.3f} | {pct:.1f} |")
        print("\n| CUDA kernel | Calls | ms/step | % summed GPU activity |\n| --- | ---: | ---: | ---: |")
        for stat in row["top_kernels"]:
            name = stat["name"].replace("|", r"\|")
            print(f"| `{name}` | {stat['calls']} | {stat['ms_per_step']:.3f} | {stat['pct_summed_gpu_activity']:.1f} |")
    for error in summary["errors"]:
        print(f"\n- {error['case']} ({error['status']}) {error['detail']}")
    print(flush=True)


def audit():
    ROOT.mkdir(parents=True, exist_ok=True)
    telemetry = Telemetry(ROOT / "audit.jsonl", os.getenv("H200_RUN_ID", RUN_ID))
    start = time.perf_counter()
    status = "complete"
    parity_result = None
    telemetry.report("started", dict(commit=os.getenv("H200_AUDIT_COMMIT"),
                                     image_size=224, images_per_epoch=DATASET_IMAGES))
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        run = Supervisor(telemetry, Path(folder))
        try:
            env = run.invoke("environment", timeout=35)
            if not env or not env["whole_h200"]:
                raise RuntimeError("Audit requires one visible whole H200 with capability 9.0")
            run.invoke("static_build", timeout=85)
            # Run the required core measurements first, then the guarded optional compiler variants.
            for batch, modes in SYNTHETIC_CASES.items():
                for mode in modes:
                    if mode not in (AUTOTUNE, REDUCE):
                        run.invoke("synthetic", mode, batch, timeout=150 if mode != "eager_bf16" else 65)
            parity_result = parity(run)
            telemetry.report("parity", parity_result)
            for batch, mode in ((1024, AUTOTUNE), (512, AUTOTUNE), (512, REDUCE)):
                run.invoke("synthetic", mode, batch, timeout=105 if mode == AUTOTUNE else 85)
            baseline_workers = min(16, max(4, (env["cpu_count"] or 1) // 2))
            default_real = run.invoke("real", DEFAULT, 1024, baseline_workers, timeout=150)
            candidate_modes = [
                mode for mode in (GRAPH, AUTOTUNE)
                if eligible(run.synthetic.get((1024, mode)))
                and (mode != GRAPH or parity_result.get("within_tolerance"))
            ]
            candidate_modes.sort(key=lambda mode: run.synthetic[(1024, mode)]["images_per_s"], reverse=True)
            winner_real = None
            for candidate in candidate_modes:
                winner_real = run.invoke("real", candidate, 1024, baseline_workers, timeout=150)
                if eligible(winner_real):
                    break
            comparable = [row for row in (default_real, winner_real)
                          if eligible(row) and row["pct_of_peak_synthetic"] is not None]
            if comparable:
                fastest = max(comparable, key=lambda row: row["images_per_s"])
                if fastest["pct_of_peak_synthetic"] < 92:
                    for workers in (8, 16):
                        run.invoke("worker_sweep", fastest["mode"], 1024, workers, timeout=90)
            for mode in (DEFAULT, GRAPH):
                if eligible(run.synthetic.get((1024, mode))):
                    if not run.invoke("profile", mode, 1024, baseline_workers, timeout=150):
                        run.invoke("profile", mode, 1024, timeout=105)
        except AuditStopped as error:
            status = "stopped"
            run.errors.append(dict(case="audit", status=status, detail=str(error)))
        except Exception:
            status = "failed"
            run.errors.append(dict(case="audit", status=status, detail=redact(traceback.format_exc())[-4000:]))
        expected = 10
        if status == "complete" and (
            run.errors or len(run.synthetic) != expected or not all(map(eligible, run.synthetic.values()))
            or run.rows.get("static_build/0//0", {}).get("status") != "ok"
            or not parity_result.get("within_tolerance")
            or len([key for key in run.rows if key.startswith("real/")]) != 2
            or len([key for key in run.rows if key.startswith("profile/")]) != 2
        ):
            status = "partial"
        summary = dict(status=status, runtime_s=time.perf_counter() - start,
                       commit=os.getenv("H200_AUDIT_COMMIT"), images_per_epoch=DATASET_IMAGES,
                       cases=run.rows, parity=parity_result, errors=run.errors,
                       projection_scope="Synthetic pure compute and real training wall clock for continuous epochs. "
                                        "Evaluation, checkpoints, startup and downtime are outside the projection.")
        raw_summary = encode(summary)
        (ROOT / "summary.json").write_bytes(raw_summary + b"\n")
        digest = hashlib.sha256(raw_summary).hexdigest()
        print(f"H200 audit summary sha256 {digest}", flush=True)
        markdown(summary)
        telemetry.report("summary", summary)
        telemetry.report("finished", dict(status=status, runtime_s=summary["runtime_s"], summary_sha256=digest))
    return int(status == "failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--child", dest="kind")
    parser.add_argument("--mode", default="")
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    if args.preflight:
        return preflight()
    if args.kind:
        try:
            child(args)
        except Exception:
            detail = redact(traceback.format_exc())
            args.result.write_text(detail)
            print(detail, file=sys.stderr, flush=True)
            return 1
        return 0
    return audit()


if __name__ == "__main__":
    sys.exit(main())
