"""Gate and run the three V8 RAW variants on a Whole H200 NVL."""
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from statistics import median
import time

import numpy as np
import torch
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config

from alphabet.image_layers import fold_terminal_rms_for_inference
from alphabet.training_compiler import Even42TrainingCudaGraph
import imagenet100_data_runtime as data
from pico_golden.train import RunTelemetry, atomic_save, make_step, update_lrs
from telemetry import AuditStopped, encode, redact

from architecture import SCALED, early_blocks
from v8_backbone import FAST56, PASS5, ZERO_PHASE
from pass5_gate import run_pass5_gate
from v8_deep_audit import audit
import evaluation
import recipe as r
from subset import prepare_subset
from train_data import safe_chunk, setup_loader

SCHEMA = "alphabet.v82.pass5.raw.v1"
GIB = 2**30
BENCH_BATCH = 2048
TELEMETRY_MAX_BODY = 32768
MIN_STAGE1_E1_THROUGHPUT = 1400
POD_TIMEOUT_SECONDS = 21600
MIN_NEXT_STAGE_SECONDS = 6900
TRAIN_ORDER = (FAST56, ZERO_PHASE)
BENCH_ORDER = (
    ("V3.2-Polar-Baseline", SCALED, False),
    ("V3.2-Polar-FP8", SCALED, True),
    (PASS5, PASS5, False),
    (PASS5 + "-FP8", PASS5, True),
    (FAST56, FAST56, False),
    (FAST56 + "-FP8", FAST56, True),
    (ZERO_PHASE, ZERO_PHASE, False),
)


class StageEvents:
    def __init__(self, observer, stage, variant):
        self.observer, self.stage, self.variant = observer, stage, variant

    def report(self, event, values):
        self.observer.report(event, dict(schema=SCHEMA, stage=self.stage, architecture=self.variant, **values))

    def check_stop(self):
        self.observer.check_stop()


def context(epoch, global_step):
    return dict(epoch=epoch, total_epochs=r.EPOCHS, global_step=global_step)


def resume(root, model, optimizer, commit):
    path = root / "latest.pt"
    if not path.exists():
        return 0
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    epoch = checkpoint["epoch"]
    if checkpoint["commit"] != commit or not 0 < epoch <= r.EPOCHS or checkpoint["global_step"] != epoch * r.STEPS:
        raise RuntimeError("Checkpoint commit or epoch contract mismatch")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = group["lr"].to(next(model.parameters()).device)
    return epoch


def save_boundary(root, model, optimizer, epoch, row, commit):
    payload = dict(**context(epoch, epoch * r.STEPS), commit=commit, model=model.state_dict(),
                   optimizer=optimizer.state_dict(), metrics=row)
    if r.milestone_at(epoch):
        atomic_save(payload, root / f"epoch-{epoch:03d}.pt")
    atomic_save(payload, root / "latest.pt")


def capture(model, optimizer, batch):
    params = tuple(model.parameters())
    start = time.perf_counter()
    graph = Even42TrainingCudaGraph(model, optimizer, batch, lambda runtime: make_step(optimizer, params, runtime))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    breaks = sum(counters["graph_break"].values())
    if breaks or graph.capture_count != 1:
        raise RuntimeError(f"Capture count={graph.capture_count}, graph breaks={breaks}")
    return graph, seconds


def train(model, optimizer, training, validation, start, device, events, root, commit):
    loader, crop_seed, augmented = training
    graph = batches = None
    total_step = start * r.STEPS
    weight, smoothing = r.graph_scalars(device)
    try:
        for epoch in range(start + 1, r.EPOCHS + 1):
            events.check_stop()
            model.train()
            ls, augment = r.phase(epoch)
            if epoch == r.COOLDOWN and graph is not None:
                graph.graph.reset()
                graph = None
                optimizer.zero_grad(set_to_none=True)
            loader.random_erasing_prob = 0.25 if augment else 0.0
            epoch_seed = r.SEED + epoch * 10_000
            crop_seed.value, augmented.value = epoch_seed, augment
            loader.sampler.generator.manual_seed(epoch_seed)
            torch.manual_seed(epoch_seed + 1)
            decisions = np.random.default_rng(epoch_seed + 2)
            permutation = torch.Generator(device=device).manual_seed(epoch_seed + 3)
            smoothing.fill_(ls)
            totals = torch.zeros(2, device=device)
            if epoch in (start + 1, r.COOLDOWN):
                events.report("phase", dict(**context(epoch, total_step), label_smoothing=ls,
                                            drop_path_rate=0.0,
                                            randaugment=augment, mixup=augment, cutmix=augment,
                                            random_erasing_prob=loader.random_erasing_prob))
            elapsed_overhead = 0.0
            epoch_begin = time.perf_counter()
            batches = data.device_batches(loader, device, channels_last=True)
            steps = 0
            for steps, (inputs, labels) in enumerate(batches, 1):
                update_lrs(optimizer, r.learning_rate(total_step))
                batch = r.graph_batch(inputs, labels, decisions, permutation, augment, weight, smoothing)
                if graph is None:
                    begin = time.perf_counter()
                    graph, seconds = capture(model, optimizer, batch)
                    events.report("compile_complete", dict(**context(epoch, total_step), seconds=seconds,
                                  graph_breaks=0, capture_count=1,
                                  peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB))
                    elapsed_overhead += time.perf_counter() - begin
                loss, norm = graph(batch)
                totals[0].add_(loss)
                totals[1].add_(norm)
                total_step += 1
                if events.stage == 1 and epoch == 2 and steps == 1:
                    begin = time.perf_counter()
                    events.report("epoch2_first_update", dict(**context(epoch, total_step),
                                  loss=float(loss), grad_norm=float(norm),
                                  graph_breaks=sum(counters["graph_break"].values())))
                    elapsed_overhead += time.perf_counter() - begin
                if steps == 1 or steps % 250 == 0 or steps == r.STEPS:
                    mean_loss, mean_norm = (totals / steps).tolist()
                    if not (math.isfinite(mean_loss) and math.isfinite(mean_norm)):
                        raise FloatingPointError(f"Nonfinite loss or grad norm at update {total_step}")
                    if epoch == 1 or steps % 250 == 0:
                        begin = time.perf_counter()
                        events.report("progress", dict(**context(epoch, total_step), step_in_epoch=steps,
                                      train_loss=mean_loss, grad_norm_mean=mean_norm, grad_finite=True))
                        elapsed_overhead += time.perf_counter() - begin
            batches = None
            if steps != r.STEPS:
                raise RuntimeError(f"Unexpected step count at epoch {epoch}: {steps}")
            torch.cuda.synchronize()
            seconds = time.perf_counter() - epoch_begin - elapsed_overhead
            row = dict(train_loss=mean_loss, grad_norm_mean=mean_norm, grad_finite=True, epoch_sec=seconds,
                       throughput_img_s=r.STEPS * r.BATCH / seconds,
                       lr=r.learning_rate(total_step - 1), graph_breaks=sum(counters["graph_break"].values()))
            if r.validate_at(epoch):
                logits, labels = evaluation.collect_validation(model, validation, device, events.check_stop)
                row["validation_raw"] = evaluation.scores(logits, labels)
            else:
                row["validation_raw"] = None
            events.report("epoch", dict(**context(epoch, total_step), **row))
            speed_failed = (
                events.stage == 1 and epoch == 1
                and row["throughput_img_s"] < MIN_STAGE1_E1_THROUGHPUT
            )
            if epoch % 5 == 0 or r.milestone_at(epoch) or events.observer.stop or speed_failed:
                save_boundary(root, model, optimizer, epoch, row, commit)
            if speed_failed:
                events.report("throughput_gate_failed", dict(
                    **context(epoch, total_step), throughput_img_s=row["throughput_img_s"],
                    min_throughput_img_s=MIN_STAGE1_E1_THROUGHPUT,
                ))
                raise AuditStopped("Stage 1 epoch 1 throughput below deployment threshold")
            if events.stage == 1 and epoch == 1:
                events.report("throughput_gate_passed", dict(
                    **context(epoch, total_step), throughput_img_s=row["throughput_img_s"],
                    min_throughput_img_s=MIN_STAGE1_E1_THROUGHPUT,
                ))
            events.check_stop()
    finally:
        if batches is not None:
            batches.close()
        data.close_persistent_loader(loader)
        if graph is not None:
            graph.graph.reset()
        optimizer.zero_grad(set_to_none=True)


def finalize(model, dataset_root, device, root, events, commit):
    milestone = context(r.EPOCHS, r.EPOCHS * r.STEPS)
    raw = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    model.cpu()
    clean_batch = safe_chunk(256, evaluation.CLEAN_WORKERS)
    validation = evaluation.sequential_loader(dataset_root, "val", workers=0, batch_size=256)
    evaluations = {}
    for precision in ("fp32", "bf16"):
        current = r.build(model.suite_variant, device)
        current.load_state_dict(raw, strict=True)
        events.report("clean_rms_start", dict(**milestone, descriptor_precision=precision,
                      workers=evaluation.CLEAN_WORKERS, batch_size=clean_batch))
        with evaluation.descriptor_precision(current, precision):
            rms = evaluation.freeze_full_dataset_rms(current, dataset_root, device, events.check_stop, clean_batch)
            events.report("clean_rms_complete", dict(**milestone, descriptor_precision=precision, **rms))
            descriptor, labels = evaluation.validation_descriptors(current, validation, device, events.check_stop, precision)
        metadata = dict(**milestone, commit=commit, clean_rms=rms, descriptor_precision=precision)
        atomic_save(dict(**metadata, folded=False, model=current.state_dict()), root / f"frozen-{precision}-raw.pt")
        precise_frozen, native_frozen = evaluation.score_affines(current, descriptor)
        fold_terminal_rms_for_inference(current)
        precise_folded, native_folded = evaluation.score_affines(current, descriptor)
        error = float((precise_frozen - precise_folded).abs().max())
        native_error = float((native_frozen - native_folded).abs().max())
        atomic_save(dict(**metadata, folded=True, max_fold_logit_error=error, model=current.state_dict()),
                    root / f"folded-{precision}-raw.pt")
        evaluations[precision] = dict(
            clean_rms=rms, max_fold_logit_error=error, max_fold_logit_error_native_fp32=native_error,
            frozen_raw=evaluation.scores(native_frozen, labels, calibration=True),
            folded_raw=evaluation.scores(native_folded, labels, calibration=True),
            frozen_fp64_affine=evaluation.scores(precise_frozen, labels, calibration=True),
            folded_fp64_affine=evaluation.scores(precise_folded, labels, calibration=True),
        )
        if precision == "fp32":
            audit_row = audit(current, dataset_root, events.check_stop)
        del current
    passed = all(max(row["max_fold_logit_error"], row["max_fold_logit_error_native_fp32"]) <= 1e-5
                 for row in evaluations.values())
    passed &= audit_row["samples"] == 128 and len(audit_row["blocks"]) == 14
    passed &= not any(audit_row[key] for key in ("nan", "inf", "dead_gates"))
    passed &= audit_row["terminal_g_kappa"] <= math.exp(3.0) + 1e-4
    passed &= audit_row["scaled_g_spectrum_error"] <= 1e-4
    blocks = audit_row.pop("blocks")
    (root / "deep-audit.json").write_bytes(encode(dict(**audit_row, blocks=blocks)) + b"\n")
    for tag, row in blocks.items():
        events.report("deep_audit_block", dict(**milestone, block=tag, **row))
    summary = dict(**milestone, commit=commit, spectral_audit=audit_row, fold_audit_passed=passed,
                   evaluations=evaluations, validation_affine_accumulation="float64", native_batch_size=256)
    if len(encode(summary)) + 512 > TELEMETRY_MAX_BODY:
        raise RuntimeError("Final summary exceeds the single-event telemetry limit")
    temporary = root / "final-summary.tmp"
    temporary.write_bytes(encode(summary) + b"\n")
    temporary.replace(root / "final-summary.json")
    events.report("final_summary", summary)
    return passed


def train_variant(variant, root, dataset_root, device, events, commit):
    root.mkdir(exist_ok=True)
    summary = root / "final-summary.json"
    if summary.exists():
        previous = json.loads(summary.read_text())
        if previous["commit"] != commit:
            raise RuntimeError("Existing summary has a different commit pin")
        events.report("final_summary", previous)
        return previous["fold_audit_passed"]
    model = r.build(variant, device)
    optimizer = r.build_optimizer(model)
    start = resume(root, model, optimizer, commit)
    training = setup_loader(dataset_root)
    val_batch = safe_chunk(128, 4)
    validation = evaluation.sequential_loader(dataset_root, "val", workers=4, batch_size=val_batch, persistent=True)
    try:
        controls = early_blocks(model)[1][1].v8_controls
        events.report("stage_started", dict(**context(start, start * r.STEPS), commit=commit, batch_size=r.BATCH,
                      steps_per_epoch=r.STEPS, train_workers=training[0].num_workers,
                      train_loader_chunk=training[0].batch_size, train_images=r.TRAIN_IMAGES, val_images=r.VAL_IMAGES,
                      b_max=controls.b_max, d_max=controls.d_max,
                      parameters=sum(p.numel() for p in model.parameters()), drop_path_rate=0.0))
        train(model, optimizer, training, validation, start, device, events, root, commit)
        del optimizer
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        data.close_persistent_loader(validation)
        return finalize(model, dataset_root, device, root, events, commit)
    finally:
        data.close_persistent_loader(validation)


def benchmark(variant, device, batch_size, fp8_linear=False):
    model = r.build(variant, device, classes=1000).train()
    fp8_modules = 0
    if fp8_linear:
        import fast_backbone
        fp8_modules = fast_backbone.enable_native_fp8(model, device)
    optimizer = r.build_optimizer(model)
    images = torch.randn(batch_size, 3, 224, 224, device=device).contiguous(memory_format=torch.channels_last)
    targets = torch.arange(batch_size, device=device) % 1000
    weight, smoothing = r.graph_scalars(device)
    weight.fill_(1)
    smoothing.fill_(0.05)
    batch = images, targets, targets, weight, smoothing
    graph, compile_sec = capture(model, optimizer, batch)
    try:
        for _ in range(5):
            graph(batch)
        clock = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(25)]
        for start, end in clock:
            start.record()
            loss, norm = graph(batch)
            end.record()
        torch.cuda.synchronize()
        if not (torch.isfinite(loss) & torch.isfinite(norm)).item():
            raise FloatingPointError("Nonfinite benchmark loss or grad norm")
        step_ms = median(start.elapsed_time(end) for start, end in clock)
        fp8_calls = fast_backbone.FP8_GEMM_CALLS if fp8_linear else 0
        if fp8_linear and fp8_calls == 0:
            raise RuntimeError("The captured FP8 row did not dispatch native FP8 GEMM")
        return dict(params_1k=sum(p.numel() for p in model.parameters()), batch_size=batch_size,
                    fp8_modules=fp8_modules, fp8_capture_calls=fp8_calls,
                    graph_breaks=0, cuda_graph_captured=True, compile_sec=compile_sec, median_ms=step_ms,
                    img_s=batch_size * 1000 / step_ms, peak_alloc_gib=torch.cuda.max_memory_allocated() / GIB,
                    peak_reserved_gib=torch.cuda.max_memory_reserved() / GIB)
    finally:
        graph.graph.reset()
        optimizer.zero_grad(set_to_none=True)


def reset_runtime():
    torch._dynamo.reset()
    counters.clear()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def configure_runtime():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    functorch_config.backward_pass_autocast = "off"
    return torch.device("cuda", torch.cuda.current_device())


def benchmark_child(variant, result_path, batch_size, fp8_linear=False):
    device = configure_runtime()
    torch.cuda.reset_peak_memory_stats()
    try:
        row = benchmark(variant, device, batch_size, fp8_linear)
    except Exception as error:
        cause = error
        while cause is not None:
            if isinstance(cause, torch.cuda.OutOfMemoryError):
                print("CUDA out of memory during graph benchmark", flush=True)
                raise SystemExit(42) from error
            cause = cause.__cause__ or cause.__context__
        raise
    Path(result_path).write_bytes(encode(row) + b"\n")


def isolated_benchmark(variant, root, fp8_linear, batch_size=BENCH_BATCH):
    result_path = root / "benchmark-active.json"
    result_path.unlink(missing_ok=True)
    # Keep each B=2048 graph pool inside one process, including failed captures.
    cmd = [sys.executable, "-u", __file__, "--benchmark", variant, str(result_path), str(batch_size)]
    if fp8_linear:
        cmd.append("--fp8-linear")
    run = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.stdout:
        print(run.stdout, end="", flush=True)
    if run.returncode:
        if run.returncode == 42:
            raise torch.cuda.OutOfMemoryError(run.stdout.splitlines()[-1])
        raise RuntimeError(f"Benchmark process exited {run.returncode}: {run.stdout[-1100:]}")
    row = json.loads(result_path.read_bytes())
    result_path.unlink()
    return row


def main():
    root = Path(os.environ["H200_AUDIT_ROOT"])
    commit = os.environ["H200_AUDIT_COMMIT"]
    if not os.getenv("H200_TELEMETRY_URL") or not os.getenv("H200_KILL_SWITCH_URL"):
        raise RuntimeError("Telemetry and remote stop endpoints are required")
    journal = root / "events.jsonl"
    observer = RunTelemetry(journal, run_id=r.RUN_ID)
    observer.max_body = TELEMETRY_MAX_BODY
    if journal.exists():
        with journal.open() as stream:
            observer.seq = max((json.loads(line)["sequence"] for line in stream), default=0)
    failures = []
    try:
        observer.check_stop()
        device = configure_runtime()
        hardware = torch.cuda.get_device_properties(device)
        observer.report("started", dict(schema=SCHEMA, commit=commit, torch_version=torch.__version__,
                        cuda_version=torch.version.cuda, device_memory_gib=hardware.total_memory / GIB,
                        device_name=hardware.name, compute_capability=[hardware.major, hardware.minor]))
        if ((hardware.major, hardware.minor) != (9, 0) or hardware.total_memory / GIB < 130
                or "H200 NVL" not in hardware.name):
            raise RuntimeError(f"Expected Whole H200 NVL, received {hardware.name}")
        dataset_root = prepare_subset(root)
        observer.report("dataset_verified", dict(schema=SCHEMA, train_images=r.TRAIN_IMAGES,
                                                  val_images=r.VAL_IMAGES, labels=100))
        run_pass5_gate(dataset_root, observer, SCHEMA)
        observer.report("gate1_complete", dict(schema=SCHEMA, passed=True))
        benchmarks = {}
        skipped_fp8 = []
        for label, variant, fp8_linear in BENCH_ORDER:
            observer.check_stop()
            events = StageEvents(observer, 0, label)
            precision = "FP8-Linear" if fp8_linear else "BF16"
            events.report("benchmark_started", dict(batch_size=BENCH_BATCH, classes=1000, precision=precision))
            try:
                row = isolated_benchmark(variant, root, fp8_linear)
            except (RuntimeError, torch.cuda.OutOfMemoryError) as error:
                if not fp8_linear:
                    raise
                events.report("benchmark_fp8_unavailable", dict(precision=precision, batch_size=BENCH_BATCH,
                              error_type=type(error).__name__, message=redact(str(error))[:1200]))
                skipped_fp8.append(label)
                continue
            row["precision"] = precision
            events.report("benchmark_complete", row)
            benchmarks[label] = row
        (root / "benchmarks.json").write_bytes(encode(benchmarks) + b"\n")
        observer.report("stage0_complete", dict(schema=SCHEMA, benchmarks_completed=len(benchmarks),
                        fp8_unavailable=skipped_fp8))
        warmup_start = time.monotonic()
        try:
            run = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("warm_cache.py")), str(dataset_root / "train")],
                capture_output=True, text=True, timeout=36, check=True,
            )
            warmed = json.loads(run.stdout)
        except (subprocess.SubprocessError, ValueError):
            warmed = dict(files=None, status="incomplete")
        observer.report("dataset_cache_warmup", dict(seconds=time.monotonic() - warmup_start, **warmed))
        completed = 0
        deadline = float(os.environ["H200_SUITE_STARTED"]) + POD_TIMEOUT_SECONDS
        for stage, variant in enumerate(TRAIN_ORDER, 1):
            observer.check_stop()
            remaining = deadline - time.time()
            if stage > 1 and remaining < MIN_NEXT_STAGE_SECONDS:
                observer.report("time_budget_guard", dict(schema=SCHEMA, next_stage=stage,
                                remaining_seconds=remaining, minimum_seconds=MIN_NEXT_STAGE_SECONDS))
                break
            reset_runtime()
            events = StageEvents(observer, stage, variant)
            if not train_variant(variant, root / variant, dataset_root, device, events, commit):
                failures.append(variant)
                break
            completed += 1
        observer.report("suite_complete", dict(schema=SCHEMA, commit=commit, failures=failures,
                        training_stages=completed, benchmarks_completed=len(benchmarks)))
        if failures:
            raise RuntimeError(f"One or more stages did not pass: {', '.join(failures)}")
    except AuditStopped:
        observer.report("stopped", dict(schema=SCHEMA))
    except Exception as error:
        observer.report("error", dict(schema=SCHEMA, error_type=type(error).__name__, message=redact(str(error))[:1400]))
        raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["--benchmark"]:
        options = sys.argv[5:]
        if options not in ([], ["--fp8-linear"]):
            raise ValueError(f"Unknown benchmark options: {options}")
        benchmark_child(sys.argv[2], sys.argv[3], int(sys.argv[4]), fp8_linear=bool(options))
    else:
        main()
