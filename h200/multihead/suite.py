"""Run three independent RAW trainings and the B2048 CUDA Graph comparison."""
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

from architecture import BENCH_VARIANTS, SCALED, TRAIN_VARIANTS
from fused_scan_preflight import run as verify_fused_scans
from native_adjoint_preflight import run as verify_native_adjoint
import evaluation
import recipe as r
from subset import prepare_subset
from train_data import safe_chunk, setup_loader

SCHEMA = "alphabet.v60.allstage-memoryaware.raw.v1"
GIB = 2**30
BENCH_BATCH = 2048
TELEMETRY_MAX_BODY = 32768
MIN_STAGE1_E1_THROUGHPUT = 1100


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
            events.check_stop()
    finally:
        if batches is not None:
            batches.close()
        data.close_persistent_loader(loader)
        if graph is not None:
            graph.graph.reset()
        optimizer.zero_grad(set_to_none=True)


def finalize(model, validation, dataset_root, device, root, events, commit):
    milestone = context(r.EPOCHS, r.EPOCHS * r.STEPS)
    clean_batch = safe_chunk(256, evaluation.CLEAN_WORKERS)
    events.report("clean_rms_start", dict(**milestone, workers=evaluation.CLEAN_WORKERS, batch_size=clean_batch))
    rms = evaluation.freeze_full_dataset_rms(model, dataset_root, device, events.check_stop, clean_batch)
    events.report("clean_rms_complete", dict(**milestone, **rms))
    metadata = dict(**milestone, commit=commit, clean_rms=rms)
    atomic_save(dict(**metadata, folded=False, model=model.state_dict()), root / "frozen-raw.pt")
    frozen_logits, frozen_labels, native_frozen = evaluation.precise_validation(model, validation, device, events.check_stop)
    frozen = evaluation.scores(frozen_logits, frozen_labels, calibration=True)
    fold_terminal_rms_for_inference(model)
    folded_logits, folded_labels, native_folded = evaluation.precise_validation(model, validation, device, events.check_stop)
    if not torch.equal(frozen_labels, folded_labels):
        raise RuntimeError("Frozen and folded validation labels differ")
    error = (frozen_logits - folded_logits).abs().max().item()
    folded = evaluation.scores(folded_logits, folded_labels, calibration=True)
    atomic_save(dict(**metadata, folded=True, max_fold_logit_error=error, model=model.state_dict()),
                root / "folded-raw.pt")
    data.close_persistent_loader(validation)
    audit = evaluation.spectral_audit(model, dataset_root, events.check_stop)
    native_error = (native_frozen - native_folded).abs().max().item()
    passed = error < 2e-6 and not any(audit[key] for key in ("nan", "inf", "dead_gates"))
    passed &= audit["adapter_nonfinite"] == 0 and audit["w_ch_mixers"] == 288
    passed &= audit.get("scaled_g_spectrum_error", 0) < 1e-4
    if "scaled_g_spectrum_error" in audit:
        passed &= audit["terminal_g_kappa"] <= math.exp(3.0) + 1e-4
    passed &= all(row["physical_hermiticity_max"] < 1e-6 and row["physical_eigenvalue_min"] >= -1e-6
                  for row in audit["blocks"].values() if "physical_hermiticity_max" in row)
    transports = [row for row in audit["blocks"].values() if "lyapunov_growth_rate_max" in row]
    passed &= len(transports) == (2 if model.suite_variant == TRAIN_VARIANTS[-1] else 13)
    passed &= all(row["lyapunov_growth_rate_max"] < 0 and row["contraction_max"] <= .995
                  and row["transport_group_error"] < 1e-6 and row["wilson_curvature_rms"] > 0
                  for row in transports)
    summary = dict(**metadata, max_fold_logit_error=error, spectral_audit=audit, fold_audit_passed=passed,
                   frozen_raw=frozen, folded_raw=folded, validation_affine_accumulation="float64",
                   max_fold_logit_error_native_fp32=native_error)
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
        events.report("stage_started", dict(**context(start, start * r.STEPS), commit=commit, batch_size=r.BATCH,
                      steps_per_epoch=r.STEPS, train_workers=training[0].num_workers,
                      train_loader_chunk=training[0].batch_size, train_images=r.TRAIN_IMAGES, val_images=r.VAL_IMAGES,
                      parameters=sum(p.numel() for p in model.parameters()), drop_path_rate=0.0))
        train(model, optimizer, training, validation, start, device, events, root, commit)
        del optimizer
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()
        return finalize(model, validation, dataset_root, device, root, events, commit)
    finally:
        data.close_persistent_loader(validation)


def benchmark(variant, device, batch_size):
    model = r.build(variant, device, classes=1000).train()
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
        return dict(params_1k=sum(p.numel() for p in model.parameters()), batch_size=batch_size,
                    graph_breaks=0, cuda_graph_captured=True, compile_sec=compile_sec, median_ms_per_step=step_ms,
                    img_per_sec=batch_size * 1000 / step_ms, peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB)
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


def benchmark_child(variant, result_path, batch_size):
    device = configure_runtime()
    torch.cuda.reset_peak_memory_stats()
    row = benchmark(variant, device, batch_size)
    Path(result_path).write_bytes(encode(row) + b"\n")


def isolated_benchmark(variant, root, batch_size=BENCH_BATCH):
    result_path = root / "benchmark-active.json"
    result_path.unlink(missing_ok=True)
    # Keep each B=2048 graph pool inside one process, including failed captures.
    run = subprocess.run([sys.executable, "-u", __file__, "--benchmark", variant, str(result_path), str(batch_size)],
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if run.stdout:
        print(run.stdout, end="", flush=True)
    if run.returncode:
        if "OutOfMemoryError" in run.stdout:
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
                        compute_capability=[hardware.major, hardware.minor]))
        parity = verify_fused_scans(device)
        observer.report("fused_scan_parity", dict(schema=SCHEMA, **parity))
        native_parity = verify_native_adjoint(
            device, report=lambda case: observer.report("native_adjoint_case", dict(schema=SCHEMA, **case)),
        )
        observer.report("native_adjoint_parity", dict(schema=SCHEMA, **native_parity))
        dataset_root = prepare_subset(root)
        observer.report("dataset_verified", dict(schema=SCHEMA, root=str(dataset_root), train_images=r.TRAIN_IMAGES,
                                                 val_images=r.VAL_IMAGES, labels=100))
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
        for stage, variant in enumerate(TRAIN_VARIANTS, 1):
            reset_runtime()
            events = StageEvents(observer, stage, variant)
            try:
                if not train_variant(variant, root / variant, dataset_root, device, events, commit):
                    failures.append(variant)
            except AuditStopped:
                raise
            except Exception as error:
                failures.append(variant)
                events.report("stage_error", dict(error_type=type(error).__name__, message=redact(str(error))[:1400]))
        reference = None
        rows = {}
        reset_runtime()
        for variant in BENCH_VARIANTS:
            observer.check_stop()
            events = StageEvents(observer, 4, variant)
            events.report("benchmark_started", dict(batch_size=BENCH_BATCH, classes=1000, drop_path_rate=0.0))
            try:
                try:
                    row = isolated_benchmark(variant, root)
                except torch.cuda.OutOfMemoryError:
                    events.report("benchmark_oom_fallback", dict(batch_size=BENCH_BATCH, fallback_batch_size=1024))
                    row = isolated_benchmark(variant, root, 1024)
            except Exception as error:
                failures.append(f"benchmark/{variant}")
                events.report("stage_error", dict(error_type=type(error).__name__, message=redact(str(error))[:1400]))
                continue
            if variant == SCALED:
                reference = row["img_per_sec"]
            row["delta_img_s_pct_vs_base"] = None if reference is None else 100 * (row["img_per_sec"] / reference - 1)
            events.report("benchmark_complete", row)
            rows[variant] = row
        (root / "benchmarks.json").write_bytes(encode(rows) + b"\n")
        observer.report("suite_complete", dict(schema=SCHEMA, commit=commit, failures=failures,
                        training_stages=len(TRAIN_VARIANTS), benchmarks_completed=len(rows)))
        if failures:
            raise RuntimeError(f"One or more stages did not pass: {', '.join(failures)}")
    except AuditStopped:
        observer.report("stopped", dict(schema=SCHEMA))
    except Exception as error:
        observer.report("error", dict(schema=SCHEMA, error_type=type(error).__name__, message=redact(str(error))[:1400]))
        raise


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--benchmark":
        benchmark_child(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()
