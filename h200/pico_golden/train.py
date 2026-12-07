"""Train the locked seed-501 UnitaryWch Pico on one CUDA device."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import torch
from torch._dynamo.utils import counters
from torch._functorch import config as functorch_config
from torch.utils.data import DataLoader

import imagenet100_data_runtime as data
from alphabet.image_layers import fold_terminal_rms_for_inference
from alphabet.training_compiler import Even42TrainingCudaGraph, backward_training_loss
import raw_evaluation as evaluation
import recipe as r
from telemetry import AuditStopped, Telemetry, encode

ROOT = Path("/app/output/in1k-" + r.RUN_ID)
DATA = Path("/app/data/ImageNet-2012")
SCHEMA = "alphabet.v3-unitary-wch-pico.golden-raw.v1"
GIB = 2**30


class RunTelemetry(Telemetry):
    def post(self, raw):
        self.delivered = False
        self.last_http_status = None
        request = Request(
            self.url, data=raw, method="POST",
            headers={"Content-Type": "application/json", "User-Agent": "VisionAlphabet-Telemetry/1.0"},
        )
        for attempt in range(3):
            try:
                with urlopen(request, timeout=5) as response:
                    self.last_http_status = response.status
                    reply = json.loads(response.read(8193))
                if reply.get("ok") is not True:
                    raise ValueError("Missing receiver acknowledgement")
                self.stop |= reply.get("stop") is True
                self.delivered = True
                return
            except HTTPError as error:
                self.last_http_status = error.code
                print(f"Telemetry POST attempt {attempt + 1} failed (HTTP {error.code})", flush=True)
                error.close()
            except (OSError, ValueError) as error:
                if attempt == 2:
                    status = f", HTTP {self.last_http_status}" if self.last_http_status else ""
                    print(f"Telemetry delivery failed ({type(error).__name__}{status})", flush=True)


def event_context(epoch, global_step):
    return dict(schema=SCHEMA, epoch=epoch, total_epochs=r.EPOCHS, global_step=global_step)


def atomic_save(payload, path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def update_lrs(optimizer, base_rate):
    for group in optimizer.param_groups:
        group["lr"].fill_(base_rate * r.lr_multiplier(group["name"]))


def make_step(optimizer, params, runtime):
    def step(batch):
        optimizer.zero_grad(set_to_none=True)
        inputs, target, partner, weight, smoothing = batch
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = runtime(inputs)[0]
            loss = r.objective(logits, target, partner, weight, smoothing)
        backward_training_loss(loss)
        norm = torch.nn.utils.clip_grad_norm_(params, r.GRAD_CLIP, foreach=True)
        optimizer.step()
        return loss.detach(), norm.detach()
    return step


class EpochCrop:
    """Reestablish each persistent worker's crop RNG at the epoch boundary."""

    def __init__(self, transform, epoch_seed):
        self.transform = transform
        self.epoch_seed = epoch_seed
        self.last_seed = None

    def __call__(self, image):
        seed = self.epoch_seed.value
        if seed != self.last_seed:
            torch.manual_seed(seed + 100 + torch.utils.data.get_worker_info().id)
            self.last_seed = seed
        return self.transform(image)


def setup_loaders(training_generator):
    train, validation_source = data.loaders(
        DATA, batch_size=r.BATCH, workers=32, prefetch_factor=4,
        training_generator=training_generator, clean_loader_workers=True,
        fast_gpu_augment=True, compact_manifest=True, tensor_crop=True, gpu_randaugment=True,
        rrc_scale_min=0.20, randaugment_num_ops=2, randaugment_magnitude=5,
        random_erasing_prob=0.0, chunk_training_batches=True, isolated_validation=True,
    )
    if (len(train.dataset), len(validation_source.dataset), len(train.dataset.classes)) != (
        r.TRAIN_IMAGES, r.VAL_IMAGES, 1000,
    ):
        raise RuntimeError("ImageNet manifests do not match the locked population")
    if train.num_workers != 32 or not train.pin_memory or not train.persistent_workers:
        raise RuntimeError("Certified training loader settings were overridden")
    if shutil.disk_usage("/dev/shm").free < 2 * r.BATCH * 3 * 224 * 224:
        raise RuntimeError("Insufficient shared memory for the certified training loader")
    epoch_seed = data.clean_worker_context().RawValue("q", 0)
    train.dataset.transform = EpochCrop(train.dataset.transform, epoch_seed)
    # Worker base-seed draws must not change sampling order on resume.
    train.sampler.generator = torch.Generator()
    validation = DataLoader(
        validation_source.dataset, batch_size=64, shuffle=False, num_workers=4,
        multiprocessing_context=data.clean_worker_context(), worker_init_fn=data.init_loader_worker,
        generator=torch.Generator().manual_seed(r.SEED + 7),
        persistent_workers=True, prefetch_factor=2, pin_memory=True,
    )
    return train, validation, epoch_seed


def load_resume(root, model, optimizer, enabled):
    path = root / "latest.pt"
    if not path.exists():
        return 0
    if not enabled:
        raise FileExistsError("Pass --resume to continue the existing run")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["schema"] != SCHEMA or checkpoint["commit"] != os.environ["H200_AUDIT_COMMIT"]:
        raise ValueError("Checkpoint recipe or pinned commit mismatch")
    epoch = checkpoint["epoch"]
    if not 0 < epoch <= r.EPOCHS or checkpoint["global_step"] != epoch * r.STEPS:
        raise ValueError("Invalid checkpoint epoch boundary")
    model.load_state_dict(checkpoint["model"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    for group in optimizer.param_groups:
        group["lr"] = group["lr"].to(device=next(model.parameters()).device)
    return epoch


def save_boundary(root, model, optimizer, epoch, step, metrics):
    checkpoint = dict(**event_context(epoch, step), commit=os.environ["H200_AUDIT_COMMIT"],
                      model=model.state_dict(), optimizer=optimizer.state_dict(), metrics=metrics)
    if r.milestone_at(epoch):
        atomic_save(checkpoint, root / f"epoch-{epoch:03d}.pt")
    atomic_save(checkpoint, root / "latest.pt")


def stop_at_boundary(observer):
    try:
        observer.check_stop()
    except AuditStopped:
        return True
    return False


def train(model, optimizer, train_loader, validation, crop_seed, start, device, root, observer):
    graph = None
    params = tuple(model.parameters())
    batches = None
    total_step = start * r.STEPS
    weight_slot, smoothing_slot = r.graph_scalars(device)
    try:
        for epoch in range(start + 1, r.EPOCHS + 1):
            observer.check_stop()
            model.train()
            smoothing, aug = r.phase(epoch)
            train_loader.gpu_randaugment = aug
            epoch_seed = r.SEED + epoch * 10_000
            crop_seed.value = epoch_seed
            train_loader.sampler.generator.manual_seed(epoch_seed)
            torch.manual_seed(epoch_seed + 1)
            decisions = np.random.default_rng(epoch_seed + 2)
            permutation = torch.Generator(device=device).manual_seed(epoch_seed + 3)
            smoothing_slot.fill_(smoothing)
            loss_sum = torch.zeros((), device=device)
            norm_sum = torch.zeros_like(loss_sum)
            capture_seconds = 0.0
            observer_seconds = 0.0
            if epoch in (start + 1, r.COOLDOWN):
                observer.report("phase", dict(**event_context(epoch, total_step), smoothing=smoothing,
                                              randaugment=aug, mixup=aug, cutmix=aug))
            window_start = epoch_start = time.perf_counter()
            window_step = 0
            batches = data.device_batches(train_loader, device, channels_last=True)
            for step, (inputs, target) in enumerate(batches, start=1):
                update_lrs(optimizer, r.learning_rate(total_step))
                batch = r.graph_batch(inputs, target, decisions, permutation, aug, weight_slot, smoothing_slot)
                if graph is None:
                    capture_start = time.perf_counter()
                    graph = Even42TrainingCudaGraph(
                        model, optimizer, batch, lambda engine: make_step(optimizer, params, engine),
                    )
                    torch.cuda.synchronize()
                    capture_seconds = time.perf_counter() - capture_start
                    graph_breaks = sum(counters["graph_break"].values())
                    if graph_breaks or graph.capture_count != 1:
                        raise RuntimeError(f"Capture count={graph.capture_count}, graph breaks={graph_breaks}")
                    observer.report("compile_complete", dict(
                        **event_context(epoch, total_step), seconds=capture_seconds,
                        dynamo_graph_breaks=graph_breaks, capture_count=graph.capture_count,
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
                    ))
                    compile_report_seconds = time.perf_counter() - capture_start - capture_seconds
                    observer_seconds += compile_report_seconds
                    window_start += capture_seconds + compile_report_seconds
                loss, norm = graph(batch)
                loss_sum.add_(loss)
                norm_sum.add_(norm)
                total_step += 1
                if step == 1 or step % 125 == 0:
                    mean_loss, mean_norm = (torch.stack((loss_sum, norm_sum)) / step).tolist()
                    if not all(math.isfinite(value) for value in (mean_loss, mean_norm)):
                        raise FloatingPointError(f"Nonfinite training loss or grad norm at update {total_step}")
                    now = time.perf_counter()
                    observer.report("progress", dict(
                        **event_context(epoch, total_step), step_in_epoch=step, train_loss=mean_loss,
                        grad_norm_mean=mean_norm, grad_finite=True, lr=r.learning_rate(total_step - 1),
                        throughput_img_s=(step - window_step) * r.BATCH / (now - window_start),
                    ))
                    window_step, window_start = step, time.perf_counter()
                    observer_seconds += window_start - now
            batches = None
            if total_step != epoch * r.STEPS:
                raise RuntimeError(f"Unexpected update count at epoch {epoch}: {total_step}")
            torch.cuda.synchronize()
            seconds = time.perf_counter() - epoch_start - capture_seconds - observer_seconds
            row = dict(
                train_loss=mean_loss, grad_norm_mean=mean_norm, grad_finite=True,
                epoch_sec=seconds, throughput_img_s=r.STEPS * r.BATCH / seconds,
                lr=r.learning_rate(total_step - 1), smoothing=smoothing,
                dynamo_graph_breaks=sum(counters["graph_break"].values()),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / GIB,
            )
            should_stop = stop_at_boundary(observer)
            if r.validate_at(epoch) and not should_stop:
                # Validation only changes module mode temporarily. The training storage is unchanged.
                logits, labels = evaluation.collect_validation(model, validation, device, lambda: None)
                row["validation_raw"] = evaluation.scores(logits, labels)
                del logits, labels
            observer.report("epoch", dict(**event_context(epoch, total_step), **row))
            if epoch % 5 == 0 or r.milestone_at(epoch) or should_stop or observer.stop:
                save_boundary(root, model, optimizer, epoch, total_step, row)
            if should_stop or observer.stop:
                raise AuditStopped("Stopped at a saved epoch boundary")
    finally:
        if batches is not None:
            batches.close()
        data.close_persistent_loader(train_loader)
        if graph is not None:
            graph.graph.reset()
        optimizer.zero_grad(set_to_none=True)


def finalize(model, validation, device, root, observer):
    context = event_context(r.EPOCHS, r.EPOCHS * r.STEPS)
    summary_path = root / "final-summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
    else:
        observer.check_stop()
        observer.report("clean_rms_start", context)
        rms = evaluation.freeze_full_dataset_rms(model, DATA, device, observer.check_stop)
        metadata = dict(**context, commit=os.environ["H200_AUDIT_COMMIT"], clean_rms=rms)
        atomic_save(dict(**metadata, folded=False, model=model.state_dict()), root / "frozen-raw.pt")
        frozen_logits, frozen_labels = evaluation.collect_validation(model, validation, device, observer.check_stop)
        frozen_metrics = evaluation.scores(frozen_logits, frozen_labels, calibration=True)
        fold_terminal_rms_for_inference(model)
        folded_logits, folded_labels = evaluation.collect_validation(model, validation, device, observer.check_stop)
        if not torch.equal(frozen_labels, folded_labels):
            raise RuntimeError("Frozen and folded validation labels differ")
        fold_error = float((folded_logits - frozen_logits).abs().max())
        if not fold_error < 1e-3:
            raise RuntimeError(f"Frozen vs folded max logit error {fold_error}")
        folded_metrics = evaluation.scores(folded_logits, folded_labels, calibration=True)
        atomic_save(dict(**metadata, folded=True, max_fold_logit_error=fold_error, model=model.state_dict()),
                    root / "folded-raw.pt")
        del frozen_logits, frozen_labels, folded_logits, folded_labels
        data.close_persistent_loader(validation)
        audit = evaluation.spectral_audit(model, DATA, observer.check_stop)
        if any(audit[key] for key in ("nan", "inf", "dead_gates")):
            raise RuntimeError(f"CPU spectral audit failed: {audit}")
        summary = dict(**metadata, frozen_raw=frozen_metrics, folded_raw=folded_metrics,
                       max_fold_logit_error=fold_error, spectral_audit=audit)
        temporary = summary_path.with_suffix(".json.tmp")
        temporary.write_bytes(encode(summary) + b"\n")
        temporary.replace(summary_path)
    observer.report("final_summary", summary)
    if not getattr(observer, "delivered", False):
        raise RuntimeError("Final summary saved on volume, but receiver did not acknowledge it")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not os.getenv("H200_TELEMETRY_URL") or not os.getenv("H200_KILL_SWITCH_URL"):
        raise RuntimeError("Telemetry and remote stop endpoints are required")
    observer = RunTelemetry(ROOT / "events.jsonl", run_id=r.RUN_ID)
    validation = None
    try:
        observer.check_stop()
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        functorch_config.backward_pass_autocast = "off"
        device = torch.device("cuda", torch.cuda.current_device())
        hardware = torch.cuda.get_device_properties(device)
        model = r.build(device)
        optimizer = r.build_optimizer(model)
        start = load_resume(ROOT, model, optimizer, args.resume)
        counters.clear()
        training, validation, crop_seed = setup_loaders(torch.Generator())
        observer.report("started", dict(
            **event_context(start, start * r.STEPS), commit=os.environ["H200_AUDIT_COMMIT"],
            batch_size=r.BATCH, steps_per_epoch=r.STEPS, workers=training.num_workers,
            prefetch_factor=training.prefetch_factor, chunk_images=training.batch_size,
            torch_version=torch.__version__, cuda_version=torch.version.cuda,
            compute_capability=[hardware.major, hardware.minor], device_memory_gib=hardware.total_memory / GIB,
        ))
        train(model, optimizer, training, validation, crop_seed, start, device, ROOT, observer)
        del optimizer
        torch.cuda.empty_cache()
        finalize(model, validation, device, ROOT, observer)
    except AuditStopped:
        observer.report("stopped", dict(schema=SCHEMA))
    except Exception as error:
        observer.report("error", dict(schema=SCHEMA, error_type=type(error).__name__,
                                      message=str(error)[:1000]))
        raise
    finally:
        if validation is not None:
            data.close_persistent_loader(validation)


if __name__ == "__main__":
    main()
