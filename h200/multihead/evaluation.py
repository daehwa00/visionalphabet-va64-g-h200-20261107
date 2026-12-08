"""Deterministic clean input and validation passes with architecture audits."""
import time

import torch
from torch.utils.data import DataLoader
from torchvision.datasets.folder import pil_loader
from torchvision.transforms.functional import pil_to_tensor

from alphabet.image_layers import LivePolewiseComplexRMS
from imagenet100_fast_augment import collate_uint8
from imagenet_compact_manifest import CompactImageFolder
from pico_golden import raw_evaluation as golden
from imagenet100_data_runtime import (
    clean_worker_context, device_batches, init_loader_worker, transforms_for_imagenet100,
)
from architecture import coefficients, early_blocks, late_blocks
from recipe import TRAIN_IMAGES
from subset import check_manifest

collect_validation = golden.collect_validation
scores = golden.scores
CLEAN_WORKERS = 16


class CleanUint8:
    def __init__(self):
        self.resize, self.crop, *_ = transforms_for_imagenet100()[1].transforms

    def __call__(self, image):
        return pil_to_tensor(self.crop(self.resize(image))), False


def sequential_loader(root, split, *, workers, batch_size, persistent=False):
    dataset = CompactImageFolder(root / split, CleanUint8(), pil_loader, mapped=True)
    check_manifest(dataset, split)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, prefetch_factor=2, persistent_workers=persistent,
        multiprocessing_context=clean_worker_context(), worker_init_fn=init_loader_worker,
        generator=torch.Generator().manual_seed(508), collate_fn=collate_uint8,
    )
    loader.random_erasing_prob = 0.0
    return loader


@torch.inference_mode()
def freeze_full_dataset_rms(model, root, device, check_stop, batch_size):
    standardizer = model.classifier.affine.standardizer
    if not isinstance(standardizer, LivePolewiseComplexRMS):
        raise TypeError("Expected live complex RMS")
    loader = sequential_loader(root, "train", workers=CLEAN_WORKERS, batch_size=batch_size)
    model.eval()
    total = torch.zeros_like(standardizer.running_ms, dtype=torch.float64)
    samples = 0
    start = time.perf_counter()
    for index, (inputs, _) in enumerate(device_batches(loader, device, channels_last=True)):
        if index % 128 == 0:
            check_stop()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            descriptor = model(inputs)[-1]
        real, imag = descriptor.double().chunk(2, dim=-1)
        total.add_((real.square() + imag.square()).sum(0))
        samples += len(inputs)
    if samples != TRAIN_IMAGES:
        raise RuntimeError(f"Clean RMS processed {samples} images")
    moments = (total / samples).float()
    if not torch.isfinite(moments).all() or not (moments > 0).all():
        raise FloatingPointError("Invalid clean moments")
    # The inherited read-only debias scalar converts raw moments to storage units.
    standardizer.running_ms.copy_(moments * standardizer.ema_weight.clamp_min(1e-12))
    standardizer.running_mean.zero_()
    rms = (moments + standardizer.eps**2).sqrt()
    duration = time.perf_counter() - start
    return dict(samples=samples, poles=rms.numel(), minimum=float(rms.min()), median=float(rms.median()),
                maximum=float(rms.max()), fraction_below_epsilon=float((rms < standardizer.eps).float().mean()),
                workers=CLEAN_WORKERS, seconds=duration, throughput_img_s=samples / duration)


def spectral_audit(model, dataset_root, check_stop):
    totals, peaks, counts, hooks = {}, {}, {}, []

    def record(tag, name, values, reduction="mean"):
        values = values.double()
        key = tag, name
        if reduction == "max":
            peaks[key] = max(peaks.get(key, 0.0), values.max().item())
        else:
            totals[key] = totals.get(key, 0.0) + values.sum().item()
            counts[key] = counts.get(key, 0) + values.numel()

    def amplitude_audit(tag, amplitude):
        record(tag, "g_w_mean", amplitude)
        record(tag, "g_w_mean_square", amplitude.square())
        record(tag, "g_w_outside_open_interval", ((amplitude <= 0) | (amplitude >= 2)).sum())

    def writer_hook(tag, polar):
        def hook(_module, _inputs, logits):
            if not polar:
                amplitude_audit(tag, 2 * logits.sigmoid())
                return
            parameters = logits.unflatten(-1, (32, 5))
            amplitude_audit(tag, 2 * parameters[..., 0].sigmoid())
            angles = parameters[..., 1:]
            record(tag, "mean_sin2_theta", angles[..., 1].sin().square())
            entries = [torch.complex(re, im) for re, im in coefficients(angles)]
            unitary = torch.stack(entries, -1).unflatten(-1, (2, 2))
            eye = torch.eye(2, dtype=unitary.dtype)
            record(tag, "mean_rotation_delta_fro", torch.linalg.matrix_norm(unitary - eye))
            record(tag, "max_u2_gram_error", torch.linalg.matrix_norm(unitary.mH @ unitary - eye), "max")
        return hook

    def router_hook(tag):
        def hook(_module, _inputs, logits):
            probabilities = logits.reshape(-1, 4).softmax(-1)
            for i, alpha in enumerate(probabilities.unbind(-1)):
                record(tag, f"mco_alpha_{i}", alpha)
        return hook

    def gate_hook(tag):
        def hook(_module, _inputs, logits):
            gate = 2 * logits.sigmoid()
            record(tag, "g_chc_mean", gate)
            record(tag, "g_chc_mean_square", gate.square())
        return hook

    def residual_hook(tag):
        def hook(_module, inputs, output):
            record(tag, "chc_residual_mean_square", (output - inputs[2]).square())
        return hook

    for tag, block, _, _ in early_blocks(model):
        hooks.append(block.write_adapter.projection.register_forward_hook(writer_hook(tag, False)))
    for tag, block in late_blocks(model):
        hooks.append(block.polar_write.up.register_forward_hook(writer_hook(tag, True)))
        if block.mco_read is not None:
            hooks.append(block.mco_read.router.up.register_forward_hook(router_hook(tag)))
        if block.soft_chc is not None:
            hooks.append(block.soft_chc.gate.up.register_forward_hook(gate_hook(tag)))
            hooks.append(block.soft_chc.register_forward_hook(residual_hook(tag)))
    try:
        audit = golden.spectral_audit(model, dataset_root, check_stop)
    finally:
        for hook in hooks:
            hook.remove()

    rows = {}
    for (tag, name), total in totals.items():
        rows.setdefault(tag, {})[name] = total if name == "g_w_outside_open_interval" else total / counts[tag, name]
    for (tag, name), value in peaks.items():
        rows[tag][name] = value
    for row in rows.values():
        row["g_w_std"] = max(0, row.pop("g_w_mean_square") - row["g_w_mean"]**2)**0.5
        if "g_chc_mean" in row:
            row["g_chc_std"] = max(0, row.pop("g_chc_mean_square") - row["g_chc_mean"]**2)**0.5
            row["chc_residual_rms"] = row.pop("chc_residual_mean_square")**0.5
    audit["blocks"] = rows
    return audit


@torch.inference_mode()
def precise_validation(model, loader, device, check_stop):
    """Use the same BF16 descriptor with a double-accumulated RAW affine head."""
    model.eval()
    logits, labels, native_logits = [], [], []
    head = model.classifier.affine
    weight, bias = head.linear.weight.double(), head.linear.bias.double()
    fold_scale = head.standardizer.eval_full_scales().double() if not head.folded_standardizer else None
    for index, (inputs, targets) in enumerate(device_batches(loader, device, channels_last=True)):
        if index % 128 == 0:
            check_stop()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            native, *_, descriptor = model(inputs)
        descriptor = descriptor.double()
        if fold_scale is not None:
            descriptor = descriptor * fold_scale
        logits.append(torch.nn.functional.linear(descriptor, weight, bias))
        native_logits.append(native)
        labels.append(targets)
    logits, labels, native_logits = map(torch.cat, (logits, labels, native_logits))
    if labels.numel() != 5000 or not torch.isfinite(logits).all() or not torch.isfinite(native_logits).all():
        raise RuntimeError("Incomplete or nonfinite final validation")
    return logits, labels, native_logits
