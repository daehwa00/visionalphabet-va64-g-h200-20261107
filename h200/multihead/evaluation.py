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
from architecture import cayley_mixing, coefficients, early_blocks, late_blocks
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


def spectral_matrices(model):
    mixing = cayley_mixing(model.terminal_cayley_raw)
    terminal = torch.complex(*mixing) + torch.eye(64)
    stats = golden.spectral_matrices(model, terminal_mixing=mixing)
    stats["terminal_g_gram_error"] = float((terminal.mH @ terminal - torch.eye(64)).abs().max())
    return stats


def spectral_audit(model, dataset_root, check_stop):
    totals, peaks, counts, hooks = {}, {}, {}, []
    nonfinite = 0

    def record(tag, name, values, *, peak=False):
        nonlocal nonfinite
        values = values.double()
        nonfinite += int((~values.isfinite()).sum())
        key = tag, name
        if peak:
            peaks[key] = max(peaks.get(key, 0.0), values.max().item())
        else:
            totals[key] = totals.get(key, 0.0) + values.sum().item()
            counts[key] = counts.get(key, 0) + values.numel()

    def gate(tag, path, gain):
        record(tag, f"{path}_mean", gain)
        record(tag, f"{path}_ms", gain.square())
        record(tag, f"{path}_out", ((gain <= 0) | (gain >= 2)).sum())

    def adapter_hook(tag, path, polar):
        def hook(_module, _inputs, logits):
            gain, *angles = logits.float().unflatten(-1, (-1, 5 if polar else 2)).unbind(-1)
            gate(tag, path, 2 * gain.sigmoid())
            if not polar:
                phase, = angles
                record(tag, f"{path}_phase_ms", phase.square())
                record(tag, f"{path}_gram", (phase.cos().square() + phase.sin().square() - 1).abs(), peak=True)
                return
            record(tag, f"{path}_sin2_theta", angles[1].sin().square())
            entries = [torch.complex(re, im) for re, im in coefficients(torch.stack(angles, -1))]
            unitary = torch.stack(entries, -1).unflatten(-1, (2, 2))
            eye = torch.eye(2, dtype=unitary.dtype)
            record(tag, f"{path}_delta", torch.linalg.matrix_norm(unitary - eye))
            record(tag, f"{path}_gram", torch.linalg.matrix_norm(unitary.mH @ unitary - eye), peak=True)
        return hook

    def direction_hook(tag):
        def hook(_module, _inputs, logits):
            for index, values in enumerate(logits.reshape(-1, 4, 32).unbind(1)):
                gate(tag, f"dir{index}", 2 * values.sigmoid())
        return hook

    def chc_gate_hook(tag):
        def hook(_module, _inputs, logits):
            gate(tag, "chc", 2 * logits.sigmoid())
        return hook

    def residual_hook(tag):
        def hook(_module, inputs, output):
            record(tag, "chc_residual_ms", (output - inputs[2]).square())
        return hook

    def fusion_hook(tag):
        def hook(_module, inputs, _output):
            first, second = (value.double().flatten(1) for value in inputs)
            record(tag, "bank_a_ms", first.square())
            record(tag, "bank_b_ms", second.square())
            record(tag, "bank_cos", torch.nn.functional.cosine_similarity(first, second, dim=1))
        return hook

    for tag, block, transition, _ in early_blocks(model):
        hooks.append(block.write_adapter.up.register_forward_hook(adapter_hook(tag, "write", False)))
        if not transition:
            hooks.append(block.read_adapter.up.register_forward_hook(adapter_hook(tag, "read", False)))
    for tag, block in late_blocks(model):
        hooks.append(block.polar_write.up.register_forward_hook(adapter_hook(tag, "write", True)))
        hooks.append(block.polar_read.up.register_forward_hook(adapter_hook(tag, "read", True)))
        if block.second_bank is not None:
            bank = block.second_bank
            hooks.append(bank.polar_write.up.register_forward_hook(adapter_hook(tag, "bank_b_write", True)))
            hooks.append(bank.polar_read.up.register_forward_hook(adapter_hook(tag, "bank_b_read", True)))
            hooks.append(block.bank_fusion.register_forward_hook(fusion_hook(tag)))
        if block.dir_gate is not None:
            hooks.append(block.dir_gate.up.register_forward_hook(direction_hook(tag)))
        if block.soft_chc is not None:
            hooks.append(block.soft_chc.gate.up.register_forward_hook(chc_gate_hook(tag)))
            hooks.append(block.soft_chc.register_forward_hook(residual_hook(tag)))
    try:
        audit = golden.spectral_audit(model, dataset_root, check_stop, matrices=spectral_matrices)
    finally:
        for hook in hooks:
            hook.remove()

    rows = {}
    for (tag, name), total in totals.items():
        rows.setdefault(tag, {})[name] = total if name.endswith("_out") else total / counts[tag, name]
    for (tag, name), value in peaks.items():
        rows[tag][name] = value
    for row in rows.values():
        for name in tuple(row):
            if name.endswith("_ms"):
                mean_name = name.removesuffix("_ms") + "_mean"
                variance = row.pop(name) - row.get(mean_name, 0)**2
                suffix = "_std" if mean_name in row else "_rms"
                row[name.removesuffix("_ms") + suffix] = max(0, variance)**0.5
    audit["blocks"] = rows
    audit["adapter_nonfinite"] = nonfinite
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
