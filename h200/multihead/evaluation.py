"""Deterministic clean input and validation passes with architecture audits."""
from contextlib import contextmanager
import math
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
from architecture import (
    ALL, DIAGONAL, INPUT, MEMORY, REL, SL2, STATIC_P1_VARIANTS, U2, early_blocks, late_blocks, scaled_mixing,
)
from lorentz_audit import statistics
from recipe import TRAIN_IMAGES
from subset import check_manifest
from transport_audit import gibbs_static, measure
import v60_audit
import staticp1_audit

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
        pin_memory=True, prefetch_factor=2 if workers else None, persistent_workers=persistent,
        multiprocessing_context=clean_worker_context() if workers else None, worker_init_fn=init_loader_worker,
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
    if not hasattr(model, "terminal_cayley_raw"):
        return golden.spectral_matrices(model)
    mixing = scaled_mixing(model.terminal_cayley_raw, model.terminal_log_scale_raw)
    terminal = torch.complex(*mixing) + torch.eye(64)
    scales = (1.5 * model.terminal_log_scale_raw.tanh()).exp()
    stats = golden.spectral_matrices(model, terminal_mixing=mixing)
    stats.update(scaled_g_min=float(scales.min()), scaled_g_max=float(scales.max()),
                 scaled_g_d_quantiles=dict(zip(
                     ("p00", "p05", "p25", "p50", "p75", "p95", "p100"),
                     torch.quantile(scales, scales.new_tensor((0, .05, .25, .5, .75, .95, 1))).tolist(),
                     strict=True)),
                 scaled_g_spectrum_error=float((torch.linalg.svdvals(terminal) - scales.sort(descending=True).values).abs().max()))
    return stats


def spectral_audit(model, dataset_root, check_stop):
    if model.suite_variant in STATIC_P1_VARIANTS:
        return staticp1_audit.audit(model, lambda: golden.spectral_audit(
            model, dataset_root, check_stop, matrices=spectral_matrices,
        ))
    rows, aggregates, hooks = {}, {}, []
    nonfinite = 0

    def observe(tag, block, scan, *, early, coarse):
        def hook(_module, inputs, write):
            nonlocal nonfinite
            reader = block.pole_input_projection if coarse else block.reader
            drive = reader(inputs[0])
            batch = drive.shape[0]
            if hasattr(block, "v60_transport") or hasattr(block, "memory_transport"):
                measured = v60_audit.measure(block, drive, write, early=early, coarse=coarse)
            elif hasattr(block, "transport"):
                measured = measure(block, drive, write)
            elif getattr(block, "gibbs_write", False):
                measured = gibbs_static(block, drive, write)
            elif model.suite_variant == U2:
                measured = {"write_output_rms": float(write.square().mean().sqrt())}
            else:
                measured = statistics(scan, drive, write, early=early, coarse=coarse,
                                      relational=model.suite_variant in (REL, SL2, MEMORY))
            row = rows.setdefault(tag, {})
            weights = aggregates.setdefault(tag, {})
            for name, value in measured.items():
                if not math.isfinite(value):
                    nonfinite += 1
                if name.endswith(("_max", "_error")):
                    row[name] = max(row.get(name, -math.inf), value)
                elif name.endswith("_min"):
                    row[name] = min(row.get(name, math.inf), value)
                else:
                    total, count = weights.get(name, (0., 0))
                    weights[name] = (total + batch * (value**2 if name.endswith("_rms") else value), count + batch)
        return hook

    blocks = [(tag, block, block.pole_scan, False, False) for tag, block in late_blocks(model)]
    if model.suite_variant in (ALL, DIAGONAL, INPUT):
        blocks.extend((tag, block, block if coarse else block.pole_scan, True, coarse)
                      for tag, block, coarse, _ in early_blocks(model) if tag != "stage3")
    model.cpu().float().eval()
    for tag, block, scan, early, coarse in blocks:
        hooks.append(block.write_adapter.register_forward_hook(observe(tag, block, scan, early=early, coarse=coarse)))
    try:
        audit = golden.spectral_audit(model, dataset_root, check_stop, matrices=spectral_matrices)
    finally:
        for hook in hooks:
            hook.remove()
    with torch.no_grad():
        for tag, _, scan, early, _ in blocks:
            row = rows[tag]
            for name, (total, count) in aggregates[tag].items():
                value = total / count
                row[name] = value**.5 if name.endswith("_rms") else value
            if "alignment_boost_product" in row:
                boost = row.pop("alignment_boost_mean")
                boost_variance = max(0., row.pop("alignment_boost_rms")**2 - boost**2)
                alignment_variance = max(0., row["alignment_rms"]**2 - row["alignment_mean"]**2)
                covariance = row.pop("alignment_boost_product") - boost * row["alignment_mean"]
                deviation = math.sqrt(alignment_variance * boost_variance)
                row["alignment_effective_boost_correlation"] = covariance / max(deviation, 1e-15)
    audit["blocks"] = rows
    audit["adapter_nonfinite"] = nonfinite
    return audit


@contextmanager
def descriptor_precision(model, precision):
    if precision == "fp32":
        yield
        return
    if precision != "bf16":
        raise ValueError(precision)
    hook = model.classifier.register_forward_pre_hook(
        lambda _module, args: (args[0].bfloat16().float(), *args[1:]),
    )
    try:
        yield
    finally:
        hook.remove()


@torch.inference_mode()
def validation_descriptors(model, loader, device, check_stop, precision):
    model.eval()
    descriptors, labels = [], []
    for index, (inputs, targets) in enumerate(device_batches(loader, device, channels_last=True)):
        if index % 128 == 0:
            check_stop()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            descriptor = model(inputs)[-1]
        descriptors.append(descriptor)
        labels.append(targets)
    descriptors, labels = map(torch.cat, (descriptors, labels))
    if (labels.numel() != 5000 or descriptors.dtype != torch.float32 or
            not torch.isfinite(descriptors).all()):
        raise RuntimeError("Incomplete or nonfinite final descriptors")
    if precision == "bf16" and not torch.equal(descriptors, descriptors.bfloat16().float()):
        raise RuntimeError("Descriptor rounding was bypassed")
    return descriptors, labels


@torch.inference_mode()
def score_affines(model, descriptors):
    head = model.classifier.affine
    weight, bias = head.linear.weight.double(), head.linear.bias.double()
    scales = head.standardizer.eval_full_scales().double() if not head.folded_standardizer else None
    values = descriptors.double()
    if scales is not None:
        values = values * scales
    precise = torch.nn.functional.linear(values, weight, bias)
    groups = descriptors.split(256)
    native = torch.cat([head(torch.nn.functional.pad(group, (0, 0, 0, 256 - len(group))))[:len(group)]
                        for group in groups])
    if not torch.isfinite(precise).all() or not torch.isfinite(native).all():
        raise FloatingPointError("Nonfinite frozen or folded affine output")
    return precise, native
