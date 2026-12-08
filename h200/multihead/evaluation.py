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
from architecture import late_blocks
from recipe import TRAIN_IMAGES
from subset import check_manifest

collect_validation = golden.collect_validation
scores = golden.scores
spectral_audit = golden.spectral_audit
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
    standardizer.running_ms.copy_(moments)
    standardizer.ema_weight.fill_(1)
    standardizer.running_mean.zero_()
    rms = (moments + standardizer.eps**2).sqrt()
    duration = time.perf_counter() - start
    return dict(samples=samples, poles=rms.numel(), minimum=float(rms.min()), median=float(rms.median()),
                maximum=float(rms.max()), fraction_below_epsilon=float((rms < standardizer.eps).float().mean()),
                workers=CLEAN_WORKERS, seconds=duration, throughput_img_s=samples / duration)


def audited_validation(model, validation, device, check_stop):
    stats, hooks, cross_heads = {}, [], {}

    def record(tag, values, count):
        if tag in stats:
            current, seen = stats[tag]
            stats[tag] = (current + values, seen + count)
        else:
            stats[tag] = (values, count)

    def router_hook(tag):
        def hook(_module, _inputs, logits):
            probabilities = logits.float().reshape(-1, 4).softmax(-1)
            record(tag, probabilities.sum(0), len(probabilities))
        return hook

    def coherence_hook(tag):
        def hook(_module, inputs):
            features = inputs[0].float().reshape(-1, 4, 32)
            energy = features.square().sum(dim=(0, 2))
            values = torch.stack((energy[:2].sum(), energy[2:].sum()))
            record(tag, values, len(features) * 64)
        return hook

    try:
        for tag, block in late_blocks(model):
            query = block.query_readout
            cross_head = block.cross_head_readout
            if query is not None:
                hooks.append(query.router.up.register_forward_hook(router_hook(tag)))
            if cross_head is not None and cross_head.rank == 8:
                cross_heads[tag] = cross_head
                hooks.append(cross_head.out_proj.register_forward_pre_hook(coherence_hook(tag)))
        logits, labels = collect_validation(model, validation, device, check_stop)
    finally:
        for hook in hooks:
            hook.remove()

    result = {}
    for tag, (values, count) in stats.items():
        if tag in cross_heads:
            rms = (values / count).sqrt()
            share = rms / rms.sum().clamp_min(1e-12)
            result[tag] = dict(zip(("relative_phase_rms", "phase_sum_rms"), rms.tolist(), strict=True))
            result[tag]["rms_share"] = dict(zip(("relative_phase", "phase_sum"), share.tolist(), strict=True))
            result[tag]["off_diagonal_power_ratio"] = cross_heads[tag].off_diagonal_ratio()
        else:
            result[tag] = {f"alpha_{i}": value for i, value in enumerate((values / count).tolist())}
    return logits, labels, result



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
