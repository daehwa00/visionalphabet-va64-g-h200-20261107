"""Locked ImageNet-100 training recipe and capture inputs."""
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from architecture import build_model

RUN_ID = "v8-wavefront-bornwrite-suite-20261210"
SEED = 501
TRAIN_IMAGES = 130_000
VAL_IMAGES = 5_000
BATCH = 128
STEPS = TRAIN_IMAGES // BATCH
EPOCHS = 100
WARMUP = 5
COOLDOWN = 96
PEAK_LR = 0.003
MIN_LR = 1e-6
MIX_PROB = 1.0
SWITCH_PROB = 0.5
MIXUP_ALPHA = 0.8
CUTMIX_ALPHA = 1.0
MODAL_MULTIPLIER = 1 / 3
GRAD_CLIP = 1.0


def build(variant, device, classes=100):
    return build_model(variant, classes=classes).to(device=device, memory_format=torch.channels_last)


def build_optimizer(model):
    named = dict(model.named_parameters())
    manifest = json.loads(Path(__file__).with_name("canonical_optimizer_groups.json").read_text())
    if "terminal_cayley_raw" in named:
        for name in ("delta_re", "delta_im"):
            manifest["standard"].remove(name)
        manifest["modal_analysis"].extend(("terminal_cayley_raw", "terminal_log_scale_raw"))
    # Extend the original topology using the canonical 14x14 block group roles.
    reference = "backbone.extra_same_resolution_blocks.14.2."
    for names in manifest.values():
        repeated = [name.removeprefix(reference) for name in names if name.startswith(reference)]
        names.extend(f"backbone.extra_same_resolution_blocks.14.{index}.{tail}"
                     for index in range(3, 6) for tail in repeated)
    projection = "backbone.stage3.augmented.memory_projection.weight"
    if projection in named:
        manifest["standard"].append(projection)
    cayley = [name for name in manifest["standard"] if name.endswith(".channel_cayley_raw")]
    if len(cayley) != 9:
        raise RuntimeError("Canonical Nano must have nine Cayley-coordinate tensors")
    manifest["standard"] = [name for name in manifest["standard"] if name not in cayley] + cayley
    grouped = set().union(*manifest.values())
    for name, parameter in named.items():
        if name in grouped:
            continue
        if name.rsplit(".", 1)[-1].startswith(("pair_", "dephase_raw_")):
            manifest["pole_geometry"].append(name)
            continue
        if name.endswith(".beta_raw"):
            manifest["pole_geometry"].append(name)
            continue
        if not any(field in name for field in (".write_adapter.", ".read_adapter.", ".transport.", ".v8_controls.", ".coherent_carry.")):
            raise RuntimeError(f"Unclassified Nano parameter: {name}")
        manifest["standard" if parameter.ndim >= 2 and not name.endswith(".bias") else "bias_norm"].append(name)
    if set().union(*manifest.values()) != set(named) or sum(map(len, manifest.values())) != len(named):
        raise RuntimeError("Optimizer group coverage does not match the Nano model")
    device = next(model.parameters()).device
    groups = [
        dict(name=name, params=[named[key] for key in names],
             lr=torch.tensor(PEAK_LR * lr_multiplier(name), dtype=torch.float32, device=device),
             weight_decay=0.05 if name == "standard" else 0.0)
        for name, names in manifest.items()
    ]
    optimizer_class = torch.optim.AdamW
    import os
    if getattr(model, "suite_variant", "") in ("VA-V10-Trig-ResInit","VA-V10.3-ResInit-CoherentCarry") and os.environ.get("ALPHABET_V12_OPT_LIBRARY"):
        from va_v12_optimizer import HoistedAdamW
        optimizer_class = HoistedAdamW
    return optimizer_class(groups, betas=(0.9, 0.999), fused=True, capturable=device.type == "cuda")


def lr_multiplier(name):
    return MODAL_MULTIPLIER if name == "modal_analysis" else 1.0


def learning_rate(step):
    """Map a zero-based optimizer update to the scheduled base rate."""
    warmup_updates = WARMUP * STEPS
    if step < warmup_updates:
        return MIN_LR + (PEAK_LR - MIN_LR) * step / (warmup_updates - 1)
    elapsed = (step - warmup_updates + 1) / ((EPOCHS - WARMUP) * STEPS)
    return MIN_LR + (PEAK_LR - MIN_LR) * (1 + math.cos(math.pi * elapsed)) / 2


def phase(epoch):
    trunk = epoch < COOLDOWN
    return (0.05, True) if trunk else (0.00, False)


def validate_at(epoch):
    return epoch == 1 or epoch >= COOLDOWN or (epoch <= 90 and epoch % 10 == 0)


def milestone_at(epoch):
    return epoch == 95 or epoch % 25 == 0


def mix_batch(inputs, targets, decisions, permutation_generator, enabled):
    if not enabled or decisions.random() >= MIX_PROB:
        return inputs, targets, 1.0
    permutation = torch.randperm(
        len(targets), device=inputs.device, generator=permutation_generator,
    )
    if decisions.random() < SWITCH_PROB:
        weight = float(decisions.beta(CUTMIX_ALPHA, CUTMIX_ALPHA))
        height, width = inputs.shape[-2:]
        ratio = math.sqrt(1 - weight)
        half_h, half_w = int(height * ratio / 2), int(width * ratio / 2)
        center_y, center_x = int(decisions.integers(height)), int(decisions.integers(width))
        y0, y1 = max(0, center_y - half_h), min(height, center_y + half_h)
        x0, x1 = max(0, center_x - half_w), min(width, center_x + half_w)
        patch = inputs[:, :, y0:y1, x0:x1]
        patch.copy_(patch[permutation])
        weight = 1.0 - (y1 - y0) * (x1 - x0) / (height * width)
    else:
        weight = float(decisions.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        inputs = torch.lerp(inputs, inputs[permutation], 1.0 - weight)
    return inputs.contiguous(memory_format=torch.channels_last), targets[permutation], weight


def graph_scalars(device):
    """Allocate the two reusable FP32 scalar inputs to the replay slot."""
    return tuple(torch.empty((), dtype=torch.float32, device=device) for _ in range(2))


def graph_batch(inputs, targets, decisions, permutation_generator, enabled, weight_slot, smoothing_slot):
    inputs = inputs.to(dtype=torch.float32, memory_format=torch.channels_last)
    targets = targets.contiguous()
    inputs, partner, weight = mix_batch(inputs, targets, decisions, permutation_generator, enabled)
    weight_slot.fill_(float(weight))
    return inputs, targets, partner, weight_slot, smoothing_slot


def objective(logits, target, partner, weight, smoothing):
    log_prob = F.log_softmax(logits.float(), dim=-1)
    clean = log_prob.gather(1, target[:, None]).mean()
    mixed = log_prob.gather(1, partner[:, None]).mean()
    return -torch.lerp(torch.lerp(mixed, clean, weight), log_prob.mean(), smoothing)
