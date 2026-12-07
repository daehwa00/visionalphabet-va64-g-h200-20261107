"""Locked ImageNet-1K training recipe and capture inputs."""
import math

import torch
from torch.nn import functional as F

from model_contract import optimizer_contract
from v3_even42 import build_v3_even42

RUN_ID = "v3-unitary-wch-pico-300ep-golden-raw-20261208"
SEED = 501
TRAIN_IMAGES = 1_281_167
VAL_IMAGES = 50_000
BATCH = 2048
STEPS = TRAIN_IMAGES // BATCH
EPOCHS = 300
WARMUP = 20
COOLDOWN = 286
PEAK_LR = 0.005
MIN_LR = 1e-6
MIX_PROB = SWITCH_PROB = 0.5
MIXUP_ALPHA = CUTMIX_ALPHA = 0.2
WEIGHT_DECAY = {"standard": 0.020, "unitary_cayley": 0.004}
MODAL_MULTIPLIER = 1 / 3
GRAD_CLIP = 1.0


def build(device):
    torch.manual_seed(SEED)
    model = build_v3_even42(
        classes=1000, unitary_channel=True, channels=(64, 72, 80, 128),
        early_poles=(32, 64), post_ratio=1.75,
    )
    if sum(p.numel() for p in model.parameters()) != 1_663_464:
        raise RuntimeError("Pico parameter count changed")
    if model.classifier.affine.input_dim != 512:
        raise RuntimeError("Pico descriptor width changed")
    return model.to(device=device, memory_format=torch.channels_last)


def build_optimizer(model):
    optimizer, _ = optimizer_contract(model)
    cayley = [p for name, p in model.named_parameters() if name.endswith(".channel_cayley_raw")]
    if len(cayley) != 6 or sum(p.numel() for p in cayley) != 3072:
        raise RuntimeError("Expected six Cayley tensors with 3,072 coordinates")
    cayley_ids = {id(p) for p in cayley}
    standard = optimizer.param_groups[0]
    if standard["name"] != "standard" or not cayley_ids <= {id(p) for p in standard["params"]}:
        raise RuntimeError("Cayley tensors must come from the certified standard group")
    standard["params"] = [p for p in standard["params"] if id(p) not in cayley_ids]
    optimizer.add_param_group(dict(params=cayley, name="unitary_cayley"))
    device = next(model.parameters()).device
    for group in optimizer.param_groups:
        group["capturable"] = device.type == "cuda"
        group["betas"] = (0.9, 0.999)
        group["lr"] = torch.tensor(PEAK_LR * lr_multiplier(group["name"]), device=device)
        group["weight_decay"] = WEIGHT_DECAY.get(group["name"], 0.0)
    return optimizer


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
    return (0.10, True) if trunk else (0.00, False)


def validate_at(epoch):
    return epoch >= 285 or epoch % 10 == 0


def milestone_at(epoch):
    return epoch == 285 or epoch % 25 == 0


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
