import math
import torch
from torch.nn import functional as F

MIX_PROB, SWITCH_PROB, MIXUP_ALPHA, CUTMIX_ALPHA = 1.0, 0.5, 0.8, 1.0
PEAK_LR = 0.003
MODAL_MULTIPLIER = 1 / 3


def build_optimizer(model):
    from alphabet.complex_scan_stage import ComplexScanStage
    from torch.nn.utils.parametrize import ParametrizationList

    manifest = {
        role: []
        for role in (
            "standard",
            "bias_norm",
            "pole_geometry",
            "modal_analysis",
            "obs_direction",
        )
    }
    seen = set()
    for module in model.modules():
        for field, parameter in module.named_parameters(recurse=False):
            if not parameter.requires_grad or id(parameter) in seen:
                continue
            seen.add(id(parameter))
            if isinstance(module, ParametrizationList) or field in (
                "terminal_cayley_raw",
                "terminal_log_scale_raw",
            ):
                role = "modal_analysis"
            elif field.startswith("obs_dir"):
                role = "obs_direction"
            elif (
                isinstance(module, ComplexScanStage)
                or field.startswith(("pair_", "dephase_raw_"))
                or field == "beta_raw"
            ):
                role = "pole_geometry"
            elif field == "obs_rho_raw" or (parameter.ndim >= 2 and field != "bias"):
                role = "standard"
            else:
                role = "bias_norm"
            manifest[role].append(parameter)
    assert seen == {id(p) for p in model.parameters() if p.requires_grad}
    device = next(model.parameters()).device
    groups = [
        dict(
            name=name,
            params=names,
            lr=torch.tensor(
                PEAK_LR * lr_multiplier(name), dtype=torch.float32, device=device
            ),
            weight_decay=0.05 if name == "standard" else 0.0,
        )
        for name, names in manifest.items()
        if names
    ]
    return torch.optim.AdamW(groups, betas=(0.9, 0.999), fused=True, capturable=True)


def lr_multiplier(name):
    return MODAL_MULTIPLIER if name == "modal_analysis" else 1.0


def mix_batch(inputs, targets, decisions, permutation_generator, enabled):
    if not enabled or decisions.random() >= MIX_PROB:
        return inputs, targets, 1.0
    permutation = torch.randperm(
        len(targets),
        device=inputs.device,
        generator=permutation_generator,
    )
    if CUTMIX_ALPHA > 0 and decisions.random() < SWITCH_PROB:
        weight = float(decisions.beta(CUTMIX_ALPHA, CUTMIX_ALPHA))
        height, width = inputs.shape[-2:]
        ratio = math.sqrt(1 - weight)
        half_h, half_w = int(height * ratio / 2), int(width * ratio / 2)
        center_y, center_x = (
            int(decisions.integers(height)),
            int(decisions.integers(width)),
        )
        y0, y1 = max(0, center_y - half_h), min(height, center_y + half_h)
        x0, x1 = max(0, center_x - half_w), min(width, center_x + half_w)
        patch = inputs[:, :, y0:y1, x0:x1]
        patch.copy_(patch[permutation])
        weight = 1.0 - (y1 - y0) * (x1 - x0) / (height * width)
    else:
        weight = float(decisions.beta(MIXUP_ALPHA, MIXUP_ALPHA))
        inputs = torch.lerp(inputs, inputs[permutation], 1.0 - weight)
    return (
        inputs.contiguous(memory_format=torch.channels_last),
        targets[permutation],
        weight,
    )


def graph_scalars(device):
    """Allocate the two reusable FP32 scalar inputs to the replay slot."""
    return tuple(torch.empty((), dtype=torch.float32, device=device) for _ in range(2))


def graph_batch(
    inputs,
    targets,
    decisions,
    permutation_generator,
    enabled,
    weight_slot,
    smoothing_slot,
):
    inputs = inputs.to(dtype=torch.float32, memory_format=torch.channels_last)
    targets = targets.contiguous()
    inputs, partner, weight = mix_batch(
        inputs, targets, decisions, permutation_generator, enabled
    )
    weight_slot.fill_(float(weight))
    return inputs, targets, partner, weight_slot, smoothing_slot


def objective(logits, target, partner, weight, smoothing):
    log_prob = F.log_softmax(logits.float(), dim=-1)
    clean = log_prob.gather(1, target[:, None]).mean()
    mixed = log_prob.gather(1, partner[:, None]).mean()
    return -torch.lerp(torch.lerp(mixed, clean, weight), log_prob.mean(), smoothing)
