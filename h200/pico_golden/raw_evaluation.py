"""Validation, streaming clean RMS moments, and the final CPU audit."""
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets.folder import pil_loader

from alphabet.classifier_heads import expected_calibration_error
from alphabet.complex_scan_stage import ComplexScanStage
from alphabet.image_layers import LivePolewiseComplexRMS
from alphabet.memory_backbone import SwiGLU
from alphabet.nosoftnorm import UnitaryChannelReadout
from imagenet100_data_runtime import device_batches, transforms_for_imagenet100
from imagenet_compact_manifest import CompactImageFolder
from recipe import SEED, TRAIN_IMAGES, VAL_IMAGES


def clean_dataset(data_root, split):
    return CompactImageFolder(data_root / split, transforms_for_imagenet100()[1], pil_loader)


@torch.inference_mode()
def freeze_full_dataset_rms(model, data_root, device, check_stop):
    standardizer = model.classifier.affine.standardizer
    if not isinstance(standardizer, LivePolewiseComplexRMS):
        raise TypeError("Expected live complex RMS")
    dataset = clean_dataset(data_root, "train")
    if len(dataset) != TRAIN_IMAGES or len(dataset.classes) != 1000:
        raise RuntimeError("Incomplete clean training manifest")
    # Keep full float32 batches out of worker shared memory.
    loader = DataLoader(dataset, batch_size=256, num_workers=0, pin_memory=False)
    model.eval()
    total = torch.zeros_like(standardizer.running_ms, dtype=torch.float64)
    samples = 0
    for index, (inputs, _) in enumerate(device_batches(loader, device, channels_last=True)):
        if index % 64 == 0:
            check_stop()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            descriptor = model(inputs)[-1]
        re, im = descriptor.double().chunk(2, dim=-1)
        total.add_((re.square() + im.square()).sum(dim=0))
        samples += len(inputs)
    if samples != TRAIN_IMAGES:
        raise RuntimeError(f"Clean RMS processed {samples} training images")
    moments = (total / samples).float()
    if not torch.isfinite(moments).all():
        raise FloatingPointError("Nonfinite clean RMS moments")
    rms = (moments + standardizer.eps**2).sqrt()
    standardizer.running_ms.copy_(moments)
    standardizer.ema_weight.fill_(1)
    standardizer.running_mean.zero_()
    return dict(samples=samples, poles=rms.numel(), minimum=float(rms.min()),
                median=float(rms.median()), maximum=float(rms.max()),
                fraction_below_epsilon=float((moments.sqrt() < standardizer.eps).float().mean()))


@torch.inference_mode()
def collect_validation(model, loader, device, check_stop):
    model.eval()
    logits, labels = [], []
    for index, (inputs, targets) in enumerate(device_batches(loader, device, channels_last=True)):
        if index % 256 == 0:
            check_stop()
        # The certified terminal implementation disables autocast for the affine head.
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            predicted = model(inputs)[0]
        if predicted.dtype != torch.float32:
            raise RuntimeError("Expected FP32 validation logits")
        logits.append(predicted)
        labels.append(targets)
    logits, labels = torch.cat(logits), torch.cat(labels)
    if len(labels) != VAL_IMAGES or not torch.isfinite(logits).all():
        raise RuntimeError("Incomplete or nonfinite validation")
    return logits, labels


def temperature_fit(logits, labels):
    """Find the CE minimum via bisection in inverse temperature."""
    correct = logits.gather(1, labels[:, None])
    centered = logits - correct
    low, high = 1e-3, 128.0
    for _ in range(22):
        inverse = (low + high) / 2
        derivative = ((centered * (centered * inverse).softmax(-1)).sum(-1)).mean()
        if derivative > 0:
            high = inverse
        else:
            low = inverse
    inverse = (low + high) / 2
    return 1 / inverse, F.cross_entropy(logits * inverse, labels).item()


def scores(logits, labels, *, calibration=False):
    correct = logits.topk(5).indices.eq(labels[:, None])
    result = dict(samples=len(labels), top1=float(correct[:, 0].float().mean()),
                  top5=float(correct.any(1).float().mean()),
                  ce=F.cross_entropy(logits, labels).item())
    if calibration:
        temperature, ce_at_temperature = temperature_fit(logits, labels)
        result.update(ece_15=expected_calibration_error(logits, labels, bins=15),
                      temperature=temperature, ce_at_temperature=ce_at_temperature)
    return result


def spectral_matrices(model, *, terminal_mixing=None):
    w_ch, w_pole, gamma, gamma_lindblad = [], [], [], []
    for module in model.modules():
        if isinstance(module, UnitaryChannelReadout):
            w_ch.append(torch.complex(*module.channel_weights()) + torch.eye(4))
            w_pole.append(torch.complex(module.delta_re, module.delta_im) + torch.eye(32))
        if isinstance(module, ComplexScanStage):
            for gamma_axis, axis in zip(module._damping_fields(), ("h", "v"), strict=True):
                gamma.append(gamma_axis.min())
                eta_raw = getattr(module, f"eta_raw_{axis}", None)
                if eta_raw is not None:
                    baseline = gamma_axis.flatten() / 2
                    eta = baseline[:, None] * F.softplus(eta_raw - 4)
                    # Gamma = gamma I/2 + diag(0, eta_1, eta_2).
                    gamma_lindblad.append(torch.cat((baseline[:, None], baseline[:, None] + eta), 1).min())
    channel = torch.cat(w_ch)
    eye = torch.eye(4)
    drift = torch.linalg.matrix_norm(channel - eye)
    re, im = (model.delta_re, model.delta_im) if terminal_mixing is None else terminal_mixing
    terminal = torch.complex(re, im) + torch.eye(re.shape[-1])
    head_s = torch.linalg.svdvals(model.classifier.affine.linear.weight)
    return dict(
        w_ch_mixers=len(channel),
        max_w_ch_kappa=float(torch.linalg.cond(channel).max()),
        max_gram=float(torch.linalg.matrix_norm(channel.mH @ channel - eye).max()),
        w_ch_minus_identity_fro=dict(min=float(drift.min()), median=float(drift.median()), max=float(drift.max())),
        max_w_pole_kappa=float(torch.linalg.cond(torch.cat(w_pole)).max()),
        terminal_g_kappa=float(torch.linalg.cond(terminal)),
        folded_head_kappa=float(head_s[0] / head_s[-1]),
        head_stable_rank=float(head_s.square().sum() / head_s[0].square()),
        gamma_min=float(torch.stack(gamma).min()), min_lambda_gamma=float(torch.stack(gamma_lindblad).min()),
    )


@torch.inference_mode()
def spectral_audit(model, data_root, check_stop, *, matrices=spectral_matrices):
    model.cpu().float().eval()
    dataset = clean_dataset(data_root, "val")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(SEED))[:128]
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=4, num_workers=0, pin_memory=False)
    seen_gates = {}
    counts = dict(nan=0, inf=0)

    def count(values):
        counts["nan"] += int(values.isnan().sum())
        counts["inf"] += int(values.isinf().sum())

    def gate_hook(module, inputs, output):
        gate = F.silu(output.chunk(2, dim=-1)[1]).flatten(0, -2)
        count(gate)
        seen_gates[module] |= gate.ne(0).any(dim=0)

    hooks = []
    for module in model.modules():
        if isinstance(module, SwiGLU):
            seen_gates[module.value_gate] = torch.zeros(module.hidden, dtype=torch.bool)
            hooks.append(module.value_gate.register_forward_hook(gate_hook))
    try:
        if not seen_gates:
            raise RuntimeError("CPU audit found no SwiGLU gates")
        for values in model.state_dict().values():
            count(values)
        for index, (inputs, _) in enumerate(loader):
            if index % 8 == 0:
                check_stop()
            logits, _, _, _, descriptors = model(inputs.contiguous(memory_format=torch.channels_last))
            count(logits)
            count(descriptors)
    finally:
        for hook in hooks:
            hook.remove()
    return dict(samples=len(indices), dead_gates=sum(int((~alive).sum()) for alive in seen_gates.values()),
                gates=sum(alive.numel() for alive in seen_gates.values()), **counts, **matrices(model))
