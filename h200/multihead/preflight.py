"""Mac FP32 preflight for the RAW write-only suite."""
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from architecture import (
    CCSP, FREE, GAUGE, LIFT, SCALED, VARIANTS, adjoint, build_model, cayley_2x2,
    coefficients, early_blocks, late_blocks, phasor_action, polar_action, scaled_mixing,
)
from interference import axis_kernel, directional_energy
from recipe import BATCH, COOLDOWN, EPOCHS, STEPS, build_optimizer, phase
from subset import WNIDS


def check_gauge():
    angles = torch.randn(8, 32, 4)
    frame = coefficients(angles)
    unitary = torch.stack([torch.complex(r, i) for r, i in frame], -1).unflatten(-1, (2, 2))
    errors = [(unitary @ unitary.mH - torch.eye(2)).abs().max().item()]
    for width in (128, 256):
        drive = 0.25 * torch.randn(8, width)
        errors.append((polar_action(polar_action(drive, adjoint(frame)), frame) - drive).abs().max().item())
    phase = torch.randn(8, 64)
    c, s = phase.cos(), phase.sin()
    vector = 0.25 * torch.randn(8, 128)
    errors.extend(((c.square() + s.square() - 1).abs().max().item(),
                   (phasor_action(phasor_action(vector, (c, -s)), (c, s)) - vector).abs().max().item()))
    assert max(errors) < 1e-6, errors
    print(f"U(1)/U(2) Gram and both gauge layout self-cancellations: max error {max(errors):.9g}", flush=True)


def check_scaled_g():
    zeros = scaled_mixing(torch.zeros(64, 64), torch.zeros(64))
    assert all(torch.count_nonzero(delta) == 0 for delta in zeros)
    kappa, worst = 0.0, 0.0
    for magnitude in (0.1, 0.75, 2.0, 5.0):
        raw, beta = torch.randn(64, 64) * magnitude, torch.randn(64) * magnitude
        expected = (1.5 * beta.tanh()).exp().sort(descending=True).values
        singular = torch.linalg.svdvals(torch.eye(64) + torch.complex(*scaled_mixing(raw, beta)))
        kappa = max(kappa, float(singular[0] / singular[-1]))
        worst = max(worst, float((expected - singular).abs().max()))
    assert kappa <= math.exp(3) + 1e-4 and worst < 1e-4, (kappa, worst)
    print(f"ScaledUG zero delta, max kappa {kappa:.9g}, max spectrum error {worst:.9g}", flush=True)


def check_interference():
    real, imag = torch.randn(2, 3, 4, 32, 2) * 0.1, torch.randn(2, 3, 4, 32, 2) * 0.1
    def random_axis(length):
        alpha = torch.polar(torch.rand(32) * 0.4 + 0.5, torch.randn(32) * 0.3)
        gain = torch.polar(torch.rand(32) * 0.2 + 0.1, torch.randn(32) * 0.3)
        return axis_kernel((alpha.real, alpha.imag, gain.real, gain.imag), length)

    kx, ky = random_axis(4), random_axis(3)
    complex_drive = torch.complex(real, imag)
    phase = torch.randn(32, 2)
    rotated = complex_drive * torch.polar(torch.ones_like(phase), phase)
    maximum, gauge = 0.0, 0.0
    for mode in ("pointwise", "global"):
        fields = directional_energy(real, imag, kx, ky, mode)
        rotated_fields = directional_energy(rotated.real, rotated.imag, kx, ky, mode)
        for index, ((coherent, energy), (rc, re)) in enumerate(zip(fields, rotated_fields, strict=True)):
            kernels = []
            for reverse, coefficients in ((index >= 2, kx), (index % 2 == 1, ky)):
                kernel = torch.complex(*coefficients[:2])
                kernels.append(kernel.flip((-2, -1)).conj() if reverse else kernel)
            x, y = kernels
            kernel = (y[:, :, None, :, None] * x[:, None, :, None, :]).permute(1, 2, 0, 3, 4).flatten(-2)
            variance = kernel.abs().square().sum(-1)
            if mode == "global":
                variance = variance.mean((0, 1), keepdim=True)
            taps = complex_drive.permute(0, 3, 4, 1, 2).flatten(-2)
            contributions = kernel[None, ..., None, :] * taps[:, None, None]
            auto = contributions.abs().square().sum(-1)
            pairs = torch.triu_indices(12, 12, offset=1)
            cross = 2 * (contributions[..., pairs[0]] * contributions[..., pairs[1]].conj()).real.sum(-1)
            denominator = variance[None, ..., None].clamp_min(1e-8)
            maximum = max(maximum, float((coherent - energy - cross / denominator).abs().max()),
                          float((energy - auto / denominator).abs().max()))
            vis = (coherent - energy) / (coherent + energy + 1e-6)
            rotated_vis = (rc - re) / (rc + re + 1e-6)
            gauge = max(gauge, float((vis - rotated_vis).abs().max()))
            assert vis.abs().max() <= 1
    assert maximum < 1e-5 and gauge < 1e-5, (maximum, gauge)
    print(f"2D normalized pairwise interference/energy max error {maximum:.9g}, phase invariance {gauge:.9g}", flush=True)


def adapters(model):
    return [b.write_adapter for _, b, _, _ in early_blocks(model)] + [b.write_adapter for _, b in late_blocks(model)]


def check_ccsp(model):
    highest_error, highest_gram = 0.0, 0.0
    with torch.no_grad():
        for adapter in adapters(model):
            for parameter in (adapter.self_weight, adapter.context_weight, adapter.bias):
                parameter.normal_(std=0.25)
            drive = torch.randn(8, 2 * adapter.context.input_modes) * 0.2
            phase = torch.polar(torch.ones(8, 1), torch.randn(8, 1))

            def rotate(values):
                transformed = torch.complex(*values.chunk(2, -1)) * phase
                return torch.cat((transformed.real, transformed.imag), -1)

            highest_error = max(highest_error, float((adapter(None, rotate(drive)) - rotate(adapter(None, drive))).abs().max()))
            for parameter in (adapter.self_weight, adapter.context_weight, adapter.bias):
                parameter.zero_()
        frame = cayley_2x2(torch.randn(8, 32, 4))
        unitary = torch.stack([torch.complex(r, i) for r, i in frame], -1).unflatten(-1, (2, 2))
        highest_gram = float((unitary.mH @ unitary - torch.eye(2)).abs().max())
    assert max(highest_error, highest_gram) < 1e-6
    print(f"CCSP equivariance max error {highest_error:.9g}, Cayley U(2) max Gram error {highest_gram:.9g}", flush=True)


def check_gradients(model, variant, step):
    active = []
    for module in adapters(model):
        if variant == CCSP:
            active.extend((module.self_weight, module.context_weight, module.bias) if step == 1
                          else (module.context.weight_real, module.context.weight_imag))
        else:
            active.extend((module.up.weight,) if step == 1 else (module.dwconv.weight, module.down.weight))
    if variant == SCALED:
        active.extend((model.terminal_cayley_raw, model.terminal_log_scale_raw))
    if variant == LIFT:
        active.extend(b.interference.scale if step == 1 else b.interference.projection.weight
                      for _, b in late_blocks(model))
    minimum = min(float(parameter.grad.norm()) for parameter in active)
    assert minimum > 0, (variant, step, minimum)
    return minimum


def main():
    torch.set_num_threads(2)
    torch.manual_seed(97)
    assert tuple(Path(sys.argv[1]).read_text().splitlines()) == WNIDS
    assert (BATCH, STEPS, EPOCHS, COOLDOWN) == (128, 1015, 100, 96)
    assert phase(95) == (0.05, True) and phase(96) == (0, False)
    check_gauge()
    check_scaled_g()
    check_interference()
    images = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
    base = build_model("base").to(memory_format=torch.channels_last).eval()
    with torch.no_grad():
        baseline = base(images)[0]
    params1k = (2538056, 2663272, 2663272, 2659240, 2575720, 2672497)
    for variant, count in zip(VARIANTS, params1k, strict=True):
        model = build_model(variant).to(memory_format=torch.channels_last).eval()
        assert sum(p.numel() for p in model.parameters()) == count - 461700
        state = model.state_dict()
        replaced = {"delta_re", "delta_im"} if variant == SCALED else set()
        assert all(torch.equal(value, state[name]) for name, value in base.state_dict().items() if name not in replaced)
        assert not any("drop_path" in name or "read_adapter" in name for name, _ in model.named_modules())
        if variant == CCSP:
            check_ccsp(model)
        with torch.no_grad():
            logits = model(images)[0]
        assert torch.equal(logits.view(torch.int32), baseline.view(torch.int32)), (variant, (logits - baseline).abs().max())
        print(f"{variant}: bitwise FP32 Step-0 delta 0.0, {count:,} IN-1K parameters, DropPath 0.0", flush=True)
        optimizer = build_optimizer(model)
        if variant == SCALED:
            group = next(g for g in optimizer.param_groups if g["name"] == "modal_analysis")
            assert float(group["lr"]) == float(torch.tensor(0.001)) and group["weight_decay"] == 0
            assert {id(model.terminal_cayley_raw), id(model.terminal_log_scale_raw)} <= {id(p) for p in group["params"]}
        model.train()
        counters.clear()
        compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
        for step in ((1,) if variant == "base" else (1, 2)):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(compiled(images)[0], torch.tensor([3, 17])).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), variant
            minimum = 0.0 if variant == "base" else check_gradients(model, variant, step)
            optimizer.step()
            print(f"{variant}: update {step}, finite gradients, minimum adapter gradient norm {minimum:.9g}", flush=True)
        assert sum(counters["graph_break"].values()) == 0
        print(f"{variant}: 0 Dynamo graph breaks", flush=True)
        torch._dynamo.reset()
    print("All CPU contracts passed", flush=True)


if __name__ == "__main__":
    main()
