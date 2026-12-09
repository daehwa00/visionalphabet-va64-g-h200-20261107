"""FP32 architecture and training-graph checks on the Mac CPU."""

import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from alphabet.memory_backbone import FactorizedMemoryReader
from architecture import ALL, REL, SCALED, TRAIN_VARIANTS, VARIANTS, build_model, early_blocks, late_blocks, scaled_mixing
from lorentz import generators, rotate, source_entries, zoh
from lorentz_audit import statistics
from recipe import BATCH, COOLDOWN, EPOCHS, STEPS, build_optimizer, phase
from subset import WNIDS


def check_scaled_g():
    assert all(torch.count_nonzero(delta) == 0 for delta in scaled_mixing(torch.zeros(64, 64), torch.zeros(64)))
    for magnitude in (.1, .75, 2., 5.):
        raw, beta = torch.randn(64, 64) * magnitude, torch.randn(64) * magnitude
        scales = (1.5 * beta.tanh()).exp()
        weight = torch.eye(64) + torch.complex(*scaled_mixing(raw, beta))
        v = weight / scales
        gram = (v.mH @ v - torch.eye(64)).abs().max().item()
        spectrum = torch.linalg.svdvals(weight)
        error = (spectrum - scales.sort(descending=True).values).abs().max().item()
        kappa = (spectrum[0] / spectrum[-1]).item()
        assert gram < 1e-4 and error < 1e-4 and kappa <= math.exp(3) + 1e-4, (gram, error, kappa)
        print(f"ScaledUG Gram {gram:.8g}, spectrum error {error:.8g}, kappa {kappa:.8g}")


def check_cone():
    drive = .25 * torch.randn(6, 32 * 4)
    centered, (positive, h, _, _), _ = source_entries(drive, torch.ones(6, 32), None)
    re, im = centered
    a, b, c, _ = re.unbind(-1)
    a, b = a + .5, b + .5
    reconstructed = torch.stack((2 * c, -2 * im[..., 2], a - b), -1)
    det4 = 4 * (a * b - c.square() - im[..., 2].square())
    assert (reconstructed - h).abs().max() < 1e-6
    assert (det4 - positive.square() - 1e-12).abs().max() < 1e-5
    off = torch.complex(c, im[..., 2])
    matrix = torch.stack((torch.stack((a, off), -1), torch.stack((off.conj(), b), -1)), -2)
    assert torch.linalg.eigvalsh(matrix).min() > 0
    axis = torch.randn_like(h)
    angle = axis.norm(dim=-1).unsqueeze(-1)
    normal = axis / angle
    x, y, z = (.5 * angle).sin().mul(normal).unbind(-1)
    cos = (.5 * angle.squeeze(-1)).cos()
    upper = torch.stack((torch.complex(cos, -z), torch.complex(-y, -x)), -1)
    unitary = torch.stack((upper, torch.stack((-upper[..., 1].conj(), upper[..., 0].conj()), -1)), -2)
    transformed = unitary @ matrix @ unitary.mH
    expected = torch.stack((2 * transformed[..., 0, 1].real, -2 * transformed[..., 0, 1].imag,
                            (transformed[..., 0, 0] - transformed[..., 1, 1]).real), -1)
    assert (rotate(h, axis) - expected).abs().max() < 1e-6
    zero = torch.zeros_like(drive, requires_grad=True)
    axes = torch.zeros_like(h, requires_grad=True)
    planes, _, _ = source_entries(zero, torch.ones_like(positive), axes)
    assert all(torch.count_nonzero(plane) == 0 for plane in planes)
    for grad in torch.autograd.grad(sum(plane.sum() for plane in planes), (zero, axes)):
        assert grad.isfinite().all()
    decay = -torch.rand(32) - .01
    freq = torch.randn(32)
    transfer = zoh(decay, freq)
    pole = torch.complex(decay, freq)
    assert (torch.complex(*transfer[:2]) - pole.exp()).abs().max() < 1e-6
    assert (torch.complex(*transfer[2:]) - torch.expm1(pole) / pole).abs().max() < 1e-6
    print("FP32 cone identities, source centering, rotation and ZOH passed")


@torch.no_grad()
def check_relation(model, variant):
    blocks = [(tag, block, False, False) for tag, block in late_blocks(model)]
    if variant == ALL:
        blocks.extend((tag, block, True, coarse)
                      for tag, block, coarse, _ in early_blocks(model) if tag != "stage3")
    for tag, block, early, coarse in blocks:
        scan = block if coarse else block.pole_scan
        reader = block.pole_input_projection if coarse else block.reader
        source = torch.randn(2, 6, 8, reader.input_channels) * .22
        drive = reader(source)
        row = statistics(scan, drive, block.write_adapter(source), early=early, coarse=coarse,
                         relational=variant == REL)
        assert row["physical_hermiticity_max"] == 0 and row["physical_eigenvalue_min"] >= -1e-6, (tag, row)
        if early:
            assert row["actual_hermiticity_max"] == 0 and row["actual_eigenvalue_min"] >= -1e-6, (tag, row)
        else:
            assert all(freq[..., 0].abs().max() > 0 for _, freq, _, _ in generators(scan, early=False))
        print(tag, row, flush=True)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(97)
    assert tuple(Path(sys.argv[1]).read_text().splitlines()) == WNIDS
    assert (BATCH, STEPS, EPOCHS, COOLDOWN) == (128, 1015, 100, 96)
    assert phase(95) == (0.05, True) and phase(96) == (0, False)
    check_scaled_g()
    check_cone()
    images = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
    baseline = None
    for variant in VARIANTS:
        torch._dynamo.reset()
        counters.clear()
        model = build_model(variant).to(memory_format=torch.channels_last).eval()
        assert not any("drop_path" in name or "read_adapter" in name for name, _ in model.named_modules())
        assert all(type(m) is not FactorizedMemoryReader or m.rank == 4 for m in model.modules())
        count = sum(p.numel() for p in model.parameters()) + 461700
        print(f"{variant}, {count:,} IN-1K parameters, DropPath 0.0", flush=True)
        with torch.no_grad():
            logits = model(images)[0]
        assert logits.isfinite().all()
        if variant == "base":
            baseline = logits
        if variant == SCALED:
            assert count == 2634696 and torch.equal(logits.view(torch.int32), baseline.view(torch.int32))
            print("Champion Step-0 parity is bitwise exact")
        if variant in TRAIN_VARIANTS:
            check_relation(model, variant)
        optimizer = build_optimizer(model)
        roles = {id(p): g for g in optimizer.param_groups for p in g["params"]}
        added = {}
        for name, parameter in model.named_parameters():
            if ".write_adapter." in name or name.startswith("terminal_") or name.rsplit(".", 1)[-1].startswith(("pair_", "dephase_raw_")):
                added[name] = parameter
                group = roles[id(parameter)]
                if name.startswith("terminal_"):
                    assert group["name"] == "modal_analysis" and group["weight_decay"] == 0
                    assert abs(float(group["lr"]) - .001) < 1e-9
                if name.rsplit(".", 1)[-1].startswith(("pair_", "dephase_raw_")):
                    assert group["name"] == "pole_geometry" and group["weight_decay"] == 0
                    assert abs(float(group["lr"]) - .003) < 1e-9
        model.train()
        compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
        max_gradients = dict.fromkeys(added, 0.)
        for step in (1, 2):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(compiled(images)[0], torch.tensor([3, 17]))
            loss.backward()
            for name, parameter in model.named_parameters():
                if not parameter.requires_grad:
                    continue
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), (variant, name)
                if name in added:
                    max_gradients[name] = max(max_gradients[name], float(parameter.grad.norm()))
            optimizer.step()
            print(f"{variant}: backward {step}, finite loss {float(loss.detach()):.8g} and gradients", flush=True)
        inactive = [name for name, norm in max_gradients.items() if norm == 0.]
        assert not inactive, inactive
        assert sum(counters["graph_break"].values()) == 0
        print(f"{variant}: 0 Dynamo graph breaks, {len(added)} active new tensors, "
              f"minimum gradient norm {min(max_gradients.values(), default=0.):.8g}", flush=True)
    print("All CPU contracts passed", flush=True)


if __name__ == "__main__":
    main()
