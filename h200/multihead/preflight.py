"""FP32 architecture and training-graph checks on the Mac CPU."""

import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from alphabet.memory_backbone import FactorizedMemoryReader
from alphabet.softball_lindblad_unified import block_coefficients
from architecture import ALL, DECOUPLED, LATE, SCALED, VARIANTS, build_model, early_blocks, late_blocks, scaled_mixing
from pure_relation import AMPLITUDE, fast_states, reference_states, relation, relation_axes, relation_paths, split_query
from relation_audit import carrier_statistics, density_stats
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


@torch.no_grad()
def check_relation(model, variant):
    if variant == DECOUPLED:
        for tag, block in late_blocks(model):
            scan = block.pole_scan
            if scan.phase_mode == "zero":
                raise AssertionError("Amplitude phase is disabled")
            old = block_coefficients(scan, (2, 7, 8, 128))
            new = block_coefficients(scan, (2, 7, 8, 128), decouple_carrier=True)
            for original, altered in zip(old, new, strict=True):
                assert torch.equal(original[:, list(AMPLITUDE)], altered[:, list(AMPLITUDE)])
                assert altered[:, list(AMPLITUDE), 1].abs().max() > 0
            row = carrier_statistics(scan, torch.randn(2, 7, 8, 128) * .2)
            assert row["hermiticity_max"] < 1e-5 and row["eigenvalue_min"] >= -1e-6
            assert row["diagonal_imag_max"] < 1e-6, row
            print(tag, row)
        return
    blocks = [(tag, block.pole_scan, False, False) for tag, block in late_blocks(model)]
    if variant == ALL:
        blocks.extend((tag, block if transition else block.pole_scan, True, transition)
                      for tag, block, transition, _ in early_blocks(model))
    for tag, scan, early, coarse in blocks:
        shape = (2, 6, 8, (2 if early else 4) * scan.modes)
        query = split_query(torch.randn(shape) * .22)
        qr, qi = query
        theta = torch.randn_like(qr[..., :1])
        rotation = (qr * theta.cos() - qi * theta.sin(), qi * theta.cos() + qr * theta.sin())
        inputs = relation(query)
        phase_error = max((a - b).abs().max().item() for a, b in zip(inputs, relation(rotation), strict=True))
        jump = hasattr(scan, "jump_raw_h")
        axes = relation_axes(scan, shape, early=early, carrier_free=True)
        states, horizontal = reference_states(inputs, axes, jump=jump, coarse=coarse, pauli=not coarse)
        errors = [density_stats(*pair) for pair in (states, *horizontal)]
        herm = max(row["hermiticity_max"] for row in errors)
        eig = min(row["eigenvalue_min"] for row in errors)
        assert phase_error < 1e-6 and herm < 1e-5 and eig >= -1e-6, (tag, phase_error, herm, eig)
        axes = relation_axes(scan, shape, early=early)
        reference, _ = reference_states(inputs, axes, jump=jump, coarse=coarse, pauli=not coarse)
        fast, _ = fast_states(inputs, axes, coarse=coarse)
        error = max((a - b).abs().max().item() for a, b in zip(reference, fast, strict=True))
        path_error = (relation_paths(query, inputs, fast, coarse=coarse, late=not early)
                      - relation_paths(query, inputs, reference, coarse=coarse, late=not early)).abs().max().item()
        assert max(error, path_error) < 1e-5, (tag, error, path_error)
        print(f"{tag}: phase error {phase_error:.8g}, Hermiticity {herm:.8g}, eigenvalue {eig:.8g}, "
              f"scan error {error:.8g}, path error {path_error:.8g}")


def main():
    torch.set_num_threads(2)
    torch.manual_seed(97)
    assert tuple(Path(sys.argv[1]).read_text().splitlines()) == WNIDS
    assert (BATCH, STEPS, EPOCHS, COOLDOWN) == (128, 1015, 100, 96)
    assert phase(95) == (0.05, True) and phase(96) == (0, False)
    check_scaled_g()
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
        if variant in (LATE, ALL, DECOUPLED):
            check_relation(model, variant)
        optimizer = build_optimizer(model)
        roles = {id(p): g for g in optimizer.param_groups for p in g["params"]}
        added = {}
        for name, parameter in model.named_parameters():
            if ".write_adapter." in name or name.startswith("terminal_") or name.rsplit(".", 1)[-1].startswith("pair_"):
                added[name] = parameter
                group = roles[id(parameter)]
                if name.startswith("terminal_"):
                    assert group["name"] == "modal_analysis" and group["weight_decay"] == 0
                    assert abs(float(group["lr"]) - .001) < 1e-9
                if name.rsplit(".", 1)[-1].startswith("pair_"):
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
