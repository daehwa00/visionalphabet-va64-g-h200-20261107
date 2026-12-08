"""Verify the Polar suite against the pinned Nano-G8 on Mac CPU."""
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from architecture import VARIANTS, build_model, coefficients, early_blocks, late_blocks, rotate
from observables import QueryResidual, SoftCHC
from recipe import BATCH, COOLDOWN, EPOCHS, STEPS, build_optimizer, learning_rate, phase, validate_at
from subset import WNIDS


def check_rotation():
    generator = torch.Generator().manual_seed(501)
    angles = torch.randn(160, 32, 4, generator=generator)
    drive = torch.randn(160, 128, generator=generator) * 0.25
    amplitude = 2 * torch.randn(160, 32, generator=generator).sigmoid()
    unitary = torch.stack([torch.complex(re, im) for re, im in coefficients(angles)], -1).unflatten(-1, (2, 2))
    gram = torch.linalg.matrix_norm(unitary.mH @ unitary - torch.eye(2)).max().item()
    input_energy = drive.unflatten(-1, (2, 32, 2)).square().sum((1, 3))
    actual = rotate(angles, drive).unflatten(-1, (2, 32, 2)) * amplitude[:, None, :, None]
    output_energy = actual.square().sum((1, 3))
    expected = input_energy * amplitude.square()
    energy_error = (output_energy - expected).abs().max().item()
    reference = (unitary @ torch.complex(*drive.unflatten(-1, (2, 32, 2)).unbind(1)).unsqueeze(-1)).squeeze(-1)
    action_error = (torch.complex(*rotate(angles, drive).unflatten(-1, (2, 32, 2)).unbind(1))
                    - reference).abs().max().item()
    assert max(gram, energy_error, action_error) < 1e-6, (gram, energy_error, action_error)
    print(f"U(2) Gram error {gram:.9g}, scaled energy error {energy_error:.9g}, action error {action_error:.9g}")


def check_layout():
    fields = torch.randn(4, 2, 3, 2, 4, 64)
    states = fields.reshape(4, 2, 3, 2, 4, 2, 32).permute(1, 2, 3, 4, 5, 6, 0).flatten(-3)
    source = torch.randn(2, 3, 2, 104)
    collapsed = torch.zeros(2, 3, 2, 256)
    generator = torch.Generator().manual_seed(501)
    for module, scale in ((QueryResidual(104, generator, complementary=True), "lambda_scale"),
                          (SoftCHC(104, generator), "lambda_chc")):
        with torch.no_grad():
            getattr(module, scale).fill_(1)
            assert torch.equal(module(source, fields, collapsed, grouped=True),
                               module(source, states, collapsed, grouped=False))
    print("Grouped and reference readout layouts match bitwise")


def check_groups(model):
    optimizer = build_optimizer(model)
    roles = {id(p): group["name"] for group in optimizer.param_groups for p in group["params"]}
    assert len(roles) == len(list(model.parameters())) == sum(len(g["params"]) for g in optimizer.param_groups)
    for group in optimizer.param_groups:
        name = group["name"]
        assert group["weight_decay"] == (0.05 if name == "standard" else 0)
        assert abs(group["lr"].item() - (0.001 if name == "modal_analysis" else 0.003)) < 1e-9
    for name, parameter in model.named_parameters():
        if name.endswith(("channel_cayley_raw", "bogoliubov_re", "bogoliubov_im", "delta_re", "delta_im")):
            assert roles[id(parameter)] == "standard", name
        if name.endswith("obs_dir"):
            assert roles[id(parameter)] == "obs_direction", name
        if any(f".{part}." in name for part in ("polar_write", "write_adapter", "mco_read", "soft_chc")):
            assert roles[id(parameter)] == ("standard" if parameter.ndim > 1 else "bias_norm"), name
    return optimizer


def gradient_contract(model, step):
    weights = []
    for _, block, _, _ in early_blocks(model):
        writer = block.write_adapter
        weights.append(writer.projection.weight if step == 1 else writer.dwconv.weight)
    for _, block in late_blocks(model):
        writer = block.polar_write
        weights.extend([writer.up.weight] if step == 1 else [writer.dwconv.weight, writer.down.weight])
        if block.mco_read is not None:
            readout = block.mco_read
            weights.extend([readout.lambda_scale] if step == 1 else [readout.router.up.weight, readout.delta_re])
        if block.soft_chc is not None:
            chc = block.soft_chc
            weights.extend([chc.lambda_chc] if step == 1 else [chc.gate.up.weight, chc.p_re, chc.out_projection])
    return min(p.grad.norm().item() for p in weights)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(97)
    images = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
    assert tuple(Path(sys.argv[1]).read_text().splitlines()) == WNIDS
    assert len(WNIDS) == len(set(WNIDS)) == 100
    assert WNIDS == tuple(sorted(WNIDS)) and all(re.fullmatch(r"n[0-9]{8}", n) for n in WNIDS)
    assert (BATCH, STEPS, EPOCHS, COOLDOWN) == (128, 1015, 100, 96)
    assert phase(95) == (.05, True) and phase(96) == (0, False)
    assert abs(max(map(learning_rate, range(EPOCHS * STEPS))) - .003) < 1e-12
    assert [e for e in range(1, 101) if validate_at(e)] == [1, *range(10, 81, 10), *range(85, 101)]
    print("WNID mapping and locked training schedule verified")
    check_rotation()
    check_layout()
    base = build_model("base").to(memory_format=torch.channels_last).train()
    with torch.no_grad():
        baseline = base(images)[0]
    for variant in VARIANTS[1:]:
        model = build_model(variant).to(memory_format=torch.channels_last).train()
        optimizer = check_groups(model)
        state = model.state_dict()
        assert all(torch.equal(value, state[name]) for name, value in base.state_dict().items()
                   if ".standardizer." not in name)
        with torch.no_grad():
            logits = model(images)[0]
        if variant.endswith("-H64"):
            # The second scan bank and its prescribed fusion change Step 0 by design.
            assert torch.isfinite(logits).all()
            for _, block in late_blocks(model):
                assert block.second_bank.pole_scan is not block.pole_scan
            print(f"{variant} independent scan banks, finite forward and complete AdamW grouping")
            continue
        parity = (logits - baseline).abs().max().item()
        assert parity == 0.0 and torch.equal(logits.view(torch.int32), baseline.view(torch.int32)), (variant, parity)
        print(f"{variant} bitwise FP32 Step-0 max delta {parity}")
        counters.clear()
        compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
        for step in (1, 2):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(compiled(images)[0], torch.tensor([3, 17])).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            minimum = gradient_contract(model, step)
            assert minimum > 0, (variant, step, minimum)
            optimizer.step()
            print(f"{variant} gradient onset step {step}: minimum norm {minimum:.9g}")
        assert sum(counters["graph_break"].values()) == 0
        print(f"{variant} full graph CPU trace: 0 Dynamo graph breaks")
        torch._dynamo.reset()
    print("All CPU contracts passed")


if __name__ == "__main__":
    main()
