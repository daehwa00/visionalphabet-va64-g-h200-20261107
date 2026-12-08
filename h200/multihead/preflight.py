"""Verify the champion suite against the pinned Nano-G8 on Mac CPU."""
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from architecture import (
    DROP_PATH, HEADS64, TRAIN_VARIANTS, VARIANTS, DirGate, DropPath,
    build_model, cayley_mixing, coefficients, early_blocks, late_blocks,
    phasor_action, rotate, set_drop_path,
)
from observables import SoftCHC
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


def check_gauge():
    params = torch.randn(9, 64, 2)
    vector = torch.randn(9, 128) * 0.1
    phase = torch.randn(9, 1)
    gauge = torch.polar(torch.ones_like(phase), phase)
    def as_complex(packed):
        return torch.complex(*packed.chunk(2, -1))
    def as_packed(complex_vector):
        return torch.cat((complex_vector.real, complex_vector.imag), -1)

    gain, theta = params.unbind(-1)
    u1 = torch.polar(torch.ones_like(theta), theta)
    gram1 = (u1.abs().square() - 1).abs().max().item()
    value1 = as_complex(phasor_action(params, vector))
    action1 = (value1 - 2 * gain.sigmoid() * u1 * as_complex(vector)).abs().max().item()
    gauge1 = (as_complex(phasor_action(params, as_packed(gauge * as_complex(vector)))) -
              gauge * value1).abs().max().item()
    angles = torch.randn(9, 32, 4)
    value2 = as_complex(rotate(angles, vector))
    gauge2 = (as_complex(rotate(angles, as_packed(gauge * as_complex(vector)))) -
              gauge * value2).abs().max().item()
    raw = torch.randn(64, 64) * 0.3
    terminal = torch.eye(64) + torch.complex(*cayley_mixing(raw))
    vector64 = as_complex(vector)
    gram64 = (terminal.mH @ terminal - torch.eye(64)).abs().max().item()
    gauge64 = ((gauge * vector64) @ terminal.T - gauge * (vector64 @ terminal.T)).abs().max().item()
    kappa = torch.linalg.cond(terminal).item()
    assert max(gram1, action1, gauge1, gauge2, gram64, gauge64, abs(kappa - 1)) < 1e-5
    print(f"U(1) Gram {gram1:.9g}, action {action1:.9g}, gauge {gauge1:.9g}")
    print(f"U(2) gauge {gauge2:.9g}; U(64) Gram {gram64:.9g}, gauge {gauge64:.9g}, kappa {kappa:.9g}")


def check_layout():
    shape = 4, 2, 3, 2, 4, 64
    # Exercise the physical strides of the grouped native scan output.
    fields = torch.randn(4, 64, 2, 3, 2, 4).movedim(1, -1)
    def to_reference(grouped):
        return grouped.reshape(4, 2, 3, 2, 4, 2, 32).permute(1, 2, 3, 4, 5, 6, 0).flatten(-3)

    states = to_reference(fields)
    source = torch.randn(2, 3, 2, 104)
    collapsed = torch.zeros(2, 3, 2, 256)
    generator = torch.Generator().manual_seed(501)
    direction = DirGate(104)
    chc = SoftCHC(104, generator)
    with torch.no_grad():
        assert tuple(fields.shape) == shape
        assert torch.equal(direction(source, fields, grouped=True), fields)
        direction.up.weight.normal_()
        chc.lambda_chc.fill_(1)
        gated = direction(source, fields, grouped=True)
        gated_ref = direction(source, states, grouped=False)
        assert torch.equal(to_reference(gated), gated_ref)
        assert torch.equal(chc(source, gated, collapsed, grouped=True),
                           chc(source, gated_ref, collapsed, grouped=False))
    print("DirGate and SoftCHC grouped and reference layouts match bitwise")


def check_drop_path():
    layer = DropPath(0.10)
    source, output = torch.zeros(1024, 3, 2, 4), torch.ones(1024, 3, 2, 4)
    layer.eval()
    assert layer(source, output) is output
    layer.train()
    layer.enabled = False
    assert layer(source, output) is output
    layer.enabled = True
    first, second = layer(source, output), layer(source, output)
    assert first.eq(0).any() and first.gt(1).any() and not torch.equal(first, second)
    assert torch.equal(first, first[:, :1, :1, :1].expand_as(first))
    assert torch.allclose(first.max(), torch.tensor(1.0 / .90))
    print("DropPath verified stochastic per-image masks, inverse keep scaling, eval and clean identity")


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
        if name.rsplit(".", 1)[-1] in ("obs_dir", "obs_dir_re", "obs_dir_im"):
            assert roles[id(parameter)] == "obs_direction", name
        if any(f".{part}." in name for part in ("polar_write", "polar_read", "write_adapter", "read_adapter", "dir_gate", "soft_chc")):
            assert roles[id(parameter)] == ("standard" if parameter.ndim > 1 else "bias_norm"), name
        if name == "terminal_cayley_raw":
            assert roles[id(parameter)] == "modal_analysis" and parameter.shape == (64, 64)
        if ".pole_scan." in name:
            assert roles[id(parameter)] == "pole_geometry", name
    return optimizer


def gradient_contract(model, step):
    adapters = []
    immediate = []
    for _, block, transition, _ in early_blocks(model):
        adapters.append(block.write_adapter)
        if not transition:
            adapters.append(block.read_adapter)
    for _, block in late_blocks(model):
        adapters.extend((block.polar_write, block.polar_read))
        if block.second_bank is not None:
            bank = block.second_bank
            adapters.extend((bank.polar_write, bank.polar_read))
            immediate.extend((bank.reader.spatial_weight, bank.memory_projection.weight))
        if block.dir_gate is not None:
            adapters.append(block.dir_gate)
        if block.soft_chc is not None:
            chc = block.soft_chc
            immediate.extend([chc.lambda_chc] if step == 1 else [chc.gate.up.weight, chc.p_re, chc.out_projection])
    if hasattr(model, "terminal_cayley_raw"):
        immediate.append(model.terminal_cayley_raw)
    for adapter in adapters:
        immediate.extend([adapter.up.weight] if step == 1 else [adapter.dwconv.weight, adapter.down.weight])
    return min(p.grad.norm().item() for p in immediate)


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
    check_gauge()
    check_layout()
    check_drop_path()
    base = build_model("base").to(memory_format=torch.channels_last).eval()
    with torch.no_grad():
        baseline = base(images)[0]
    for variant in VARIANTS[1:]:
        model = build_model(variant).to(memory_format=torch.channels_last).eval()
        optimizer = check_groups(model)
        state = model.state_dict()
        replaced = {"delta_re", "delta_im"} if variant in TRAIN_VARIANTS else set()
        assert all(torch.equal(value, state[name]) for name, value in base.state_dict().items()
                   if name not in replaced)
        with torch.no_grad():
            logits = model(images)[0]
        if variant == HEADS64:
            assert torch.isfinite(logits).all()
            for tag, block in late_blocks(model):
                bank = block.second_bank
                if tag.startswith("S3."):
                    for component in ("reader", "pole_scan", "path_collapse", "memory_projection"):
                        assert getattr(bank, component) is not getattr(block, component)
                    assert not torch.equal(bank.reader.point_weight, block.reader.point_weight)
                    assert not torch.equal(bank.memory_projection.weight, block.memory_projection.weight)
                    assert not torch.equal(bank.path_collapse.obs_dir_re, block.path_collapse.obs_dir_re)
                else:
                    assert bank is None
            print(f"{variant} verified seven independent dual banks and single banks in both S4 blocks")
        else:
            parity = (logits - baseline).abs().max().item()
            assert parity == 0.0 and torch.equal(logits.view(torch.int32), baseline.view(torch.int32)), (variant, parity)
            print(f"{variant} bitwise FP32 Step-0 max delta {parity}")
        rates = [m.rate for m in model.modules() if isinstance(m, DropPath)]
        expected = DROP_PATH.get(variant, 0)
        assert all(abs(rate - expected * i / 10) < 1e-9 for i, rate in enumerate(sorted(rates)))
        assert len(rates) == 11
        model.train()
        set_drop_path(model, True)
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
