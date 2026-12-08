"""Verify model parity, gradient onset, and data and recipe contracts on CPU."""
from pathlib import Path
import re
import sys

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from architecture import TRAIN_VARIANTS, VARIANTS, build_model, late_blocks
from observables import CrossHeadCoherentObs, QueryResidual
from recipe import BATCH, COOLDOWN, EPOCHS, STEPS, build_optimizer, learning_rate, phase, validate_at
from subset import WNIDS


def norms(module):
    return {name: float(param.grad.norm()) for name, param in module.named_parameters() if param.grad is not None}


def check_observable_layouts():
    fields = torch.randn(4, 2, 3, 2, 4, 64)
    states = fields.reshape(4, 2, 3, 2, 4, 2, 32).permute(1, 2, 3, 4, 5, 6, 0).flatten(-3)
    source = torch.randn(2, 3, 2, 104)
    collapsed = torch.zeros(2, 3, 2, 256)
    rng = torch.Generator().manual_seed(501)
    for complementary in (False, True):
        branch = QueryResidual(104, rng, complementary=complementary)
        branch.lambda_scale.data.fill_(1)
        assert torch.equal(branch(source, fields, collapsed, grouped=True),
                           branch(source, states, collapsed, grouped=False))
    for rank in (4, 8):
        branch = CrossHeadCoherentObs(104, rank, rng)
        assert torch.equal(branch.features(fields, True), branch.features(states, False))
        assert branch.features(fields, True).shape == (12, 32 if rank == 4 else 128)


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
    check_observable_layouts()
    base = build_model("base").to(memory_format=torch.channels_last).train()
    with torch.no_grad():
        baseline = base(images)[0]
    for variant in VARIANTS[1:]:
        model = build_model(variant).to(memory_format=torch.channels_last).train()
        assert all(torch.equal(value, model.state_dict()[name]) for name, value in base.state_dict().items()
                   if ".standardizer." not in name)
        with torch.no_grad():
            logits = model(images)[0]
        parity = (logits - baseline).abs().max().item()
        assert parity == 0.0, (variant, parity)
        print(f"{variant} FP32 Step-0 max delta {parity}")
        if variant not in TRAIN_VARIANTS:
            continue
        counters.clear()
        compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
        optimizer = build_optimizer(model)
        group_params = [p for group in optimizer.param_groups for p in group["params"]]
        assert len({id(p) for p in group_params}) == len(group_params)
        assert {id(p) for p in group_params} == {id(p) for p in model.parameters()}
        for step in (1, 2):
            optimizer.zero_grad(set_to_none=True)
            F.cross_entropy(compiled(images)[0], torch.tensor([3, 17])).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            required = []
            for _, block in late_blocks(model):
                if block.query_readout is not None:
                    required.append((block.query_readout, "lambda_scale" if step == 1 else "delta_re"))
                if block.cross_head_readout is not None:
                    required.append((block.cross_head_readout, "out_proj.weight" if step == 1 else "a_re"))
            for block in model.modules():
                adapter = getattr(block, "write_adapter", None)
                if adapter is not None:
                    required.append((adapter, "projection.weight" if step == 1 else "dwconv.weight"))
            minimum = min(norms(module)[name] for module, name in required)
            assert minimum > 0, (variant, step, minimum)
            optimizer.step()
            print(f"{variant} gradient onset step {step}: minimum norm {minimum:.6g}")
        assert sum(counters["graph_break"].values()) == 0
        print(f"{variant} full graph CPU trace: zero Dynamo graph breaks")
        torch._dynamo.reset()
    print("All CPU contracts passed")


if __name__ == "__main__":
    main()
