"""Full-model CPU contracts before requesting any remote GPU allocation."""

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from architecture import CLEAN_REL, GIBBS, REL, SCALED, TRAIN_VARIANTS, build_model, late_blocks
from lorentz import generators
from recipe import BATCH, COOLDOWN, EPOCHS, STEPS, build_optimizer, phase
from transport import lorentz, unitary
from transport_audit import dense_frame, measure


def check_origin():
    gen = torch.Generator().manual_seed(501)
    h = torch.randn(4, 3, generator=gen, dtype=torch.float64) * .2
    decay = torch.full((4,), -.3, dtype=torch.float64)
    entries = [
        (2, lambda p: lorentz(p, h, decay, reverse=False)),
        (3, lambda p: unitary(p, global_phase=False, reverse=False)),
        (4, lambda p: unitary(p, global_phase=True, reverse=False)),
    ]
    for width, frame in entries:
        def real_matrix(p):
            return torch.view_as_real(dense_frame(frame(p))).reshape(-1)

        origin = torch.zeros(4, width, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(real_matrix, (origin,), eps=1e-6, atol=1e-5, rtol=0.)
        for scale in (0., 1e-5, .2):
            angles = torch.randn(4, width, generator=gen, dtype=torch.float64) * scale
            m = dense_frame(frame(angles))
            assert torch.isfinite(m).all()
            if width == 2:
                assert (torch.linalg.det(m) - 1).abs().max() < 1e-6
                assert (torch.linalg.svdvals(m)[..., 0] * decay.exp()).max() <= .995
            else:
                assert (m.mH @ m - torch.eye(2)).abs().max() < 1e-6
        print("Origin derivative and group checks passed", width, flush=True)


def make(variant):
    return build_model(variant).to(memory_format=torch.channels_last)


@torch.no_grad()
def verify_pair(model, baseline, images):
    target = make(baseline).train()
    model.train()
    p, q = model(images)[0], target(images)[0]
    assert p.isfinite().all() and q.isfinite().all()
    assert torch.equal(p.view(torch.int32), q.view(torch.int32)), (model.suite_variant, (p-q).abs().max())
    print(model.suite_variant, "bitwise Step-0", baseline, 0.0, flush=True)
    if baseline == CLEAN_REL:
        archive = make(REL).train()
        d = p - archive(images)[0]
        print("Archived pure-dephasing delta", float(d.abs().max()), float(d.square().mean().sqrt()), flush=True)


@torch.no_grad()
def check_transport(model):
    for tag, block in late_blocks(model):
        scan = block.pole_scan
        if model.suite_variant != TRAIN_VARIANTS[-1]:
            assert not hasattr(scan, "dephase_raw_h") and not hasattr(scan, "dephase_raw_v")
            assert all(gamma.count_nonzero() == 0 for *_, gamma in generators(scan, early=False))
        assert all(phase.count_nonzero() for phase in scan._effective_phases())
        if not hasattr(block, "transport"):
            continue
        controller = block.transport
        weight, bias = controller.weight.clone(), controller.bias.clone()
        try:
            controller.weight.normal_(std=.17)
            controller.bias.normal_(std=.12)
            source = .3 * torch.randn(2, 7, 7, block.reader.input_channels)
            drive = block.reader(source)
            write = block.write_adapter(source, drive) if controller.kind == "u2" else block.write_adapter(source)
            row = measure(block, drive, write, check_scan=True)
            print(tag, row, flush=True)
            assert max(row["scan_error"], row["readout_error"]) < 1e-5, row
            assert row["physical_hermiticity_max"] < 1e-6 and row["physical_eigenvalue_min"] >= -1e-6, row
            assert row["transport_group_error"] < 1e-6 and row["wilson_curvature_rms"] > 0, row
            if controller.kind == "sl2":
                assert row["contraction_max"] <= .995, row
            else:
                assert row["static_contraction_error"] < 1e-6, row
        finally:
            controller.weight.copy_(weight)
            controller.bias.copy_(bias)


def graph(model, images):
    torch._dynamo.reset()
    counters.clear()
    optimizer = build_optimizer(model)
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    new = {name: 0. for name, _ in model.named_parameters()
           if any(token in name for token in (".write_adapter.", ".read_adapter.", ".transport.", ".beta_raw"))
           or name.startswith("terminal_")}
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(compiled(images)[0], torch.tensor([3, 17]))
        loss.backward()
        assert torch.isfinite(loss)
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), name
                if name in new:
                    new[name] = max(new[name], float(p.grad.abs().max()))
        optimizer.step()
        print(model.suite_variant, "backward", step, "finite loss", float(loss.detach()), flush=True)
    assert min(new.values()) > 0, [key for key, value in new.items() if value == 0]
    assert sum(counters["graph_break"].values()) == 0, counters["graph_break"]
    print(model.suite_variant, "zero graph breaks and active tensors", len(new), min(new.values()), flush=True)


def main():
    torch.set_num_threads(2)
    torch.manual_seed(97)
    assert (BATCH, STEPS, EPOCHS, COOLDOWN) == (128, 1015, 100, 96)
    assert phase(95) == (0.05, True) and phase(96) == (0, False)
    check_origin()
    images = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
    for variant, baseline in zip(TRAIN_VARIANTS, (CLEAN_REL, GIBBS, SCALED), strict=True):
        model = make(variant)
        count = sum(p.numel() for p in model.parameters()) + 461700
        print(variant, f"{count:,} IN-1K parameters", flush=True)
        verify_pair(model, baseline, images)
        check_transport(model)
        graph(model, images)
    print("All CPU contracts passed", flush=True)


if __name__ == "__main__":
    main()
