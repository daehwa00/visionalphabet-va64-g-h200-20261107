"""Full-model CPU contracts before requesting any remote GPU allocation."""

import torch
from torch.nn import functional as F
from torch._dynamo.utils import counters

from architecture import SL2, STATIC_ALL, TRAIN_VARIANTS, build_model, early_blocks, late_blocks
from lorentz import generators
from recipe import BATCH, COOLDOWN, EPOCHS, STEPS, build_optimizer, phase
from transport import pauli, unitary
from transport_audit import dense_frame
from v60_audit import measure
from v60_transport import controls, exponential, input_frame, scalar_prefix


def check_origin():
    rng = torch.Generator().manual_seed(501)
    direction = torch.randn(4, 3, generator=rng, dtype=torch.float64) * .2
    torque = torch.cross(direction, direction.roll(1, 0), dim=-1)
    decay = torch.full((4, 4), -.3, dtype=torch.float64)

    def memory_generator(raw):
        h, t, rates = direction.to(raw), torque.to(raw), decay.to(raw)
        xi, phase, (spin,) = controls(raw, rates)
        return .5 * xi[:, None] * h, -.5 * (phase[:, None] * h + spin[:, None] * t)

    entries = (
        (3, lambda raw: unitary(.5 * raw, global_phase=False, reverse=False)),
        (2, lambda raw: input_frame(raw, decay.to(raw), direction.to(raw))),
        (3, lambda raw: exponential(*memory_generator(raw))),
    )
    for width, frame in entries:
        origin = torch.zeros(4, width, dtype=torch.float64, requires_grad=True)
        def matrix(raw):
            return torch.view_as_real(dense_frame(frame(raw))).reshape(-1)
        assert torch.autograd.gradcheck(matrix, (origin,), eps=1e-6, atol=1e-5, rtol=0.)
        for scale in (0., 1e-5, .2, 30.):
            angles = torch.randn(4, width, generator=rng, dtype=torch.float64) * scale
            ref = dense_frame(frame(angles))
            observed = dense_frame(frame(angles.float()))
            jac32 = torch.autograd.functional.jacobian(matrix, angles.float())
            jac64 = torch.autograd.functional.jacobian(matrix, angles)
            assert (ref - observed).abs().max() < 1e-5
            assert (jac32 - jac64).abs().max() < 1e-5
            assert (torch.linalg.det(observed) - 1).abs().max() < 1e-6
    raw = torch.randn(4, 3, generator=rng, dtype=torch.float64) * 8
    real, imag = memory_generator(raw)
    matrix = dense_frame(exponential(real, imag))
    exact = torch.matrix_exp(dense_frame(pauli(real)) + 1j * dense_frame(pauli(imag)))
    assert (matrix - exact).abs().max() < 1e-12
    norm = torch.linalg.svdvals(matrix)[..., 0]
    assert (norm <= real.norm(dim=-1).exp() + 1e-12).all()
    assert (norm.square() * decay[:, 0].exp() <= .995).all()
    print("Full precision origin, Jacobian, determinant and logarithmic-norm checks passed", flush=True)


def make(variant):
    return build_model(variant).to(memory_format=torch.channels_last)


def check_scalar_prefix():
    rng = torch.Generator().manual_seed(501)
    for width in (7, 14, 28, 56):
        shape = (2, 3, width, 8, 4)
        args = tuple(torch.randn(shape, generator=rng).mul(.2).requires_grad_() for _ in range(4))
        pole, write = torch.complex(*args[:2]), torch.complex(*args[2:])
        state = torch.zeros_like(write.select(2, 0))
        oracle = []
        for a, u in zip(pole.unbind(2), write.unbind(2), strict=True):
            state = a * state + u
            oracle.append(state)
        oracle = torch.stack(oracle, 2)
        observed = torch.complex(*scalar_prefix(args[:2], args[2:], 2))
        assert (observed - oracle).abs().max() < 1e-5
        native_grad = torch.autograd.grad(observed.abs().square().sum(), args)
        oracle_grad = torch.autograd.grad(oracle.abs().square().sum(), args)
        assert max((a - b).abs().max() for a, b in zip(native_grad, oracle_grad, strict=True)) < 1e-5
    print("Parallel scalar scan and sequential gradient parity passed", flush=True)


@torch.no_grad()
def verify_pair(model, baseline, images):
    target = make(baseline).train()
    model.train()
    p, q = model(images)[0], target(images)[0]
    assert p.isfinite().all() and q.isfinite().all()
    assert torch.equal(p.view(torch.int32), q.view(torch.int32)), (model.suite_variant, (p-q).abs().max())
    print(model.suite_variant, "bitwise Step-0", baseline, 0.0, flush=True)


@torch.no_grad()
def check_transport(model):
    blocks = [(tag, block, False, False) for tag, block in late_blocks(model)]
    blocks += [(tag, block, True, coarse) for tag, block, coarse, _ in early_blocks(model) if tag != "stage3"]
    for tag, block, early, coarse in blocks:
        if not hasattr(block, "v60_transport") and not hasattr(block, "memory_transport"):
            continue
        scan = block if coarse else block.pole_scan
        for _, frequency, _, gamma in generators(scan, early=early, full_carrier=early):
            assert (frequency[..., 0] != 0).all() and gamma.count_nonzero() == 0
        controllers = [block.v60_transport] if hasattr(block, "v60_transport") else [
            block.transport, block.memory_transport,
        ]
        for controller in controllers:
            for parameter in controller.parameters():
                parameter.normal_(std=.12)
        reader = block.pole_input_projection if coarse else block.reader
        source = .2 * torch.randn(2, 8, 8, reader.input_channels)
        drive = .08 * torch.randn(2, 8, 8, reader.output_modes * 2)
        write = block.write_adapter(source)
        row = measure(block, drive, write, early=early, coarse=coarse, check_scan=True)
        print(tag, row, flush=True)
        assert max(row["scan_error"], row["readout_error"]) < 1e-5, row
        assert row["physical_hermiticity_max"] < 1e-6 and row["physical_eigenvalue_min"] >= -1e-6, row
        assert row["physical_oracle_relative_error"] < 1e-5, row
        assert row["transport_group_error"] < 1e-6 and row["wilson_curvature_rms"] > 0, row
        assert row["contraction_max"] <= .995 and row["lyapunov_growth_rate_max"] < 0, row


def graph(model, images):
    torch._dynamo.reset()
    counters.clear()
    optimizer = build_optimizer(model)
    compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
    new = {name: 0. for name, _ in model.named_parameters()
           if any(token in name for token in (
               ".write_adapter.", ".transport.", ".v60_transport.", ".memory_transport.", ".pair_",
           ))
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
    check_scalar_prefix()
    images = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
    for variant, baseline in zip(TRAIN_VARIANTS, (STATIC_ALL, STATIC_ALL, SL2), strict=True):
        model = make(variant)
        count = sum(p.numel() for p in model.parameters()) + 461700
        print(variant, f"{count:,} IN-1K parameters", flush=True)
        verify_pair(model, baseline, images)
        graph(model, images)
        check_transport(model)
    print("All CPU contracts passed", flush=True)


if __name__ == "__main__":
    main()
