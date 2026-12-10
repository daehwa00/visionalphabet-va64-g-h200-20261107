"""Fail-fast FP64 oracle for all Late Static-P1 tile specializations."""
import torch

from v63_tile import (
    DIAGONAL, MEMORY, STATIC_MEMORY, STATIC_NO_TORQUE, STATIC_TORQUE,
    normalize_query, pack_grouped, query_frame, reference, tile,
)

MODES = {"full": STATIC_MEMORY, "torque_only": STATIC_TORQUE, "no_torque": STATIC_NO_TORQUE}
TOLERANCE = 1e-5


def operands(length, mode, *, batch=2, heads=2):
    rng = torch.Generator().manual_seed(174 + length)
    def rand(*shape, scale=.2):
        return torch.randn(shape, generator=rng, dtype=torch.float64) * scale

    shape = (batch, heads, length, length)
    write = rand(*shape, 4, 2, scale=.08)
    normalized = normalize_query((rand(*shape, 2), rand(*shape, 2)), True)
    query = torch.stack(normalized, -1)
    empty = write.new_empty((0,))
    basis = features = memory = empty
    if mode == DIAGONAL:
        real, imag = rand(*shape, 2), rand(*shape, 2)
        t = torch.polar(torch.ones_like(imag), imag)
        frames = torch.stack((real.exp(), t.conj(), t, (-real).exp()), -1)
        rotation = torch.linalg.matrix_exp(1j * torch.diag_embed(rand(heads, 2)))
        basis = torch.view_as_real(rotation.flatten(-2))
    else:
        x = torch.view_as_complex(rand(*shape, 2, 2, 2, 2, scale=.08))
        rotation = x - torch.eye(2, dtype=x.dtype) * x.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] / 2
        frames = torch.linalg.matrix_exp(rotation).flatten(-2)
        if mode >= MEMORY:
            features = rand(*shape, 4, scale=.25)
            memory = torch.cat((rand(heads, 21, scale=.45),
                                torch.full((heads, 1), .3, dtype=write.dtype)), -1)
    decay = rand(heads, 2, 4, scale=.02) - .38
    a = torch.polar(decay.exp(), rand(heads, 2, 4))
    w = torch.polar(torch.full_like(decay, .8), rand(heads, 2, 4))
    axes = torch.view_as_real(torch.stack((a, w), 2))
    frames = empty if mode in (STATIC_MEMORY, STATIC_TORQUE, STATIC_NO_TORQUE) else torch.view_as_real(frames)
    return write, query, frames, basis, axes, features, memory


def check_query():
    for dtype in (torch.float32, torch.float64):
        q = torch.randn(1000, 2, 2, dtype=dtype)
        q[:4] *= torch.tensor([0, 1e-18, 1e-12, 1e14], dtype=dtype)[:, None, None]
        q.requires_grad_()
        r = query_frame(torch.complex(*normalize_query(q.unbind(-1), True)))
        eye = torch.eye(2, dtype=r.dtype)
        d = torch.randn_like(r)
        unitarity = (r.mH @ r - eye).abs().max().item()
        det = (r.det() - 1).abs().max().item()
        energy = ((r.mH @ d @ r).abs().square().sum((-2, -1)) - d.abs().square().sum((-2, -1))).abs().max().item()
        assert torch.equal(r[0], eye) and torch.equal(r[1], eye)
        assert unitarity < 1e-6 and det < 1e-6 and energy < 1e-5
        (r.real.sum() + r.imag.sum()).backward()
        assert torch.isfinite(q.grad).all()
        print(f"SU(2) {dtype} unitarity={unitarity:.3g} determinant={det:.3g} energy={energy:.3g}", flush=True)


def verify(device, report):
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("Whole H200 gate requires compute capability 9.0")
    cases = []
    for length in (7, 14):
        for name, mode in MODES.items():
            inputs = tuple(x.to(device=device, dtype=torch.float32).contiguous().requires_grad_()
                           for x in operands(length, mode))
            oracle = tuple(x.detach().double().requires_grad_() for x in inputs)
            for axis in (0, 1):
                for unified in (False, True):
                    out = tile(*inputs, mode, axis, unified)
                    expected = reference(*oracle, mode, axis, unified)
                    grad = torch.sin(torch.arange(out.numel(), device=device)).reshape_as(out) * .07
                    actual = torch.autograd.grad(out, inputs, grad)
                    wanted = torch.autograd.grad(expected, oracle, grad.double(), allow_unused=True)
                    forward = (out.double() - expected).abs().max().item()
                    errors = [(x.double() - y).abs().max()
                              for x, y in zip(actual, wanted, strict=True) if y is not None]
                    adjoint = torch.stack(errors).max().item()
                    packed = tile(*inputs, mode, axis, unified, True)
                    packed_matches = torch.equal(packed, pack_grouped(out))
                    packed_grad = pack_grouped(grad)
                    native_grad = packed_grad.unflatten(-1, (2, inputs[0].size(1))).permute(1, 6, 2, 3, 4, 0, 5)
                    packed_adjoint = torch.autograd.grad(packed, inputs, packed_grad)
                    unpacked_adjoint = torch.autograd.grad(
                        tile(*inputs, mode, axis, unified), inputs, native_grad.float().contiguous(),
                    )
                    packed_matches &= all(torch.equal(x, y) for x, y in zip(packed_adjoint, unpacked_adjoint, strict=True))
                    passed = bool(forward <= TOLERANCE and adjoint <= TOLERANCE and packed_matches)
                    row = dict(length=length, mode=name, first_axis=axis,
                               observable="unified_rq" if unified else "relread",
                               forward=forward if torch.isfinite(torch.tensor(forward)) else None,
                               adjoint=adjoint if torch.isfinite(torch.tensor(adjoint)) else None,
                               packed_matches=packed_matches, passed=passed)
                    report(row)
                    if not passed:
                        raise RuntimeError(f"Late Static-P1 parity failure: {row}")
                    cases.append(row)
    return dict(passed=len(cases), cases=24, max_forward=max(x["forward"] for x in cases),
                max_adjoint=max(x["adjoint"] for x in cases), tolerance=TOLERANCE)
