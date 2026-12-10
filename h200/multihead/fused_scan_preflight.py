"""Fail the launcher before training if fused H200 scans differ from the FP32 reference."""
import torch

from v60_matrix_cuda import _fused_sl2c_scan_1d, encode, planes, sequential as matrix_reference
from v60_scalar_cuda import _fused_diag_scan_1d, sequential as scalar_reference
from v60_transport import controls, exponential, input_frame


def compare(fused, reference, arguments, metadata, generator):
    arguments = tuple(value.detach().requires_grad_() for value in arguments)
    actual = fused(*arguments, *metadata)
    expected = reference(*arguments, *metadata)
    if isinstance(actual, torch.Tensor):
        actual, expected = (actual,), (expected,)
    incoming = tuple(torch.randn(value.shape, device=value.device, generator=generator) * .05
                     for value in expected)
    grad_actual = torch.autograd.grad(actual, arguments, incoming)
    grad_expected = torch.autograd.grad(expected, arguments, incoming)
    forward = max(float((a.detach() - b.detach()).abs().max()) for a, b in zip(actual, expected, strict=True))
    backward = max(float((a.detach() - b.detach()).abs().max()) for a, b in zip(grad_actual, grad_expected, strict=True))
    if not (forward < 1e-5 and backward < 1e-5):
        raise RuntimeError(f"Fused scan parity failed at {metadata}: {forward=}, {backward=}")
    return forward, backward


def run(device):
    generator = torch.Generator(device=device).manual_seed(501)

    def random(shape):
        return torch.randn(shape, device=device, generator=generator)

    summary = []
    for length in (56, 28, 14, 7):
        for axis in (1, 2):
            shape = (2, length, 3, 32, 4) if axis == 1 else (2, 3, length, 32, 4)
            raw = .3 * random((*shape[:-1], 2))
            decay = torch.full(shape, -.13, device=device)
            xi, angle, _ = controls(raw, decay)
            ar = ((decay + xi.unsqueeze(-1) * .5).exp() * angle.cos().unsqueeze(-1))
            ai = ar * angle.sin().unsqueeze(-1)
            ur, ui = .08 * random(shape), .08 * random(shape)
            zero = torch.zeros_like(ar)
            static = decay.exp()
            for reverse in (False, True):
                metadata = axis, reverse
                fwd, adj = compare(_fused_diag_scan_1d, scalar_reference,
                                   (ar, ai, ur, ui), metadata, generator)
                baseline = scalar_reference(static, zero, ur, ui, *metadata)
                at_origin = _fused_diag_scan_1d(static, zero, ur, ui, *metadata)
                if any(not torch.equal(a.view(torch.int32), b.view(torch.int32))
                       for a, b in zip(at_origin, baseline, strict=True)):
                    raise RuntimeError(f"Scalar Step-0 mismatch at {length=}, {metadata=}")
                summary.append(dict(scan="scalar", length=length, axis=axis, reverse=reverse,
                                    forward=fwd, adjoint=adj, step0=0.0))
                if length not in (14, 7):
                    continue
                direction = .25 * random((*shape[:-1], 3))
                k = encode(planes(input_frame(raw, decay, direction)))
                identity = encode(planes(input_frame(torch.zeros_like(raw), decay, direction)))
                u = encode((ur, ui))
                torque_axis = torch.cross(direction, .25 * random(direction.shape), dim=-1)
                memory_raw = torch.cat((raw, .3 * random((*shape[:-1], 1))), -1)
                boost, rotation, (torque,) = controls(memory_raw, decay)
                memory_frame = encode(planes(exponential(
                    .5 * boost.unsqueeze(-1) * direction,
                    -.5 * (rotation.unsqueeze(-1) * direction + torque.unsqueeze(-1) * torque_axis),
                )))
                for post in (False, True):
                    coef = (ar, ai)
                    if post:
                        coef = tuple(value[..., :1].expand_as(value) for value in coef)
                    fwd, adj = compare(_fused_sl2c_scan_1d, matrix_reference,
                                       (encode(coef), memory_frame if post else k, u), (*metadata, post), generator)
                    at_origin = _fused_sl2c_scan_1d(encode((static, zero)), identity, u, *metadata, post)
                    expected = encode(baseline)
                    if not torch.equal(at_origin.view(torch.int32), expected.view(torch.int32)):
                        raise RuntimeError(f"Matrix Step-0 mismatch at {length=}, {metadata=}, {post=}")
                    summary.append(dict(scan="matrix", length=length, axis=axis, reverse=reverse,
                                        carrier_after=post, forward=fwd, adjoint=adj, step0=0.0))
    return dict(status="PASS", cases=summary)
