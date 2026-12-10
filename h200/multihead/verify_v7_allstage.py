"""Numerical and graph preflights for the universal V7 suite."""

import argparse
import json
import math

import torch
from torch._dynamo.utils import counters

import v7_tile as tile
import v7_transport as v7
from v63_tile import normalize_query, pauli, query_frame


def report(row):
    print(json.dumps(row, allow_nan=False), flush=True)


def operands(length, device):
    rng = torch.Generator().manual_seed(193 + length)
    shape = (1, 2, length, length)

    def sample(*dims):
        return torch.randn(*dims, generator=rng)

    field = .03 * sample(*shape, 4, 2)
    query = .25 * sample(*shape, 2, 2)
    query[:, :, 0, 0] = 0
    direction = .4 * sample(*shape, 3)
    direction = direction * torch.rsqrt(1 + direction.square().sum(-1, keepdim=True))
    angles = .21 * sample(2, 2, 4)
    pole = torch.polar(.58 + .22 * sample(2, 2, 4).sigmoid(), angles)
    radii = torch.full_like(angles, .44)
    weight = torch.polar(radii, .5 * angles)
    axes = torch.view_as_real(torch.stack((pole, weight), 2))
    return tuple(t.to(device) for t in (field, query, axes, direction))


def oracle_frame(direction, cap, mu, lam):
    generator = (.5 * torch.complex(cap * mu.tanh(), lam))[None, :, None, None, None, None]
    matrix = torch.linalg.matrix_exp(generator * pauli(direction))
    return torch.view_as_real(matrix.flatten(-2))


def verify(device, report=report):
    worst_forward = worst_adjoint = 0.
    cases = 0
    for length in (7, 14, 28, 56):
        u, q, axes, direction = operands(length, device)
        for bf16 in (False, True):
            for active in (False, True):
                mu = u.new_tensor((.35, -.4) if active else (0., 0.))
                lam = u.new_tensor((.45, -.5) if active else (0., 0.))
                fields = (u.bfloat16(), q.bfloat16()) if bf16 else (u, q)
                inputs = tuple(t.detach().requires_grad_() for t in (*fields, axes, direction, mu, lam))
                expected_inputs = tuple(t.detach().double().requires_grad_() for t in inputs)
                for crop in (False, True):
                    for unified in (False, True):
                        w, a, coeff, d, m, l = inputs
                        wd, ad, coeffd, dd, md, ld = expected_inputs
                        cap = (math.log(.995) - torch.view_as_complex(coeff)[:, :, 0].abs().amax((1, 2)).log()).clamp_min(0.)
                        capd = (math.log(.995) - torch.view_as_complex(coeffd)[:, :, 0].abs().amax((1, 2)).log()).clamp_min(0.)
                        f = v7.frame(d.movedim(1, 3), cap, m, l).movedim(3, 1).contiguous()
                        fd = oracle_frame(dd, capd, md, ld)
                        frame_error = (f.double() - fd).abs().max().item()
                        if frame_error > 1e-6:
                            raise RuntimeError(f"Closed-form matrix error {frame_error}")
                        # The tile receives FP32 frame entries. Use that same boundary
                        # in the high-precision recurrence and retain its exact exp VJP.
                        boundary = fd + (f.detach().double() - fd).detach()
                        expected = tile.reference(wd, ad, boundary, coeffd, unified, crop)
                        actual = tile.tile(w, a, f, coeff, unified, crop)
                        cotangent = (.0005 * torch.sin(torch.arange(actual.numel(), device=device))).reshape(actual.shape).to(actual.dtype)
                        grads = torch.autograd.grad(actual, inputs, cotangent)
                        wanted_grads = torch.autograd.grad(expected, expected_inputs, cotangent.double())
                        ulp = 0
                        if bf16:
                            packed = torch.view_as_real(tile.first_storage(torch.view_as_complex(expected), torch.float64))
                            notable = (actual.double() - packed).abs() > 1e-7
                            codes = (actual.view(torch.int16).int() - packed.bfloat16().view(torch.int16).int()).abs()
                            ulp = int(torch.where(notable, codes, 0).max())
                            if ulp > 1:
                                raise RuntimeError(f"BF16 output exceeds one RNE unit at length={length}: {ulp}")
                            # Measure continuous forward error before output storage.
                            actual = tile.tile(w.float(), a.float(), f, coeff, unified, crop)
                            wanted_grads = tuple(b.bfloat16().double() if a.dtype == torch.bfloat16 else b
                                                 for a, b in zip(grads, wanted_grads, strict=True))
                        forward = (actual.double() - expected).abs().max().item()
                        by_input = [(observed.double() - wanted).abs().max().item()
                                    for observed, wanted in zip(grads, wanted_grads, strict=True)]
                        adjoint = max(by_input)
                        row = dict(length=length, crop=crop, unified=unified, active=active, bf16=bf16,
                                   forward=forward, adjoint=adjoint, output_ulp=ulp, frame_error=frame_error, by_input=by_input)
                        report(row)
                        if max(forward, adjoint) > 1e-5:
                            raise RuntimeError(f"Direct-RNE parity exceeded 1e-5: {row}")
                        worst_forward = max(worst_forward, forward)
                        worst_adjoint = max(worst_adjoint, adjoint)
                        cases += 1
    return dict(cases=cases, worst_forward=worst_forward, worst_adjoint=worst_adjoint)


def verify_query():
    rng = torch.Generator().manual_seed(543)
    for dtype in (torch.float32, torch.float64):
        q = torch.randn(1024, 2, 2, dtype=dtype, generator=rng)
        q[:3] *= torch.tensor((0., 1e-15, 1e15), dtype=dtype)[:, None, None]
        r = query_frame(torch.complex(*normalize_query(q.unbind(-1), True)))
        identity = torch.eye(2, dtype=r.dtype)
        x = torch.complex(q[..., 0], q[..., 1]).reshape(-1, 2)[3:]
        matrix = x[..., None] * x[..., None, :].conj() + torch.tensor([[1, 2], [3, 4]])
        transformed = r[3:].mH @ matrix @ r[3:]
        unity = (r.mH @ r - identity).abs().max().item()
        determinant = (r.det() - 1).abs().max().item()
        energy = matrix.abs().square().sum((-1, -2))
        error = (transformed.abs().square().sum((-1, -2)) - energy).abs()
        frobenius = (error / energy).max().item()
        assert torch.equal(r[0], identity) and torch.equal(r[1], identity)
        assert max(unity, determinant, frobenius) <= (2e-6 if dtype == torch.float32 else 5e-15)
        report(dict(dtype=str(dtype), unity=unity, determinant=determinant, frobenius_relative=frobenius))


def verify_models():
    import recipe

    rng = torch.Generator().manual_seed(501)
    x = torch.randn(2, 3, 224, 224, generator=rng).contiguous(memory_format=torch.channels_last)
    for variant in v7.VARIANTS:
        torch._dynamo.reset()
        counters.clear()
        model = recipe.build(variant, "cpu").train()
        counts = [sum(p.numel() for p in current.parameters())
                  for current in (model, recipe.build(variant, "cpu", classes=1000))]
        heads = [block.mu_raw.numel() for _, block, _, _ in v7.blocks(model)]
        assert heads == [16, 16] + [32] * 12
        scalars = [p for n, p in model.named_parameters() if n.endswith((".mu_raw", ".lam"))]
        assert len(scalars) == 28 and sum(p.numel() for p in scalars) == 832
        assert all(not p.detach().count_nonzero() for p in scalars)
        assert counts == [2132932, 2594632], counts
        report(dict(variant=variant, classes_100=counts[0], classes_1000=counts[1], heads=heads))
        compiled = torch.compile(model, backend="eager", fullgraph=True, dynamic=False)
        optimizer = recipe.build_optimizer(model)
        for step in (1, 2):
            optimizer.zero_grad(set_to_none=True)
            logits = compiled(x)[0]
            loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(x)))
            loss.backward()
            invalid = [n for n, p in model.named_parameters() if p.requires_grad
                       and (p.grad is None or not p.grad.isfinite().all())]
            zero = [n for n, p in model.named_parameters() if p.requires_grad
                    and p.grad is not None and not p.grad.count_nonzero()]
            zero_scalars = sum(int((p.grad == 0).sum()) for p in scalars if p.grad is not None)
            breaks = sum(counters["graph_break"].values())
            report(dict(variant=variant, backward=step, invalid=invalid, zero_tensors=zero,
                        zero_scalars=zero_scalars, graph_breaks=breaks, loss=float(loss.detach())))
            assert not invalid and not breaks and (step == 1 or (not zero and not zero_scalars))
            optimizer.step()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gate", choices=("numeric", "model", "query"))
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    if args.gate == "numeric":
        report(verify(torch.device(args.device)))
    elif args.gate == "query":
        verify_query()
    else:
        verify_models()
