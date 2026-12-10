"""Verification of the standalone scalar recurrence on physical GPU 0."""

import math
import json

import torch

from v8_wavefront import wavefront


def dense(u_cartesian, poles_cartesian, control, mode, crop):
    u = torch.view_as_complex(u_cartesian)
    poles = torch.view_as_complex(poles_cartesian)
    b, d, angle, tau = control.unbind(-1)
    size = u.shape[1]
    axis = torch.arange(size, device=u.device)
    directions = []
    for q in range(4):
        dims = tuple(dim for bit, dim in ((1, 2), (2, 1)) if q & bit)
        source = u.flip(dims)
        px, py, w = poles[:, q].unbind(-1)
        output_rows = [[] for _ in range(size)]
        zeros = torch.zeros_like(source[:, 0, 0])
        for y in range(size):
            for x in range(size):
                p = (px * (output_rows[y][x - 1] if x else zeros)
                     + py * (output_rows[y - 1][x] if y else zeros)
                     - px * py * (output_rows[y - 1][x - 1] if x and y else zeros))
                drive = source[:, y, x]
                if mode:
                    memory = p / torch.sqrt(tau.square() + p.real.square() + p.imag.square())
                    basis = torch.polar(torch.ones_like(angle), angle) * drive
                    basis = basis / torch.sqrt(1 + drive.real.square() + drive.imag.square())
                    overlap = (basis.conj() * memory).real
                    write = (1 + b * overlap) * drive
                    if mode == 2:
                        write = write + d * overlap * tau * memory
                else:
                    write = drive
                output_rows[y].append(p + w * write)
        plane = torch.stack([torch.stack(row, dim=1) for row in output_rows], dim=1)
        if crop:
            plane = plane.index_select(1, axis[1::2]).index_select(2, axis[1::2])
        directions.append(plane.flip(dims))
    return torch.view_as_real(torch.stack(directions, dim=-1))


def product(u_cartesian, pole_cartesian, crop):
    source = torch.view_as_complex(u_cartesian)
    poles = torch.view_as_complex(pole_cartesian)
    size = source.shape[1]
    axis = torch.arange(size, device=source.device)
    distance = (axis[:, None] - axis[None, :])[:, :, None]
    directions = []
    for q in range(4):
        dims = tuple(dim for bit, dim in ((1, 2), (2, 1)) if q & bit)
        px, py, w = poles[:, q].unbind(-1)
        horizontal = (px ** distance.clamp_min(0)).masked_fill(distance < 0, 0)
        vertical = (py ** distance.clamp_min(0)).masked_fill(distance < 0, 0)
        base = torch.einsum("xih,byih->byxh", horizontal, source.flip(dims) * w)
        state = torch.einsum("yjh,bjxh->byxh", vertical, base)
        if crop:
            state = state[:, 1::2, 1::2]
        directions.append(state.flip(dims))
    return torch.view_as_real(torch.stack(directions, dim=-1))


def make_case(size, dtype, device, radius=0.69):
    u = torch.randn(1, size, size, 2, 2, device=device, dtype=dtype) * 0.36
    p = torch.randn(2, 4, 3, 2, device=device, dtype=dtype) * 0.18
    norm = p[..., :2, :].norm(dim=-1, keepdim=True)
    p[..., :2, :] *= radius / norm
    c = torch.tensor([[0.05, 0.04, 0.2, 0.8], [-0.03, -0.02, -0.1, 1.1]],
                     device=device, dtype=dtype)
    return u, p, c


def compare(size, crop, mode, active):
    # Keep the independent dense graph on CPU. Small first-order nodes would
    # otherwise queue many scalar launches on the device under test.
    u, p, c = make_case(size, torch.float64, "cpu")
    if not active:
        c[:, :3].zero_()
        c[:, 3].fill_(1)
    cpu = tuple(value.requires_grad_() for value in (u, p, c))
    gpu = tuple(value.detach().cuda().requires_grad_() for value in cpu)
    expected = product(*cpu[:2], crop) if mode == 0 else dense(*cpu, mode, crop)
    actual = wavefront(*gpu, mode, crop)
    gradient = (torch.randn_like(expected) / math.sqrt(size)).contiguous()
    ref_grad = torch.autograd.grad(expected, cpu, gradient, allow_unused=True)
    gpu_grad = torch.autograd.grad(actual, gpu, gradient.cuda())
    err = (actual.cpu() - expected).abs().max().item()
    adj = [((actual_grad.cpu() - ref).abs().max().item() if ref is not None
            else actual_grad.abs().max().item()) for actual_grad, ref in zip(gpu_grad, ref_grad)]
    print("parity", size, crop, mode, active, err, *adj, flush=True)
    if max([err, *adj]) > 1e-5:
        raise RuntimeError("FP64 reference error exceeded 1e-5")


def stability_and_compression():
    n = 56
    u, p, c = make_case(n, torch.float32, "cuda", 0.95)
    u = u * (2 / u.norm(dim=-1, keepdim=True).clamp_min(2))
    p[..., :2, :].zero_()
    p[..., :2, 0].fill_(0.95)
    p[..., 2, :].zero_()
    p[..., 2, 0].fill_(1)
    gain = ((1 - 0.95 ** n) / (1 - 0.95)) ** 2
    h = gain - 1
    c[:, 0].fill_(0.99 * 0.25 * 0.25 / (2 * h))
    c[:, 1].fill_(0.99 * 0.125 / h)
    c[:, 3].fill_(0.251)
    base = tuple(value.requires_grad_() for value in (u, p, c))
    measurements = []
    for compressed in (False, True):
        y = wavefront(*base, 2, False, compressed)
        grads = torch.autograd.grad(y, base, torch.ones_like(y) / y.numel())
        measure = dict(compressed=compressed, state_max=y.abs().max().item(),
                       grad_norms=[g.norm().item() for g in grads],
                       grad_max=[g.abs().max().item() for g in grads],
                       finite=all(v.isfinite().all().item() for v in (y, *grads)))
        print("stability", json.dumps(measure), flush=True)
        if not measure["finite"]:
            raise RuntimeError("finite gate failed")
        measurements.append(grads)
    print("compressed_adj_max_abs", [
        (a - b).abs().max().item() for a, b in zip(*measurements)
    ], flush=True)


def compile_audit():
    def run(u, poles, controls):
        b, d, angle, raw_tau = controls.unbind(-1)
        effective = torch.stack((0.001 * b.tanh(), 0.001 * d.tanh(), angle,
                                 0.25 + torch.nn.functional.softplus(raw_tau)), -1)
        return wavefront(u, poles, effective, 2, True).square().mean()

    u, p, c = make_case(14, torch.float32, "cuda")
    c[:, :3].zero_()
    c[:, 3].fill_(math.log(math.expm1(0.75)))
    u, p, c = (v.requires_grad_() for v in (u, p, c))
    compiled = torch.compile(run, fullgraph=True)
    audit = torch._dynamo.explain(run)(u, p, c)
    grad_first, = torch.autograd.grad(compiled(u, p, c), c)
    with torch.no_grad():
        c.sub_(0.5 * grad_first)
    grad_second, = torch.autograd.grad(compiled(u, p, c), c)
    print("standalone_compile", audit.graph_count, audit.graph_break_count,
          grad_first.tolist(), grad_second.tolist(), flush=True)
    assert audit.graph_break_count == 0
    assert grad_second.isfinite().all() and (grad_second != 0).all()


if __name__ == "__main__":
    torch.manual_seed(17)
    torch.set_num_threads(1)
    print("device", torch.cuda.get_device_name(), flush=True)
    for size in (7, 14, 28, 56):
        for crop in (False, True):
            compare(size, crop, 0, False)
            for mode in (1, 2):
                for active in (False, True):
                    compare(size, crop, mode, active)
    stability_and_compression()
    compile_audit()
