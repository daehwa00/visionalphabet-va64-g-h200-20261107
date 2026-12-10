"""Four-coordinate Hermitian wavefront and fused relational observation."""
import ctypes
from functools import lru_cache
import os
from types import MethodType

import torch
from torch import Tensor

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from lorentz import LorentzWrite, add_dephase, generators, source_entries, zoh
from v8_backbone import install as install_scalar

VARIANT = "V8.3-N2Late-Pass3"
CAP10 = VARIANT + "-Cap10"
EPSILON = 1e-6


@lru_cache(maxsize=1)
def _entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V83_LIBRARY"])
    entry = library.alphabet_v83
    entry.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*4 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _launch(site, poles, controls, bf16, *outputs):
    batch, size, _, heads, _, _ = site.shape
    with torch.cuda.device(site.device):
        stream = torch.cuda.current_stream(site.device).cuda_stream
        tensors = [v.contiguous() if v is not None else None for v in (site, poles, controls, *outputs)]
        status = _entry()(*(v.data_ptr() if v is not None else None for v in tensors),
                          batch, size, heads, bf16, stream)
    if status:
        raise RuntimeError(f"Hermitian wavefront CUDA returned status {status}")


def _output(site, bf16):
    return site.new_empty((4, *site.shape[:3], 4, 2*site.shape[3]),
                          dtype=torch.bfloat16 if bf16 else torch.float32)


@torch.library.custom_op("alphabet_v83::scan", mutates_args=(), device_types="cuda")
def scan(site: Tensor, poles: Tensor, controls: Tensor, bf16: bool = False) -> Tensor:
    out = _output(site, bf16)
    _launch(site, poles, controls, bf16, out, None, None, None, None)
    return out


@scan.register_fake
def _scan_fake(site, poles, controls, bf16=False):
    return _output(site, bf16)


@torch.library.custom_op("alphabet_v83::scan_adjoint", mutates_args=(), device_types="cuda")
def _adjoint(site: Tensor, poles: Tensor, controls: Tensor, upstream: Tensor, bf16: bool) -> tuple[Tensor, Tensor, Tensor]:
    _gs, _gp, _gc = _adjoint_buffers(site, poles, controls, upstream, bf16)
    _launch(site, poles, controls, bf16, None, upstream, _gs.zero_(), _gp, _gc)
    return _gs, _gp, _gc


@_adjoint.register_fake
def _adjoint_buffers(site, poles, controls, upstream, bf16):
    batch, _, _, heads, _, _ = site.shape
    return (torch.empty_like(site, memory_format=torch.contiguous_format),
            poles.new_empty((batch, *poles.shape)),
            controls.new_empty((batch, heads, 4, 4)))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3])
    ctx.bf16 = inputs[3]


def _backward(ctx, upstream):
    site, poles, controls = ctx.saved_tensors
    gs, gp, gc = _adjoint(site, poles, controls, upstream, ctx.bf16)
    return gs, gp.sum(0), gc.sum((0, 2)), None


scan.register_autograd(_backward, setup_context=_save)


def _mul(x, y):
    a, b, r, i = x.unbind(-1)
    e, f, s, t = y.unbind(-1)
    return torch.stack((a*e, b*f, r*s-i*t, r*t+i*s), -1)


def _bloch(m):
    a, b, r, i = m.unbind(-1)
    return torch.stack((2*r, -2*i, a-b, torch.zeros_like(a)), -1)


def _frobenius_squared(m):
    return m.square().sum(-1, keepdim=True) + m[..., 2:].square().sum(-1, keepdim=True)


def _write(prior, source, query, controls):
    b, d, tau, _ = controls.unbind(-1)
    p = _bloch(prior)
    overlap = (p * query).sum(-1) * torch.rsqrt(p.square().sum(-1) + EPSILON**2)
    memory = prior * torch.rsqrt(_frobenius_squared(prior) + EPSILON**2)
    return source*(1+b*overlap)[..., None] + memory*(d*tau*overlap)[..., None]


def _cpu_states(site, poles, controls, measure=None):
    size = site.shape[1]
    axis = torch.arange(size, device=site.device)
    zero = torch.zeros_like(site[:, 0, :, :, 0])
    for q in SCAN_TO_PAULI:
        dims = tuple(x for bit, x in ((1, 2), (2, 1)) if q & bit)
        samples = site.flip(dims)
        ax, ay, weight = poles[:, q].unbind(-2)
        xy = _mul(ax, ay)
        prev = older = zero
        rows = []
        for k in range(2*size-1):
            col = k-axis
            live = (col >= 0) & (col < size)
            top = torch.cat((zero[:, :1], prev[:, :-1]), 1)
            corner = torch.cat((zero[:, :1], older[:, :-1]), 1)
            prior = _mul(ax, prev) + _mul(ay, top) - _mul(xy, corner)
            source, _, query = samples[:, axis, col.clamp(0, size-1)].unbind(-2)
            write = _write(prior, source, query, controls)
            state = torch.where(live[None, :, None, None], prior + _mul(weight, write), zero)
            if measure is not None:
                measure(q, prior[:, live], (write-source)[:, live])
            rows.append(state)
            prev, older = state, prev
        yield torch.stack(rows, 1)[:, axis[:, None]+axis[None, :], axis[:, None]].flip(dims)


def _matrix(coords):
    a, b, r, i = coords.unbind(-1)
    ab = torch.complex(r, i)
    return torch.stack((a, ab, ab.conj(), b), -1).unflatten(-1, (2, 2))


def reference(site, poles, controls, measure=None):
    u, spin, _ = site.unbind(-2)
    query = torch.complex(spin[..., ::2], spin[..., 1::2])
    anchored = _matrix(u)
    paths = []
    for coords in _cpu_states(site, poles, controls, measure):
        a, b, _, _ = coords.unbind(-1)
        response = ((2*_matrix(coords)-anchored) @ query.unsqueeze(-1)).squeeze(-1)
        paths.append(torch.stack(((a+b)*.5, *response.unbind(-1), (a-b)*.5)))
    grouped = torch.stack(paths, -2)
    return torch.cat((grouped.real, grouped.imag), -1)


def encode(drive, gain, axis, controls, *, physical=False):
    (real, imag), _, (qr, qi) = source_entries(drive, gain, axis)
    a, b, r, _ = real.unbind(-1)
    i = imag[..., 2]
    if physical:
        a, b = a+.5, b+.5
    u = torch.stack((a, b, r, i), -1)
    z = torch.stack((qr, qi), -1).flatten(-2)
    cost = z.square().sum(-1, keepdim=True)
    spin = z * torch.rsqrt(1+cost)
    ar, ai, br, bi = z.unbind(-1)
    x = 2*(ar*br+ai*bi)
    y = 2*(ar*bi-ai*br)
    t = ar.square()+ai.square()-br.square()-bi.square()
    cos, sin = controls[..., 2].cos(), controls[..., 2].sin()
    norm = cost.squeeze(-1)
    active = norm > 1e-20
    safe = torch.where(active, norm, 1.)
    query = torch.stack(((x*cos-y*sin)/safe, (x*sin+y*cos)/safe,
                         torch.where(active, t/safe, 1.), torch.zeros_like(t)), -1)
    return torch.stack((u, spin, query), -2)


def packed_poles(scan_module):
    def pack(axis):
        ar, ai, wr, wi = zoh(*axis[:2])
        return (torch.stack((ar[:, 0], ar[:, 1], ar[:, 2], ai[:, 2]), -1),
                torch.stack((wr[:, 0], wr[:, 1], wr[:, 2], wi[:, 2]), -1))

    (ax, wx), (ay, wy) = map(pack, generators(scan_module, early=False, carrier_free=True))
    conj = ax.new_tensor((1, 1, 1, -1))
    return torch.stack(tuple(torch.stack((ax*sx, ay*sy, _mul(wx*sx, wy*sy)), -2)
                             for sx, sy in ((1, 1), (conj, 1), (1, conj), (conj, conj))), 1)


def wavefront_inputs(block, drive, gain, axis, *, physical=False):
    poles = packed_poles(block.pole_scan)
    control = block.v8_controls(drive, poles, 1)
    site = encode(drive, gain, axis, control, physical=physical)
    b, d, _, tau = control.unbind(-1)
    return site, poles, torch.stack((b, d, tau, torch.zeros_like(tau)), -1)


def late_forward(block, source):
    drive = block.reader(source)
    inputs = wavefront_inputs(block, drive, *block.write_adapter(source))
    if drive.is_cuda:
        paths = scan(*inputs, drive.dtype == torch.bfloat16)
    else:
        paths = reference(*inputs)
    collapsed = block.path_collapse.collapse_grouped(paths.to(dtype=drive.dtype))
    memory = block.memory_projection(collapsed.to(drive.dtype))
    return block.post_fusion.forward_residual_packed(source, memory)


def install(model, variant=VARIANT):
    from architecture import early_blocks, late_blocks

    install_scalar(model, "V8.2-Feedback")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        for _, block in late_blocks(model):
            block.write_adapter = LorentzWrite(block.reader.input_channels)
            add_dephase(block.pole_scan)
            scan_module = block.pole_scan
            for name in ("phase_x", "phase_y"):
                previous = getattr(scan_module, name)
                delattr(scan_module, name)
                scan_module.register_buffer(name, torch.zeros_like(previous), persistent=False)
            block._forward_packed = MethodType(late_forward, block)
    if variant == CAP10:
        for block in [block for _, block, *_ in early_blocks(model)] + [block for _, block in late_blocks(model)]:
            block.v8_controls.b_max, block.v8_controls.d_max = 1.0, 0.5
    model.suite_variant = variant
    return model
