"""Late CTA dispatch and independent dense reference for the two-pass transport."""

import ctypes as ct
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.func import vjp
from torch.library import custom_op

from alphabet.cuda_nvrtc import _CudaModule, _ensure_context
from alphabet.fused_stem_ops import _compile_source

DIAGONAL, INPUT, MEMORY, STATIC_MEMORY, STATIC_TORQUE, TORQUE, STATIC_NO_TORQUE, NO_TORQUE = range(8)


def as_complex(x):
    return torch.view_as_complex(x.reshape(*x.shape[:-2], 2, 2, 2).contiguous())


def pauli(v):
    x, y, z = v.unbind(-1)
    d = torch.complex(z, torch.zeros_like(z))
    return torch.stack((d, torch.complex(x, -y), torch.complex(x, y), -d), -1).unflatten(-1, (2, 2))


def cpu_memory_frame(source, features, packed):
    r11, r22 = source[..., 0, 0].real, source[..., 1, 1].real
    a, b = source[..., 0, 1], source[..., 1, 0]
    v = torch.stack((a.real + b.real, b.imag - a.imag, r11 - r22), -1)
    s = v * torch.rsqrt(1 + v.square().sum(-1, keepdim=True))
    h = features[..., 1:]
    torque = torch.linalg.cross(h, s, dim=-1)
    trace = r11 + r22
    x = torch.cat((features, (h * s).sum(-1, keepdim=True),
                   (trace * torch.rsqrt(1 + trace.square())).unsqueeze(-1)), -1)
    w = packed[..., :21].unflatten(-1, (3, 7))[:, None]
    raw = (x.unsqueeze(-2) * w[..., :6]).sum(-1) + w[..., 6]
    boost, rotation, spin = raw.unbind(-1)
    xi = packed[:, None, 21] * boost.tanh()
    rotation = torch.pi * (rotation / torch.pi).tanh()
    spin = torch.pi * (spin / torch.pi).tanh()
    generator = pauli(.5 * xi.unsqueeze(-1) * h) - .5j * pauli(
        rotation.unsqueeze(-1) * h + spin.unsqueeze(-1) * torque)
    return torch.linalg.matrix_exp(generator)


def query_frame(q):
    a, b = q.unbind(-1)
    return torch.stack((a, -b.conj(), b, a.conj()), -1).unflatten(-1, (2, 2))


def normalize_query(query, unified):
    real, imag = query
    if unified:
        # Scale first so large finite coordinates cannot overflow the squared norm.
        maximum = torch.maximum(real.abs().amax(-1, keepdim=True), imag.abs().amax(-1, keepdim=True))
        scale = maximum.clamp_min(1e-12)
        r, i = real / scale, imag / scale
        norm2 = (r.square() + i.square()).sum(-1, keepdim=True)
        valid = norm2 >= (1e-12 / scale).square()
        inv = torch.rsqrt(torch.where(valid, norm2, 1.))
        identity = torch.stack((torch.ones_like(r[..., 0]), torch.zeros_like(r[..., 0])), -1)
        return torch.where(valid, r * inv, identity), torch.where(valid, i * inv, 0.)
    inv = torch.rsqrt(1 + (real.square() + imag.square()).sum(-1, keepdim=True))
    return real * inv, imag * inv


def first_storage(state, dtype):
    """Match direct FP64-to-BF16 RNE at the streamed checkpoint boundary."""
    source = torch.view_as_real(state)
    # PyTorch's FP64 cast can round through FP32. Choose the correct side
    # only when that first rounding lands exactly on a BF16 midpoint.
    fp64 = source.detach()
    fp32 = fp64.float()
    midpoint = (fp32.view(torch.int32) & 0xffff) == 0x8000
    direction = torch.where(fp64 > fp32, float("inf"), -float("inf"))
    neighbor = torch.nextafter(fp32, direction)
    rounded = torch.where(midpoint & (fp64 != fp32), neighbor, fp32).bfloat16()
    # Checkpoint rounding is forward-only. The Pass-1 adjoint receives its
    # cotangent at the recurrence compute precision.
    compute = source.to(dtype)
    corrected = compute + (rounded.to(dtype) - compute).detach()
    return torch.view_as_complex(corrected)


def reference(u, q, frames, basis, axes, features, memory, mode, first_axis, unified, *, round_first=False):
    """Dense complex sequential scan. All operands are head-major."""
    write = as_complex(u)
    static_first = mode in (STATIC_MEMORY, STATIC_TORQUE, STATIC_NO_TORQUE)
    frame = None if static_first else as_complex(frames)
    pole, weight = as_complex(axes).unbind(2)
    frame_basis = as_complex(basis) if mode == DIAGONAL else None
    if frame_basis is not None:
        frame_basis = frame_basis[:, None, None]
        write = frame_basis.mH @ write @ frame_basis
    if mode in (STATIC_TORQUE, TORQUE):
        memory = torch.cat((torch.zeros_like(memory[:, :20]), memory[:, 20:21],
                            torch.zeros_like(memory[:, 21:])), -1)
    elif mode in (STATIC_NO_TORQUE, NO_TORQUE):
        memory = torch.cat((memory[:, :14], torch.zeros_like(memory[:, 14:21]), memory[:, 21:]), -1)
    q = torch.view_as_complex(q.contiguous())

    def run(source, axis, reverse, memory_pass):
        dim = 3 if axis == 0 else 2
        p, w = (v[:, axis, None] for v in (pole, weight))
        if round_first and not memory_pass:
            p, w, source = (t.to(torch.complex128) for t in (p, w, source))
        if reverse:
            p, w = p.conj(), w.conj()
        order = range(source.size(dim) - 1, -1, -1) if reverse else range(source.size(dim))
        state = torch.zeros_like(source.select(dim, 0))
        static = static_first and not memory_pass
        mats = None if (memory_pass or static) else frame.select(-3, axis).unbind(dim)
        result = []
        for i in order:
            if static:
                state = p * state + w * source.select(dim, i)
                result.append(state)
                continue
            f = cpu_memory_frame(source.select(dim, i), features.select(dim, i), memory) if memory_pass else mats[i]
            if mode == DIAGONAL:
                state = (p * (f.conj() if reverse else f)) * state + w * source.select(dim, i)
            else:
                f = f.mH if reverse else f
                state = (f @ (p * state)) @ f.mH + w * source.select(dim, i)
            result.append(state)
        return torch.stack(result[::-1] if reverse else result, dim)

    first = tuple(run(write, first_axis, reverse, False) for reverse in (False, True))
    if round_first:
        first = tuple(first_storage(t, u.dtype) for t in first)
    if first_axis == 0:
        states = tuple(run(s, 1, reverse, mode >= MEMORY) for s in first for reverse in (False, True))
    else:
        states = tuple(run(s, 0, reverse, mode >= MEMORY) for reverse in (False, True) for s in first)
    s = torch.stack(states, -3)
    if frame_basis is not None:
        b = frame_basis.unsqueeze(-3)
        s = b @ s @ b.mH
    d = 2 * s - as_complex(u).unsqueeze(-3)
    if unified:
        r = query_frame(q).unsqueeze(-3)
        o = r.mH @ d @ r
        slots = ((o[..., 0, 0] + o[..., 1, 1]) * .5, (o[..., 0, 1] + o[..., 1, 0]) * .5,
                 (o[..., 1, 0] - o[..., 0, 1]) * (-.5j), (o[..., 0, 0] - o[..., 1, 1]) * .5)
    else:
        v = (d @ q[..., None, :, None]).squeeze(-1)
        slots = ((s[..., 0, 0] + s[..., 1, 1]) * .5, *v.unbind(-1),
                 (s[..., 0, 0] - s[..., 1, 1]) * .5)
    return torch.view_as_real(torch.stack(slots, -1)).contiguous()


@cache
def module(device):
    folder = Path(__file__).parent
    source = "\n".join(((folder / "v60_compact_forward.h").read_text(),
                        (folder / "v63_tile.h").read_text().split("\n", 2)[2],
                        (folder / "v63_tile.cu").read_text().split("\n", 1)[1]))
    image = _compile_source(torch.cuda.get_device_capability(device), source, fmad=False)
    return _CudaModule(image, device)


def launch(name, operands, outputs, mode, axis, unified, packed, grad=None):
    u = operands[0]
    batch, heads, length = u.shape[:3]
    device = u.get_device()
    with torch.cuda.device(device):
        loaded = module(device)
        _ensure_context(loaded.driver, device)
        name = f"v63_{name}_{length}_{mode}"
        if name not in loaded.functions:
            loaded.load_function(name, 0)
        stream = torch.cuda.current_stream(device).cuda_stream
        live = tuple(t.contiguous() for t in operands)
        pointers = tuple(ct.c_void_p(t.data_ptr()) for t in live)
        choices = tuple(ct.c_int(v) for v in (heads, axis, unified, packed, batch))
        destination = outputs if grad is None else (grad, *outputs)
        loaded.launch(name, (batch * heads, 1, 1), (32, 1, 1), 0, stream,
                      [*pointers, *choices, *(ct.c_void_p(t.data_ptr()) for t in destination)])


@custom_op("alphabet::v63_late_tile", mutates_args=(), device_types=("cpu", "cuda"))
def tile(u: Tensor, q: Tensor, frames: Tensor, basis: Tensor, axes: Tensor, features: Tensor,
         memory: Tensor, mode: int, axis: int, unified: bool, packed: bool = False) -> Tensor:
    args = u, q, frames, basis, axes, features, memory
    if not u.is_cuda:
        result = reference(*args, mode, axis, unified)
        return pack_grouped(result) if packed else result
    result = fake(u, q, frames, basis, axes, features, memory, mode, axis, unified, packed)
    launch("forward", args, (result,), mode, axis, unified, packed)
    return result


def pack_grouped(result):
    # B, H, Y, X, path, lane, complex -> lane, B, Y, X, path, complex * H
    return result.permute(5, 0, 2, 3, 4, 6, 1).flatten(-2).contiguous().bfloat16()


@tile.register_fake
def fake(u, q, frames, basis, axes, features, memory, mode, axis, unified, packed=False):
    if packed:
        b, h, y, x = u.shape[:4]
        return u.new_empty((4, b, y, x, 4, 2 * h), dtype=torch.bfloat16)
    return u.new_empty((*u.shape[:4], 4, 4, 2))


@custom_op("alphabet::v63_late_tile_backward", mutates_args=(), device_types=("cpu", "cuda"))
def backward(u: Tensor, q: Tensor, frames: Tensor, basis: Tensor, axes: Tensor, features: Tensor,
             memory: Tensor, grad: Tensor, mode: int, axis: int, unified: bool, packed: bool
             ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    args = u, q, frames, basis, axes, features, memory
    if not u.is_cuda:
        def forward(*inputs):
            result = reference(*inputs, mode, axis, unified)
            return pack_grouped(result) if packed else result

        _, pullback = vjp(forward, *args)
        return tuple(t.contiguous() for t in pullback(grad))
    du, dq, df, db, da, dx, dm = fake_backward(*args, grad, mode, axis, unified, packed)
    batch = u.size(0)
    # Each CTA owns its parameter partials. The following ordered reduction
    # has no atomics or competing writes.
    basis_pieces = db.new_empty((batch, *db.shape)) if mode == DIAGONAL else db
    axis_pieces = da.new_empty((batch, *da.shape))
    memory_pieces = dm.new_empty((batch, *dm.shape)) if mode >= MEMORY else dm
    launch("backward", args, (du, dq, df, basis_pieces, axis_pieces, dx, memory_pieces),
           mode, axis, unified, packed, grad.contiguous())
    return (du, dq, df, basis_pieces.sum(0) if mode == DIAGONAL else db, axis_pieces.sum(0),
            dx, memory_pieces.sum(0) if mode >= MEMORY else dm)


@backward.register_fake
def fake_backward(u, q, frames, basis, axes, features, memory, grad, mode, axis, unified, packed):
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format)
                 for t in (u, q, frames, basis, axes, features, memory))


def save(ctx, inputs, output):
    *tensors, ctx.mode, ctx.axis, ctx.unified, ctx.packed = inputs
    ctx.save_for_backward(*tensors)


def differentiate(ctx, grad):
    return (*backward(*ctx.saved_tensors, grad, ctx.mode, ctx.axis, ctx.unified, ctx.packed), None, None, None, None)


tile.register_autograd(differentiate, setup_context=save)
