"""Single-CTA product scan dispatch and independently differentiated oracle."""

import ctypes as ct
from functools import cache
import os
from pathlib import Path

import torch
from torch import Tensor
from torch.func import vjp
from torch.library import custom_op

from alphabet.cuda_nvrtc import _CudaModule, _ensure_context
from alphabet.fused_stem_ops import _compile_source
from v63_tile import as_complex, first_storage, normalize_query, query_frame


def reference(u, q, frames, axes, unified, crop, *, storage=True, audit=False):
    write, frame, coeff = map(as_complex, (u, frames, axes))
    poles, weights = coeff.unbind(2)
    q = torch.complex(*normalize_query(q.unbind(-1), unified))

    def scan(source, axis, reverse):
        dim = 3 if axis == 0 else 2
        p, w = (t[:, axis, None] for t in (poles, weights))
        if reverse:
            p, w = p.conj(), w.conj()
        state = torch.zeros_like(source.select(dim, 0))
        output = []
        for f, x in zip(frame.unbind(dim)[::(-1 if reverse else 1)],
                        source.unbind(dim)[::(-1 if reverse else 1)], strict=True):
            state = p * ((f @ state) @ f.mH) + w * x
            output.append(state)
        return torch.stack(output[::-1] if reverse else output, dim)

    first = tuple(scan(write, 0, bool(x)) for x in range(2))
    if storage:
        first = tuple(first_storage(t, write.real.dtype) for t in first)
    if audit:
        return first

    output = []
    for x, source in enumerate(first):
        for y in range(2):
            state = scan(source, 1, bool(y))
            delta = 2 * state - write
            if unified:
                r = query_frame(q)
                o = r.mH @ delta @ r
                lanes = ((o[..., 0, 0] + o[..., 1, 1]) * .5,
                         (o[..., 1, 0] + o[..., 0, 1]) * .5,
                         (o[..., 1, 0] - o[..., 0, 1]) * (-.5j),
                         (o[..., 0, 0] - o[..., 1, 1]) * .5)
            else:
                a, b = (delta @ q[..., None]).squeeze(-1).unbind(-1)
                lanes = ((state[..., 0, 0] + state[..., 1, 1]) * .5, a, b,
                         (state[..., 0, 0] - state[..., 1, 1]) * .5)
            observed = torch.stack(lanes, -1)
            if crop:
                end = 2 * (u.size(2) // 2)
                observed = observed[:, :, 1-y:end:2, 1-x:end:2]
            output.append(observed)
    return torch.view_as_real(torch.stack(output, -2)).contiguous()


def geometry(length, backward):
    if not backward:
        return (2 * length + 31) // 32 * 32, 2 * length**2 * 16
    span = min(length, 8)
    sections = (length + span - 1) // span
    return (length + 31) // 32 * 32, (
        length**2 * 48 + length * (span + sections - 1) * 32 + length * 64
    )


@cache
def module(device):
    folder = Path(__file__).parent
    source = "\n".join(((folder / "v60_compact_forward.h").read_text(),
                        (folder / "v63_tile.h").read_text().split("\n", 2)[2],
                        (folder / "v7_allstage.cu").read_text().split("\n", 1)[1]))
    return _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source, fmad=False), device)


@cache
def host_module(path):
    return ct.CDLL(path)


def launch(args, outputs, unified, crop, grad=None):
    u = args[0]
    batch, heads, length = u.shape[:3]
    name = f"v7_allstage_{'forward' if grad is None else 'backward'}_{length}"
    choices = tuple(ct.c_int(v) for v in (batch, heads, u.dtype == torch.bfloat16, unified, crop))
    live = tuple(t.contiguous() for t in args)
    destinations = outputs if grad is None else (grad.contiguous(), *outputs)
    operands = tuple(ct.c_void_p(t.data_ptr()) for t in live) + choices + tuple(
        ct.c_void_p(t.data_ptr()) for t in destinations)
    if not u.is_cuda:
        getattr(host_module(os.environ["V7_HOST_TILE"]), name)(*operands)
        return
    device = u.get_device()
    threads, shared = geometry(length, grad is not None)
    with torch.cuda.device(device):
        loaded = module(device)
        _ensure_context(loaded.driver, device)
        if name not in loaded.functions:
            loaded.load_function(name, shared)
        loaded.launch(name, (batch * heads, 1, 1), (threads, 1, 1), shared,
                      torch.cuda.current_stream(device).cuda_stream, list(operands))


@custom_op("alphabet::v7_allstage_tile", mutates_args=(), device_types=("cpu", "cuda"))
def tile(u: Tensor, q: Tensor, frames: Tensor, axes: Tensor, unified: bool, crop: bool) -> Tensor:
    inputs = (u, q, frames, axes)
    if not u.is_cuda and (u.dtype == torch.float64 or not os.getenv("V7_HOST_TILE")):
        return reference(*inputs, unified, crop)
    output = fake(*inputs, unified, crop)
    launch(inputs, (output,), unified, crop)
    return output


@tile.register_fake
def fake(u, q, frames, axes, unified, crop):
    batch, heads, length = u.shape[:3]
    side = length // 2 if crop else length
    return u.new_empty((batch, heads, side, side, 4, 4, 2))


@custom_op("alphabet::v7_allstage_tile_backward", mutates_args=(), device_types=("cpu", "cuda"))
def backward(u: Tensor, q: Tensor, frames: Tensor, axes: Tensor, grad: Tensor, unified: bool,
             crop: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    inputs = (u, q, frames, axes)
    if not u.is_cuda and (u.dtype == torch.float64 or not os.getenv("V7_HOST_TILE")):
        _, pullback = vjp(lambda *x: reference(*x, unified, crop), *inputs)
        return tuple(t.contiguous() for t in pullback(grad))
    per_site = tuple(t.new_empty(t.shape, dtype=torch.float32) for t in inputs[:3])
    partials = axes.new_empty((u.shape[0], *axes.shape))
    launch(inputs, (*per_site, partials), unified, crop, grad=grad)
    return (*(dx.to(x.dtype) for dx, x in zip(per_site, inputs[:3], strict=True)), partials.sum(0))


@backward.register_fake
def fake_backward(u, q, frames, axes, grad, unified, crop):
    return tuple(t.new_empty(t.shape) for t in (u, q, frames, axes))


def save(ctx, inputs, output):
    *tensors, ctx.unified, ctx.crop = inputs
    ctx.save_for_backward(*tensors)


def differentiate(ctx, grad):
    return (*backward(*ctx.saved_tensors, grad, ctx.unified, ctx.crop), None, None)


tile.register_autograd(differentiate, setup_context=save)
