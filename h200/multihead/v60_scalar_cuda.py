"""Fused directional prefix and adjoint for site-dependent scalar complex poles."""

import torch
from torch import Tensor
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

from alphabet.triton_bidirectional_product_scan import _compose_complex


@triton.jit
def _scan_layout(H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, AXIS: tl.constexpr,
                 REVERSE: tl.constexpr, LENGTH_TILE: tl.constexpr, LANE_TILE: tl.constexpr):
    line = tl.program_id(0)
    if AXIS == 2:
        length = W
        base = line * W * C
        stride = C
    else:
        length = H
        base = (line // W * H * W + line % W) * C
        stride = W * C
    step = tl.arange(0, LENGTH_TILE)[:, None]
    lane = tl.program_id(1) * LANE_TILE + tl.arange(0, LANE_TILE)[None, :]
    position = length - 1 - step if REVERSE else step
    offset = base.to(tl.int64) + position * stride + lane
    active = (step < length) & (lane < C)
    return step, length, stride, offset, active


@triton.jit
def _forward(AR, AI, UR, UI, YR, YI, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
             AXIS: tl.constexpr, REVERSE: tl.constexpr, LENGTH_TILE: tl.constexpr, LANE_TILE: tl.constexpr):
    _, _, _, offset, active = _scan_layout(H, W, C, AXIS, REVERSE, LENGTH_TILE, LANE_TILE)
    ar = tl.load(AR + offset, active, 1.)
    ai = tl.load(AI + offset, active, 0.)
    ur = tl.load(UR + offset, active, 0.)
    ui = tl.load(UI + offset, active, 0.)
    _, _, yr, yi = tl.associative_scan((ar, ai, ur, ui), 0, _compose_complex)
    tl.store(YR + offset, yr, active)
    tl.store(YI + offset, yi, active)


@triton.jit
def _backward(AR, AI, YR, YI, GR, GI, DAR, DAI, DUR, DUI,
              H: tl.constexpr, W: tl.constexpr, C: tl.constexpr, AXIS: tl.constexpr,
              REVERSE: tl.constexpr, LENGTH_TILE: tl.constexpr, LANE_TILE: tl.constexpr):
    step, length, stride, offset, active = _scan_layout(H, W, C, AXIS, REVERSE, LENGTH_TILE, LANE_TILE)
    signed_stride = -stride if REVERSE else stride
    later = active & (step + 1 < length)
    earlier = active & (step > 0)
    ar = tl.load(AR + offset + signed_stride, later, 0.)
    ai = -tl.load(AI + offset + signed_stride, later, 0.)
    gr = tl.load(GR + offset, active, 0.)
    gi = tl.load(GI + offset, active, 0.)
    _, _, dr, di = tl.associative_scan((ar, ai, gr, gi), 0, _compose_complex, reverse=True)
    previous_r = tl.load(YR + offset - signed_stride, earlier, 0.)
    previous_i = tl.load(YI + offset - signed_stride, earlier, 0.)
    tl.store(DAR + offset, dr * previous_r + di * previous_i, active)
    tl.store(DAI + offset, di * previous_r - dr * previous_i, active)
    tl.store(DUR + offset, dr, active)
    tl.store(DUI + offset, di, active)


def _launch(kernel, inputs, outputs, axis, reverse):
    sample = inputs[0]
    b, h, w, heads, entries = sample.shape
    channels = heads * entries
    length = w if axis == 2 else h
    lines = h if axis == 2 else w
    tile = 16
    wrap_triton(kernel)[(b * lines, triton.cdiv(channels, tile))](
        *inputs, *outputs, h, w, channels, axis, reverse, triton.next_power_of_2(length), tile,
        num_warps=4, enable_fp_fusion=False,
    )


@triton_op("alphabet::v60_scalar_affine", mutates_args={})
def scalar_affine(ar: Tensor, ai: Tensor, ur: Tensor, ui: Tensor, axis: int, reverse: bool) -> tuple[Tensor, Tensor]:
    outputs = tuple(torch.empty_like(ur, memory_format=torch.contiguous_format) for _ in range(2))
    _launch(_forward, (ar, ai, ur, ui), outputs, axis, reverse)
    return outputs


@triton_op("alphabet::v60_scalar_affine_backward", mutates_args={})
def scalar_affine_backward(ar: Tensor, ai: Tensor, yr: Tensor, yi: Tensor, dr: Tensor, di: Tensor,
                           axis: int, reverse: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    outputs = tuple(torch.empty_like(yr, memory_format=torch.contiguous_format) for _ in range(4))
    _launch(_backward, (ar, ai, yr, yi, dr.contiguous(), di.contiguous()), outputs, axis, reverse)
    return outputs


def _save(ctx, inputs, output):
    ar, ai, _, _, ctx.axis, ctx.reverse = inputs
    ctx.save_for_backward(ar, ai, *output)


def _adjoint(ctx, dr, di):
    return (*scalar_affine_backward(*ctx.saved_tensors, dr, di, ctx.axis, ctx.reverse), None, None)


scalar_affine.register_autograd(_adjoint, setup_context=_save)
