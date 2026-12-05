"""Shared-pole recurrence for the six fixed Method A blocks."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


@triton.jit
def _query(query, pixel, pole):
    q = query + pixel * 128 + pole * 2
    return tl.load(q), tl.load(q + 1), tl.load(q + 64), tl.load(q + 65)


@triton.jit
def _drive(query, powers, pixel, pole, entry):
    ar, br, ai, bi = _query(query, pixel, pole)
    # Match the c10::complex multiplication contraction used by the baseline.
    cross_r = tl.fma(ar, br, ai * bi)
    cross_i = tl.fma(ar, -bi, ai * br)
    power = powers + pixel * 64 + pole * 2
    ap = tl.load(power, entry == 3, other=0)
    bp = tl.load(power + 1, entry == 7, other=0)
    real = tl.where(entry == 0, ar, tl.where(entry == 1, br, tl.where(entry == 2, ar,
                    tl.where(entry == 3, ap, tl.where(entry == 5, br,
                    tl.where(entry == 7, bp, cross_r))))))
    imag = tl.where(entry == 0, -ai, tl.where(entry == 1, -bi, tl.where(entry == 2, ai,
                    tl.where(entry == 4, cross_i, tl.where(entry == 5, bi,
                    tl.where(entry == 6, -cross_i, 0.0))))))
    return 0.5 * real, 0.5 * imag


@triton.jit
def _scan_geometry(line, batch: tl.constexpr, height: tl.constexpr, width: tl.constexpr,
                   vertical: tl.constexpr):
    if vertical:
        h_direction = line // (batch * width)
        image = (line // width) % batch
        start = image * height * width + line % width
        return start, width, height, h_direction
    else:
        return line * width, 1, width, 0


@triton.jit
def _forward(
    source, powers, pole_r, pole_i, output,
    batch: tl.constexpr, height: tl.constexpr, width: tl.constexpr,
    vertical: tl.constexpr, channels: tl.constexpr,
):
    line = tl.program_id(0)
    channel = tl.program_id(1) * channels + tl.arange(0, channels)
    reverse = tl.program_id(2)
    first, pitch, length, hdir = _scan_geometry(line, batch, height, width, vertical)
    pole, entry = channel // 8, channel % 8
    ar = tl.load(pole_r + pole)
    ai = tl.load(pole_i + pole) * tl.where(reverse == 1, -1.0, 1.0)
    plane: tl.constexpr = batch * height * width * 256
    n_hdir: tl.constexpr = 2 if vertical else 1
    out = output + (reverse * 2 * n_hdir + hdir) * plane + channel
    r, i = tl.full((channels,), 0.0, tl.float32), tl.full((channels,), 0.0, tl.float32)
    for step in range(length):
        p = first + tl.where(reverse == 1, length - 1 - step, step) * pitch
        if vertical:
            dr = tl.load(source + (2 * hdir) * plane + p * 256 + channel)
            di = tl.load(source + (2 * hdir + 1) * plane + p * 256 + channel)
        else:
            dr, di = _drive(source, powers, p, pole, entry)
        next_r = tl.fma(ar, r, -ai * i) + dr
        next_i = tl.fma(ar, i, ai * r) + di
        r, i = next_r, next_i
        tl.store(out + p * 256, r)
        tl.store(out + n_hdir * plane + p * 256, i)


@triton.jit
def _drive_adjoint(source, pixel, pole, entry, r, i, channels: tl.constexpr):
    ar, br, ai, bi = _query(source, pixel, pole)
    r, i = 0.5 * r, 0.5 * i
    # Differentiate the eight writes, then sum only within their shared pole.
    c = (entry == 4) | (entry == 6)
    ci = tl.where(entry == 6, -i, i)
    dar = tl.where((entry == 0) | (entry == 2), r, tl.where(entry == 3, 2 * ar * r,
                   tl.where(c, r * br - ci * bi, 0.0)))
    dbr = tl.where((entry == 1) | (entry == 5), r, tl.where(entry == 7, 2 * br * r,
                   tl.where(c, r * ar + ci * ai, 0.0)))
    dai = tl.where(entry == 0, -i, tl.where(entry == 2, i, tl.where(entry == 3, 2 * ai * r,
                   tl.where(c, r * bi + ci * br, 0.0))))
    dbi = tl.where(entry == 1, -i, tl.where(entry == 5, i, tl.where(entry == 7, 2 * bi * r,
                   tl.where(c, r * ai - ci * ar, 0.0))))
    return (
        tl.sum(tl.reshape(dar, (channels // 8, 8)), 1),
        tl.sum(tl.reshape(dbr, (channels // 8, 8)), 1),
        tl.sum(tl.reshape(dai, (channels // 8, 8)), 1),
        tl.sum(tl.reshape(dbi, (channels // 8, 8)), 1),
    )


@triton.jit
def _backward(
    source, pole_r, pole_i, states, grad, dx, da,
    batch: tl.constexpr, height: tl.constexpr, width: tl.constexpr,
    vertical: tl.constexpr, channels: tl.constexpr, lines: tl.constexpr,
):
    line, group, reverse = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    channel = group * channels + tl.arange(0, channels)
    pole, entry = channel // 8, channel % 8
    sign = tl.where(reverse == 1, -1.0, 1.0)
    ar, ai = tl.load(pole_r + pole), tl.load(pole_i + pole) * sign
    first, pitch, length, hdir = _scan_geometry(line, batch, height, width, vertical)
    plane: tl.constexpr = batch * height * width * 256
    n_hdir: tl.constexpr = 2 if vertical else 1
    state_offset = (reverse * 2 * n_hdir + hdir) * plane + channel
    imag_offset = n_hdir * plane
    r, i = tl.full((channels,), 0.0, tl.float32), tl.full((channels,), 0.0, tl.float32)
    gr, gi = tl.full((channels,), 0.0, tl.float32), tl.full((channels,), 0.0, tl.float32)
    for step in range(length):
        position = tl.where(reverse == 1, step, length - 1 - step)
        p = first + position * pitch
        offset = state_offset + p * 256
        next_r = tl.fma(ar, r, ai * i) + tl.load(grad + offset)
        next_i = tl.fma(ar, i, -ai * r) + tl.load(grad + offset + imag_offset)
        r, i = next_r, next_i
        previous = offset - tl.where(reverse == 1, -pitch, pitch) * 256
        sr = tl.load(states + previous, step + 1 < length, other=0.0)
        si = tl.load(states + previous + imag_offset, step + 1 < length, other=0.0)
        gr += tl.fma(r, sr, i * si)
        gi += tl.fma(i, sr, -r * si)
        if vertical:
            off = (4 * reverse + 2 * hdir) * plane + p * 256 + channel
            tl.store(dx + off, r)
            tl.store(dx + off + plane, i)
        else:
            dar, dbr, dai, dbi = _drive_adjoint(source, p, pole, entry, r, i, channels)
            q = dx + (reverse * batch * height * width + p) * 128
            q += 2 * (group * (channels // 8) + tl.arange(0, channels // 8))
            tl.store(q, dar)
            tl.store(q + 1, dbr)
            tl.store(q + 64, dai)
            tl.store(q + 65, dbi)
    partial_r = tl.sum(tl.reshape(gr, (channels // 8, 8)), 1)
    partial_i = tl.sum(tl.reshape(gi, (channels // 8, 8)), 1) * sign
    off = (reverse * lines + line) * 64 + group * (channels // 8) + tl.arange(0, channels // 8)
    tl.store(da + off, partial_r)
    tl.store(da + off + 32, partial_i)


@triton_op("alphabet::softball_ref3x3_axis", mutates_args=())
def _axis(source: Tensor, pole_r: Tensor, pole_i: Tensor, vertical: bool) -> Tensor:
    b, h, w = source.shape[-4:-1]
    shape = (2, 2, 2, b, h, w, 256) if vertical else (4, b, h, w, 256)
    output = source.new_empty(shape)
    lines = 2 * b * w if vertical else b * h
    channels = 64
    # PyTorch's CUDA hypot has a different rounding path from Triton's libdevice
    # hypot. Preserve both diagonal writes with a compact real plane.
    if vertical:
        powers = source
    else:
        real, imag = source.chunk(2, dim=-1)
        powers = torch.hypot(real, imag).square().contiguous()
    wrap_triton(_forward)[(lines, 256 // channels, 2)](
        source.contiguous(), powers, pole_r.contiguous(), pole_i.contiguous(), output,
        b, h, w, vertical, channels, num_warps=2, enable_fp_fusion=False,
    )
    return output


@triton_op("alphabet::softball_ref3x3_axis_backward", mutates_args=())
def _axis_backward(
    source: Tensor, pole_r: Tensor, pole_i: Tensor, states: Tensor, grad: Tensor, vertical: bool,
) -> tuple[Tensor, Tensor]:
    b, h, w = source.shape[-4:-1]
    lines = 2 * b * w if vertical else b * h
    dx = source.new_empty((2, *source.shape))
    da = pole_r.new_empty((2 * lines, 2, 32))
    channels = 64
    wrap_triton(_backward)[(lines, 256 // channels, 2)](
        source.contiguous(), pole_r.contiguous(), pole_i.contiguous(), states, grad.contiguous(),
        dx, da, b, h, w, vertical, channels, lines, num_warps=2, enable_fp_fusion=False,
    )
    return dx[0] + dx[1], da.sum(0)


def _save(ctx, inputs, output):
    source, pole_r, pole_i, ctx.vertical = inputs
    ctx.save_for_backward(source, pole_r, pole_i, output)


def _differentiate(ctx, grad):
    source, pole_r, pole_i, states = ctx.saved_tensors
    dx, da = _axis_backward(source, pole_r, pole_i, states, grad, ctx.vertical)
    return dx, da[0].reshape_as(pole_r), da[1].reshape_as(pole_i), None


_axis.register_autograd(_differentiate, setup_context=_save)


def horizontal_states(query: Tensor, axis: tuple[Tensor, Tensor]) -> Tensor:
    """Build the horizontal states directly from the compact query."""
    return _axis(query, *axis, False)


def fused_states(query: Tensor, axes) -> Tensor:
    """Return [vertical direction, plane, horizontal direction, B,H,W,256]."""
    horizontal = horizontal_states(query, axes[0])
    return _axis(horizontal, *axes[1][:2], True)
