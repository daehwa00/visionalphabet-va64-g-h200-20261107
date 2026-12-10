"""Ordered complex scalar recurrences and their deterministic adjoints."""

import torch
from torch import Tensor
from torch.library import custom_op

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


def sequential(ar, ai, ur, ui, axis, reverse):
    order = slice(None, None, -1 if reverse else 1)
    real = torch.zeros_like(ur.select(axis, 0))
    imag = torch.zeros_like(ui.select(axis, 0))
    rows = []
    for a, b, u, v in zip(ar.unbind(axis)[order], ai.unbind(axis)[order],
                          ur.unbind(axis)[order], ui.unbind(axis)[order], strict=True):
        real, imag = (a * real - b * imag) + u, (a * imag + b * real) + v
        rows.append((real, imag))
    return tuple(torch.stack(plane, axis) for plane in zip(*rows[order], strict=True))


if triton is not None:
    @triton.jit
    def _line(B: tl.constexpr, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
              AXIS: tl.constexpr, TILE: tl.constexpr):
        index = tl.program_id(0) * TILE + tl.arange(0, TILE)
        line = index // C
        channel = index % C
        if AXIS == 2:
            offset = line.to(tl.int64) * W * C + channel
            active = line < B * H
        else:
            offset = (line.to(tl.int64) // W * H * W + line % W) * C + channel
            active = line < B * W
        return offset, active


    @triton.jit
    def _forward(AR, AI, UR, UI, YR, YI, B: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                 C: tl.constexpr, AXIS: tl.constexpr, REVERSE: tl.constexpr, TILE: tl.constexpr):
        base, active = _line(B, H, W, C, AXIS, TILE)
        length: tl.constexpr = W if AXIS == 2 else H
        stride: tl.constexpr = C if AXIS == 2 else W * C
        r = tl.full((TILE,), 0., tl.float32)
        i = tl.full((TILE,), 0., tl.float32)
        for t in tl.range(length, loop_unroll_factor=1):
            offset = base + (length - 1 - t if REVERSE else t) * stride
            ar = tl.load(AR + offset, active, 0.)
            ai = tl.load(AI + offset, active, 0.)
            ur = tl.load(UR + offset, active, 0.)
            ui = tl.load(UI + offset, active, 0.)
            r, i = (ar * r - ai * i) + ur, (ar * i + ai * r) + ui
            tl.store(YR + offset, r, active)
            tl.store(YI + offset, i, active)


    @triton.jit
    def _backward(AR, AI, YR, YI, GR, GI, DAR, DAI, DUR, DUI,
                  B: tl.constexpr, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
                  AXIS: tl.constexpr, REVERSE: tl.constexpr, TILE: tl.constexpr):
        base, active = _line(B, H, W, C, AXIS, TILE)
        length: tl.constexpr = W if AXIS == 2 else H
        stride: tl.constexpr = C if AXIS == 2 else W * C
        signed: tl.constexpr = -stride if REVERSE else stride
        r = tl.full((TILE,), 0., tl.float32)
        i = tl.full((TILE,), 0., tl.float32)
        for t in tl.range(length, loop_unroll_factor=1):
            offset = base + (t if REVERSE else length - 1 - t) * stride
            dr = tl.load(GR + offset, active, 0.) + r
            di = tl.load(GI + offset, active, 0.) + i
            ar = tl.load(AR + offset, active, 0.)
            ai = tl.load(AI + offset, active, 0.)
            pr = tl.load(YR + offset - signed, active & (t + 1 < length), 0.)
            pi = tl.load(YI + offset - signed, active & (t + 1 < length), 0.)
            tl.store(DAR + offset, dr * pr + di * pi, active)
            tl.store(DAI + offset, di * pr - dr * pi, active)
            tl.store(DUR + offset, dr, active)
            tl.store(DUI + offset, di, active)
            r, i = ar * dr + ai * di, ar * di - ai * dr


def _launch(kernel, inputs, outputs, axis, reverse):
    b, h, w, heads, lanes = inputs[0].shape
    channels = heads * lanes
    lines = h if axis == 2 else w
    tile = 64
    kernel[(triton.cdiv(b * lines * channels, tile),)](
        *(value.contiguous() for value in inputs), *outputs,
        b, h, w, channels, axis, reverse, tile, num_warps=2, enable_fp_fusion=False,
    )


def _outputs(sample, count):
    return tuple(torch.empty_like(sample, memory_format=torch.contiguous_format) for _ in range(count))


@custom_op("alphabet::v60_diag_scan", mutates_args={}, device_types="cuda")
def _fused_diag_scan_1d(ar: Tensor, ai: Tensor, ur: Tensor, ui: Tensor, axis: int, reverse: bool) -> tuple[Tensor, Tensor]:
    output = _outputs(ur, 2)
    _launch(_forward, (ar, ai, ur, ui), output, axis, reverse)
    return output


@_fused_diag_scan_1d.register_fake
def _fake(ar, ai, ur, ui, axis, reverse):
    return _outputs(ur, 2)


@custom_op("alphabet::v60_diag_scan_backward", mutates_args={}, device_types="cuda")
def _diag_backward(ar: Tensor, ai: Tensor, yr: Tensor, yi: Tensor, dr: Tensor, di: Tensor,
                   axis: int, reverse: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    output = _outputs(yr, 4)
    _launch(_backward, (ar, ai, yr, yi, dr, di), output, axis, reverse)
    return output


@_diag_backward.register_fake
def _fake_backward(ar, ai, yr, yi, dr, di, axis, reverse):
    return _outputs(yr, 4)


def _save(ctx, inputs, output):
    ar, ai, _, _, ctx.axis, ctx.reverse = inputs
    ctx.save_for_backward(ar, ai, *output)


def _adjoint(ctx, dr, di):
    return (*_diag_backward(*ctx.saved_tensors, dr, di, ctx.axis, ctx.reverse), None, None)


_fused_diag_scan_1d.register_autograd(_adjoint, setup_context=_save)


def scalar_affine(ar, ai, ur, ui, axis, reverse):
    if ur.is_cuda:
        return _fused_diag_scan_1d(ar.expand_as(ur), ai.expand_as(ui), ur, ui, axis, reverse)
    return sequential(ar.expand_as(ur), ai.expand_as(ui), ur, ui, axis, reverse)
