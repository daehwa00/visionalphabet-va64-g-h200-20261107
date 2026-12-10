"""Paired FP32 directional scans with quadrant stores and replayed adjoints."""

import torch
from torch import Tensor
from torch.library import custom_op

from v60_scalar_cuda import sequential, triton


if triton is not None:
    import triton.language as tl
    from v60_scalar_cuda import _line

    @triton.jit
    def _position(offset, direction, B: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                  C: tl.constexpr, COARSE: tl.constexpr):
        volume: tl.constexpr = B * (H // 2) * (W // 2) * C if COARSE else B * H * W * C
        if COARSE:
            site = offset // C
            x, y = site % W, site // W % H
            keep = (x % 2 == 1 - direction % 2) & (y % 2 == 1 - direction // 2)
            out = ((site // (H * W) * (H // 2) + y // 2) * (W // 2) + x // 2) * C + offset % C
        else:
            keep = True
            out = offset
        return out + direction * volume, keep


    @triton.jit
    def _forward(AR, AI, UR, UI, YR, YI, B: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
                 C: tl.constexpr, AXIS: tl.constexpr, COARSE: tl.constexpr, TILE: tl.constexpr):
        base, active = _line(B, H, W, C, AXIS, TILE)
        direction = tl.program_id(1)
        reverse = direction if AXIS == 2 else direction // 2
        length: tl.constexpr = W if AXIS == 2 else H
        stride: tl.constexpr = C if AXIS == 2 else W * C
        volume: tl.constexpr = B * H * W * C
        r = tl.full((TILE,), 0., tl.float32)
        i = tl.full((TILE,), 0., tl.float32)
        for t in tl.range(length, loop_unroll_factor=1):
            offset = base + tl.where(reverse != 0, length - 1 - t, t) * stride
            coef = reverse * volume + offset
            source = direction * volume + offset
            ar = tl.load(AR + coef, active, 0.)
            ai = tl.load(AI + coef, active, 0.)
            ur = tl.load(UR + source, active, 0.)
            ui = tl.load(UI + source, active, 0.)
            r, i = (ar * r - ai * i) + ur, (ar * i + ai * r) + ui
            target, keep = _position(offset, direction, B, H, W, C, COARSE)
            tl.store(YR + target, r, active & keep)
            tl.store(YI + target, i, active & keep)


    @triton.jit
    def _backward(AR, AI, YR, YI, GR, GI, DAR, DAI, DUR, DUI,
                  B: tl.constexpr, H: tl.constexpr, W: tl.constexpr, C: tl.constexpr,
                  AXIS: tl.constexpr, COARSE: tl.constexpr, TILE: tl.constexpr):
        base, active = _line(B, H, W, C, AXIS, TILE)
        direction = tl.program_id(1)
        reverse = direction if AXIS == 2 else direction // 2
        length: tl.constexpr = W if AXIS == 2 else H
        stride: tl.constexpr = C if AXIS == 2 else W * C
        volume: tl.constexpr = B * H * W * C
        signed = tl.where(reverse != 0, -stride, stride)
        r = tl.full((TILE,), 0., tl.float32)
        i = tl.full((TILE,), 0., tl.float32)
        for t in tl.range(length, loop_unroll_factor=1):
            offset = base + tl.where(reverse != 0, t, length - 1 - t) * stride
            coef = reverse * volume + offset
            source = direction * volume + offset
            target, keep = _position(offset, direction, B, H, W, C, COARSE)
            dr = tl.load(GR + target, active & keep, 0.) + r
            di = tl.load(GI + target, active & keep, 0.) + i
            ar = tl.load(AR + coef, active, 0.)
            ai = tl.load(AI + coef, active, 0.)
            pr = tl.load(YR + source - signed, active & (t + 1 < length), 0.)
            pi = tl.load(YI + source - signed, active & (t + 1 < length), 0.)
            tl.store(DAR + source, dr * pr + di * pi, active)
            tl.store(DAI + source, di * pr - dr * pi, active)
            tl.store(DUR + source, dr, active)
            tl.store(DUI + source, di, active)
            r, i = ar * dr + ai * di, ar * di - ai * dr


def _outputs(sample, coarse, count):
    directions, batch, height, width, heads, lanes = sample.shape
    scale = 2 if coarse else 1
    shape = (directions, batch, height // scale, width // scale, heads, lanes)
    return tuple(sample.new_empty(shape) for _ in range(count))


def _launch(kernel, inputs, output, source, axis, coarse):
    directions, batch, height, width, heads, lanes = source.shape
    channels = heads * lanes
    lines = height if axis == 2 else width
    tile = 64
    kernel[(triton.cdiv(batch * lines * channels, tile), directions)](
        *(value.contiguous() for value in inputs), *output,
        batch, height, width, channels, axis, coarse, tile, num_warps=2, enable_fp_fusion=False,
    )


@custom_op("alphabet::v60_paired_diag", mutates_args={}, device_types="cuda")
def _scan(ar: Tensor, ai: Tensor, ur: Tensor, ui: Tensor, axis: int, coarse: bool) -> tuple[Tensor, Tensor]:
    output = _outputs(ur, coarse, 2)
    _launch(_forward, (ar, ai, ur, ui), output, ur, axis, coarse)
    return output


@_scan.register_fake
def _scan_fake(ar, ai, ur, ui, axis, coarse):
    return _outputs(ur, coarse, 2)


def adjoint_with_states(ar, ai, states, gr, gi, axis, coarse):
    output = _outputs(states[0], False, 4)
    _launch(_backward, (ar, ai, *states, gr, gi), output, states[0], axis, coarse)
    if axis == 2:
        return output
    dar, dai, dur, dui = output
    return (dar[::2] + dar[1::2], dai[::2] + dai[1::2], dur, dui)


@custom_op("alphabet::v60_paired_diag_backward", mutates_args={}, device_types="cuda")
def _adjoint(ar: Tensor, ai: Tensor, ur: Tensor, ui: Tensor, gr: Tensor, gi: Tensor,
             axis: int, coarse: bool) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    states = _outputs(ur, False, 2)
    _launch(_forward, (ar, ai, ur, ui), states, ur, axis, False)
    return adjoint_with_states(ar, ai, states, gr, gi, axis, coarse)


@_adjoint.register_fake
def _adjoint_fake(ar, ai, ur, ui, gr, gi, axis, coarse):
    return torch.empty_like(ar), torch.empty_like(ai), *_outputs(ur, False, 2)


def _save(ctx, inputs, output):
    ar, ai, ur, ui, ctx.axis, ctx.coarse = inputs
    ctx.save_for_backward(ar, ai, ur, ui)


def _grad(ctx, gr, gi):
    return (*_adjoint(*ctx.saved_tensors, gr, gi, ctx.axis, ctx.coarse), None, None)


_scan.register_autograd(_grad, setup_context=_save)


def paired_reference(ar, ai, ur, ui, axis, coarse):
    directions = ur.shape[0]
    results = []
    for d in range(directions):
        reverse = d if axis == 2 else d // 2
        row = sequential(ar[reverse], ai[reverse], ur[d], ui[d], axis, bool(reverse))
        if coarse:
            row = tuple(p[:, 1 - d // 2::2, 1 - d % 2::2] for p in row)
        results.append(row)
    return tuple(torch.stack(p) for p in zip(*results, strict=True))


def paired_scan(ar, ai, ur, ui, axis, coarse=False):
    if ur.is_cuda:
        return _scan(ar, ai, ur, ui, axis, coarse)
    return paired_reference(ar, ai, ur, ui, axis, coarse)
