"""Fuse the fixed Soft-Ball contraction with its mode-major MLP layout."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


@triton.jit
def _round(x, dtype: tl.constexpr):
    return x.to(dtype).to(tl.float32)


@triton.jit
def _contraction(query, states, packed, pixels: tl.constexpr, dtype: tl.constexpr,
                 inverse_sqrt_two: tl.constexpr, promote_sum: tl.constexpr, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    direction = tl.program_id(1)
    p, pole = index // 32, index % 32
    valid = p < pixels
    q = query + p * 128 + 2 * pole
    ar = tl.load(q, valid, other=0) * inverse_sqrt_two
    br = tl.load(q + 1, valid, other=0) * inverse_sqrt_two
    ai = tl.load(q + 64, valid, other=0) * inverse_sqrt_two
    bi = tl.load(q + 65, valid, other=0) * inverse_sqrt_two
    v0 = tl.full((), inverse_sqrt_two, tl.float32)
    norm = _round(v0 * v0 + (ar * ar + ai * ai)
                  + (br * br + bi * bi), dtype)
    one = _round(v0, dtype)
    ar, ai, br, bi = _round(ar, dtype), _round(ai, dtype), _round(br, dtype), _round(bi, dtype)
    plane: tl.constexpr = pixels * 256
    base = states + (4 * (direction // 2) + direction % 2) * plane + p * 256 + pole * 8
    out = packed + p * 8 + direction
    for row in tl.static_range(3):
        for col in tl.static_range(3):
            entry = row * 3 + col - 1
            if entry >= 0:
                r = _round(tl.load(base + entry, valid, other=0), dtype)
                i = _round(tl.load(base + entry + 2 * plane, valid, other=0), dtype)
            else:
                r = tl.full((tile,), 0.0, tl.float32)
                i = r
            if col == 0:
                vr, vi = one, 0.0
            elif col == 1:
                vr, vi = ar, ai
            else:
                vr, vi = br, bi
            rr = _round(_round(r * vr, dtype) - _round(i * vi, dtype), dtype)
            ri = _round(_round(r * vi, dtype) + _round(i * vr, dtype), dtype)
            if col == 0:
                r0, i0 = rr, ri
            elif col == 1:
                r1, i1 = rr, ri
            else:
                r2, i2 = rr, ri
            if entry == 4:
                tl.store(out + (pole * 4 + 3) * pixels * 8, r, valid)
                tl.store(out + (pole * 4 + 3) * pixels * 8 + 4, i, valid)
        if row == 0:
            vr, vi = one, 0.0
        elif row == 1:
            vr, vi = ar, ai
        else:
            vr, vi = br, bi
        rsum, isum = (r0 + r1) + r2, (i0 + i1) + i2
        if not promote_sum:
            rsum, isum = _round(rsum, dtype), _round(isum, dtype)
        gr = 2 * rsum - _round(norm * vr, dtype)
        gi = 2 * isum - _round(norm * vi, dtype)
        tl.store(out + (pole * 4 + row) * pixels * 8, gr, valid)
        tl.store(out + (pole * 4 + row) * pixels * 8 + 4, gi, valid)


@triton_op("alphabet::softball_ref3x3_contract", mutates_args=())
def contract(query: Tensor, states: Tensor, dtype: torch.dtype, promote_sum: bool,
             outer_compiled: bool = False) -> Tensor:
    pixels = math.prod(query.shape[:-1])
    packed = query.new_empty((128, pixels, 8), dtype=dtype)
    scalar = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}[dtype]
    tile = 128
    wrap_triton(_contraction)[(triton.cdiv(pixels * 32, tile), 4)](
        query.contiguous(), states.contiguous(), packed, pixels, scalar,
        1 / math.sqrt(2), promote_sum, tile, num_warps=4, enable_fp_fusion=False,
    )
    return packed


def _save(ctx, inputs, output):
    query, states, ctx.dtype, ctx.promote_sum, ctx.outer_compiled = inputs
    ctx.save_for_backward(query, states)


def _adjoint(query: Tensor, states: Tensor, dy: Tensor, dtype: torch.dtype, promote_sum: bool):
    from .softball_ref3x3_fast import _grouped_paths

    _, pullback = torch.func.vjp(lambda q, s: _grouped_paths(q, s, dtype, promote_sum), query, states)
    return pullback(dy)


_compiled_adjoint = torch.compile(_adjoint, fullgraph=True, options={"emulate_precision_casts": True})


def _differentiate(ctx, dy):
    query, states = ctx.saved_tensors
    # AOTAutograd traces the rule with FX after Dynamo leaves its compile
    # context. The forward records that a surrounding graph owns compilation.
    rule = _adjoint if ctx.outer_compiled else _compiled_adjoint
    dq, ds = rule(query, states, dy, ctx.dtype, ctx.promote_sum)
    return dq, ds, None, None, None


contract.register_autograd(_differentiate, setup_context=_save)


@triton.jit
def _vertical_readout(
    horizontal, query, pole_r, pole_i, packed,
    batch: tl.constexpr, height: tl.constexpr, width: tl.constexpr,
    dtype: tl.constexpr, inverse_sqrt_two: tl.constexpr, promote_sum: tl.constexpr,
    poles_per_program: tl.constexpr,
):
    """Consume a column and write its MLP inputs without saving vertical states."""
    column = tl.program_id(0)
    pole = tl.program_id(1) * poles_per_program + tl.arange(0, poles_per_program)
    direction = tl.program_id(2)
    reverse, horizontal_direction = direction // 2, direction % 2
    entry = tl.arange(0, 8)
    a_r = tl.load(pole_r + pole)[:, None]
    a_i = (tl.load(pole_i + pole) * tl.where(reverse == 1, -1.0, 1.0))[:, None]
    pixels: tl.constexpr = batch * height * width
    plane: tl.constexpr = pixels * 256
    h_base = horizontal + 2 * horizontal_direction * plane + pole[:, None] * 8 + entry[None, :]
    r = tl.full((poles_per_program, 8), 0.0, tl.float32)
    i = tl.full((poles_per_program, 8), 0.0, tl.float32)
    for step in range(height):
        y = tl.where(reverse == 1, height - 1 - step, step)
        p = (column // width * height + y) * width + column % width
        off = h_base + p * 256
        next_r = tl.fma(a_r, r, -a_i * i) + tl.load(off)
        next_i = tl.fma(a_r, i, a_i * r) + tl.load(off + plane)
        r, i = next_r, next_i
        q = query + p * 128 + 2 * pole
        ar = tl.load(q) * inverse_sqrt_two
        br = tl.load(q + 1) * inverse_sqrt_two
        ai = tl.load(q + 64) * inverse_sqrt_two
        bi = tl.load(q + 65) * inverse_sqrt_two
        v0 = tl.full((), inverse_sqrt_two, tl.float32)
        norm = _round(v0 * v0 + (ar * ar + ai * ai) + (br * br + bi * bi), dtype)
        one = _round(v0, dtype)
        ar, ai, br, bi = _round(ar, dtype), _round(ai, dtype), _round(br, dtype), _round(bi, dtype)
        out = packed + p * 8 + direction
        for row in tl.static_range(3):
            for col in tl.static_range(3):
                k = row * 3 + col - 1
                if k >= 0:
                    index = tl.full((poles_per_program, 1), k, tl.int32)
                    sr = _round(tl.gather(r, index, 1).reshape((poles_per_program,)), dtype)
                    si = _round(tl.gather(i, index, 1).reshape((poles_per_program,)), dtype)
                else:
                    sr = tl.full((poles_per_program,), 0.0, tl.float32)
                    si = sr
                if col == 0:
                    vr, vi = one, 0.0
                elif col == 1:
                    vr, vi = ar, ai
                else:
                    vr, vi = br, bi
                rr = _round(_round(sr * vr, dtype) - _round(si * vi, dtype), dtype)
                ri = _round(_round(sr * vi, dtype) + _round(si * vr, dtype), dtype)
                if col == 0:
                    r0, i0 = rr, ri
                elif col == 1:
                    r1, i1 = rr, ri
                else:
                    r2, i2 = rr, ri
                if k == 4:
                    tl.store(out + (pole * 4 + 3) * pixels * 8, sr)
                    tl.store(out + (pole * 4 + 3) * pixels * 8 + 4, si)
            if row == 0:
                vr, vi = one, 0.0
            elif row == 1:
                vr, vi = ar, ai
            else:
                vr, vi = br, bi
            rsum, isum = (r0 + r1) + r2, (i0 + i1) + i2
            if not promote_sum:
                rsum, isum = _round(rsum, dtype), _round(isum, dtype)
            gr = 2 * rsum - _round(norm * vr, dtype)
            gi = 2 * isum - _round(norm * vi, dtype)
            tl.store(out + (pole * 4 + row) * pixels * 8, gr)
            tl.store(out + (pole * 4 + row) * pixels * 8 + 4, gi)


@triton_op("alphabet::softball_ref3x3_vertical_readout", mutates_args=())
def vertical_readout(
    horizontal: Tensor, query: Tensor, pole_r: Tensor, pole_i: Tensor, dtype: torch.dtype,
    promote_sum: bool,
) -> Tensor:
    """Fuse the vertical recurrence and contraction on an inference-only path."""
    b, h, w, _ = query.shape
    packed = query.new_empty((128, b * h * w, 8), dtype=dtype)
    scalar = {torch.float32: tl.float32, torch.bfloat16: tl.bfloat16, torch.float16: tl.float16}[dtype]
    poles_per_program = 8
    wrap_triton(_vertical_readout)[(b * w, 32 // poles_per_program, 4)](
        horizontal, query.contiguous(), pole_r.contiguous(), pole_i.contiguous(), packed,
        b, h, w, scalar, 1 / math.sqrt(2), promote_sum, poles_per_program,
        num_warps=2, enable_fp_fusion=False,
    )
    return packed
