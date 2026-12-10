"""Ordered complex 2×2 congruences and their real-linear adjoints."""

import torch
from torch import Tensor
from torch.library import custom_op

from v60_scalar_cuda import triton, _outputs


if triton is not None:
    import triton.language as tl

    @triton.jit
    def load8(ptr, mask, HEADS: tl.constexpr):
        return (tl.load(ptr, mask, 0), tl.load(ptr + 1 * HEADS, mask, 0),
                tl.load(ptr + 2 * HEADS, mask, 0), tl.load(ptr + 3 * HEADS, mask, 0),
                tl.load(ptr + 4 * HEADS, mask, 0), tl.load(ptr + 5 * HEADS, mask, 0),
                tl.load(ptr + 6 * HEADS, mask, 0), tl.load(ptr + 7 * HEADS, mask, 0))


    @triton.jit
    def store8(ptr, values, mask, HEADS: tl.constexpr):
        for i in tl.static_range(8):
            tl.store(ptr + i * HEADS, values[i], mask)


    @triton.jit
    def plus(a, b):
        return (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3],
                a[4]+b[4], a[5]+b[5], a[6]+b[6], a[7]+b[7])


    @triton.jit
    def hadamard(a, b):
        return (a[0]*b[0]-a[4]*b[4], a[1]*b[1]-a[5]*b[5],
                a[2]*b[2]-a[6]*b[6], a[3]*b[3]-a[7]*b[7],
                a[0]*b[4]+a[4]*b[0], a[1]*b[5]+a[5]*b[1],
                a[2]*b[6]+a[6]*b[2], a[3]*b[7]+a[7]*b[3])


    @triton.jit
    def conjugate(a, sign):
        return (a[0], a[1], a[2], a[3], a[4]*sign, a[5]*sign, a[6]*sign, a[7]*sign)


    @triton.jit
    def adjoint(a):
        return (a[0], a[2], a[1], a[3], -a[4], -a[6], -a[5], -a[7])


    @triton.jit
    def dot(a, b, row: tl.constexpr, col: tl.constexpr):
        i: tl.constexpr = row * 2
        j: tl.constexpr = col
        return ((a[i]*b[j]-a[i+4]*b[j+4]) + (a[i+1]*b[j+2]-a[i+5]*b[j+6]),
                (a[i]*b[j+4]+a[i+4]*b[j]) + (a[i+1]*b[j+6]+a[i+5]*b[j+2]))


    @triton.jit
    def matmul(a, b):
        ar, ai = dot(a, b, 0, 0)
        br, bi = dot(a, b, 0, 1)
        cr, ci = dot(a, b, 1, 0)
        dr, di = dot(a, b, 1, 1)
        return (ar, br, cr, dr, ai, bi, ci, di)


    @triton.jit
    def _kernel(A, K, U, Y, G, DA, DK, DU,
                B: tl.constexpr, H: tl.constexpr, W: tl.constexpr, HEADS: tl.constexpr,
                AXIS: tl.constexpr, REVERSE: tl.constexpr, TILE: tl.constexpr,
                POST: tl.constexpr, BACKWARD: tl.constexpr):
        index = tl.program_id(0) * TILE + tl.arange(0, TILE)
        line = index // HEADS
        head = index % HEADS
        channels: tl.constexpr = 8 * HEADS
        length: tl.constexpr = W if AXIS == 2 else H
        stride: tl.constexpr = channels if AXIS == 2 else W * channels
        if AXIS == 2:
            base = line.to(tl.int64) * W * channels + head
            active = line < B * H
        else:
            base = (line.to(tl.int64) // W * H * W + line % W) * channels + head
            active = line < B * W
        sign: tl.constexpr = -1 if REVERSE else 1
        zero = tl.full((TILE,), 0., tl.float32)
        state = (zero, zero, zero, zero, zero, zero, zero, zero)
        for t in tl.range(length, loop_unroll_factor=1):
            step = length - 1 - t if BACKWARD else t
            offset = base + (length - 1 - step if REVERSE else step) * stride
            a = load8(A + offset, active, HEADS)
            k = load8(K + offset, active, HEADS)
            kh = adjoint(k)
            if BACKWARD:
                grad = plus(load8(G + offset, active, HEADS), state)
                store8(DU + offset, grad, active, HEADS)
                previous = load8(Y + offset - sign * stride, active & (step > 0), HEADS)
                if POST:
                    transformed = matmul(matmul(k, previous), kh)
                    da = hadamard(grad, conjugate(transformed, -1.))
                    grad = hadamard(grad, conjugate(a, -1.))
                    filtered = previous
                else:
                    filtered = hadamard(a, previous)
                dk = plus(matmul(matmul(grad, k), adjoint(filtered)),
                          matmul(matmul(adjoint(grad), k), filtered))
                state = matmul(matmul(kh, grad), k)
                if not POST:
                    da = hadamard(state, conjugate(previous, -1.))
                    state = hadamard(state, conjugate(a, -1.))
                store8(DA + offset, da, active, HEADS)
                store8(DK + offset, dk, active, HEADS)
            else:
                if not POST:
                    state = hadamard(a, state)
                state = matmul(matmul(k, state), kh)
                if POST:
                    state = hadamard(a, state)
                state = plus(state, load8(U + offset, active, HEADS))
                store8(Y + offset, state, active, HEADS)


def _launch(a, k, u, y, g, da, dk, du, axis, reverse, post, backward):
    b, h, w, _, heads = y.shape
    tile = 64
    lines = h if axis == 2 else w
    _kernel[(triton.cdiv(b * lines * heads, tile),)](
        a.contiguous(), k.contiguous(), u, y, g, da, dk, du, b, h, w, heads,
        axis, reverse, tile, post, backward, num_warps=2, enable_fp_fusion=False,
    )


@custom_op("alphabet::v60_matrix_scan", mutates_args={}, device_types="cuda")
def _fused_sl2c_scan_1d(a: Tensor, k: Tensor, u: Tensor, axis: int, reverse: bool, post: bool) -> Tensor:
    y, = _outputs(u, 1)
    _launch(a, k, u.contiguous(), y, y, y, y, y, axis, reverse, post, False)
    return y


@_fused_sl2c_scan_1d.register_fake
def _fake(a, k, u, axis, reverse, post):
    return _outputs(u, 1)[0]


@custom_op("alphabet::v60_matrix_scan_backward", mutates_args={}, device_types="cuda")
def _matrix_backward(a: Tensor, k: Tensor, y: Tensor, grad: Tensor, axis: int,
                     reverse: bool, post: bool) -> tuple[Tensor, Tensor, Tensor]:
    da, dk, du = _outputs(y, 3)
    _launch(a, k, y, y, grad.contiguous(), da, dk, du, axis, reverse, post, True)
    return da, dk, du


@_matrix_backward.register_fake
def _fake_backward(a, k, y, grad, axis, reverse, post):
    return _outputs(y, 3)


def _save(ctx, inputs, output):
    a, k, _, ctx.axis, ctx.reverse, ctx.post = inputs
    ctx.save_for_backward(a, k, output)


def _adjoint(ctx, grad):
    return (*_matrix_backward(*ctx.saved_tensors, grad, ctx.axis, ctx.reverse, ctx.post), None, None, None)


_fused_sl2c_scan_1d.register_autograd(_adjoint, setup_context=_save)


def encode(planes):
    return torch.cat(planes, -1).transpose(-1, -2).contiguous()


def entries(planes):
    return tuple(zip(*(plane.unbind(-1) for plane in planes), strict=True))


def planes(values):
    return tuple(torch.stack(plane, -1) for plane in zip(*values, strict=True))


def sequential(a, k, u, axis, reverse, post):
    from transport import add, congruence, mul

    order = slice(None, None, -1 if reverse else 1)
    zero = torch.zeros_like(u.select(axis, 0)[..., 0, :])
    state = ((zero, zero),) * 4
    rows = []
    for coef, frame, source in zip(a.unbind(axis)[order], k.unbind(axis)[order],
                                   u.unbind(axis)[order], strict=True):
        factors = entries(coef.transpose(-1, -2).chunk(2, -1))
        frame = entries(frame.transpose(-1, -2).chunk(2, -1))
        source = entries(source.transpose(-1, -2).chunk(2, -1))
        if not post:
            state = tuple(mul(c, s) for c, s in zip(factors, state, strict=True))
        state = congruence(state, frame, 2)
        if post:
            state = tuple(mul(c, s) for c, s in zip(factors, state, strict=True))
        state = tuple(add(s, u) for s, u in zip(state, source, strict=True))
        rows.append(encode(planes(state)))
    return torch.stack(rows[order], axis)


def matrix_affine(a, frame, source, axis, reverse, *, post=False):
    u = encode(source)
    k = encode(planes(frame))
    a = encode(tuple(value.expand_as(target) for value, target in zip(a, source, strict=True)))
    result = (_fused_sl2c_scan_1d(a, k, u, axis, reverse, post) if u.is_cuda
              else sequential(a, k, u, axis, reverse, post))
    return result.transpose(-1, -2).chunk(2, -1)
