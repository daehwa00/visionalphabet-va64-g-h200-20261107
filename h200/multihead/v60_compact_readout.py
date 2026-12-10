"""Register-local observable cotangents with a fixed cross-mode reduction."""

import torch
from v60_scalar_cuda import triton


if triton is not None:
    import triton.language as tl

    @triton.jit
    def load_weight(W, row, mode, M: tl.constexpr):
        return tl.load(W + row * M + mode)

    @triton.jit
    def input_adjoint(P, W, G, DX, N: tl.constexpr, M: tl.constexpr,
                      TILE: tl.constexpr, EPS: tl.constexpr):
        pix = tl.program_id(0) * TILE + tl.arange(0, TILE)
        mode = tl.arange(0, M)
        base = pix[:, None] * 8 * M + mode[None, :]
        allowed = pix[:, None] < N
        ur, ui, zr, zi, energy = (), (), (), (), ()
        for d in tl.static_range(4):
            p = base + d * 2 * M
            r = tl.load(P + p, allowed, 0.).to(tl.float32)
            i = tl.load(P + p + M, allowed, 0.).to(tl.float32)
            c = load_weight(W, 50 + d, mode, M)
            sr = load_weight(W, 54 + d, mode, M)
            si = load_weight(W, 58 + d, mode, M)
            x = (c + sr) * r + si * i
            y = si * r + (c - sr) * i
            ur += (r,)
            ui += (i,)
            zr += (x,)
            zi += (y,)
            energy += (x*x + y*y,)
        power = tl.sum((energy[0] + energy[1]) + (energy[2] + energy[3]), 1)
        inv = tl.rsqrt(power / (4. * M) + EPS)
        up = pix[:, None] * 2 * M + mode[None, :]
        ar = tl.load(G + up, allowed, 0.)
        ai = tl.load(G + up + M, allowed, 0.)
        qr, qi, rr, ri = (), (), (), ()
        for d in tl.static_range(4):
            real, imag = (), ()
            for k in tl.static_range(4):
                off = 18 + 4 * d + k
                wr = load_weight(W, off, mode, M)
                wi = load_weight(W, off + 16, mode, M)
                real += (wr * zr[k] - wi * zi[k],)
                imag += (wr * zi[k] + wi * zr[k],)
            tr = ((real[0] + real[1]) + real[2]) + real[3]
            ti = ((imag[0] + imag[1]) + imag[2]) + imag[3]
            rr += (tr,)
            ri += (ti,)
            qr += (zr[d] * tr + zi[d] * ti,)
            qi += (zr[d] * ti - zi[d] * tr,)
        q_real = (qr[0] + qr[1]) + (qr[2] + qr[3])
        q_imag = (qi[0] + qi[1]) + (qi[2] + qi[3])
        coupling = tl.sum(ar * q_real, 1) + tl.sum(ai * q_imag, 1)
        d_power = ((-.5 * coupling) * (inv * inv * inv)) / (4. * M)
        gr = ar * inv[:, None]
        gi = ai * inv[:, None]
        for k in tl.static_range(4):
            raw_r = gr * rr[k] + gi * ri[k]
            raw_i = gr * ri[k] - gi * rr[k]
            for d in tl.static_range(4):
                off = 18 + 4 * d + k
                wr = load_weight(W, off, mode, M)
                wi = load_weight(W, off + 16, mode, M)
                gtr = gr * zr[d] - gi * zi[d]
                gti = gr * zi[d] + gi * zr[d]
                raw_r += gtr * wr + gti * wi
                raw_i += gti * wr - gtr * wi
            x = raw_r + (2. * zr[k]) * d_power[:, None]
            y = raw_i + (2. * zi[k]) * d_power[:, None]
            c = load_weight(W, 50 + k, mode, M)
            sr = load_weight(W, 54 + k, mode, M)
            si = load_weight(W, 58 + k, mode, M)
            lr = load_weight(W, k, mode, M)
            li = load_weight(W, 4 + k, mode, M)
            br = load_weight(W, 8 + k, mode, M)
            bi = load_weight(W, 12 + k, mode, M)
            dx = ((c + sr) * x + si * y) + (lr * ar - li * ai) + (br * ar - bi * ai)
            dy = (si * x + (c - sr) * y) + (li * ar + lr * ai) - (bi * ar + br * ai)
            tl.store(DX + base + k * 2 * M, dx, allowed)
            tl.store(DX + base + (2 * k + 1) * M, dy, allowed)


def packed_input_adjoint(packed, weights, grad, eps):
    modes = weights.size(-1)
    pixels = packed.numel() // (8 * modes)
    output = torch.empty_like(packed)
    tile = 8 if modes == 32 else 4
    input_adjoint[(triton.cdiv(pixels, tile),)](
        packed, weights, grad, output, pixels, modes, tile, eps,
        num_warps=4, enable_fp_fusion=False,
    )
    return output
