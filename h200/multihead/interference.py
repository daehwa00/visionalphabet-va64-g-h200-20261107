"""Separable FP32 coherent and incoherent memory at the inherited Laplace poles."""
import torch
from torch import nn
from torch.nn import functional as F

from alphabet.complex_scan_stage import ComplexScanStage


def axis_kernel(pole, length):
    ar, ai, gr, gi = (value.flatten().float() for value in pole)
    magnitude = ar.square() + ai.square()
    phase = torch.atan2(ai, ar)
    positions = torch.arange(length, device=ar.device)
    lag = positions[:, None] - positions[None, :]
    exponent = lag.clamp_min(0)
    decay = magnitude[:, None, None].pow(0.5 * exponent) * (lag >= 0)
    angle = phase[:, None, None] * exponent
    cr, ci = decay * angle.cos(), decay * angle.sin()
    gr, gi = gr[:, None, None], gi[:, None, None]
    real, imag = cr * gr - ci * gi, ci * gr + cr * gi
    energy = magnitude[:, None, None].pow(exponent) * (gr.square() + gi.square()) * (lag >= 0)
    return real, imag, energy


def sweep(real, imag, energy, kernel, dim, reverse):
    kr, ki, ke = kernel
    if reverse:
        kr, ki, ke = kr.flip((-2, -1)), -ki.flip((-2, -1)), ke.flip((-2, -1))
    length = real.shape[dim]

    def plane(values):
        return values.movedim((3, dim), (0, 1)).reshape(values.shape[-2], length, -1)

    def restore(values):
        return values.reshape(real.shape[-2], length, real.shape[0], real.shape[3 - dim], 2).movedim((0, 1), (3, dim))

    r, i, e = plane(real), plane(imag), plane(energy)
    return restore(kr @ r - ki @ i), restore(kr @ i + ki @ r), restore(ke @ e)


def directional_energy(real, imag, kx, ky, normalization):
    energy = real.square() + imag.square()
    for rx in (False, True):
        horizontal = sweep(real, imag, energy, kx, 2, rx)
        for ry in (False, True):
            sr, si, incoherent = sweep(*horizontal, ky, 1, ry)
            vx, vy = kx[2].sum(-1), ky[2].sum(-1)
            if normalization == "global":
                variance = (vy.mean(-1) * vx.mean(-1))[None, None, None, :, None]
            else:
                vx = vx.flip(-1) if rx else vx
                vy = vy.flip(-1) if ry else vy
                variance = (vy.T[:, None, :] * vx.T[None, :, :])[None, ..., None]
            inverse_variance = variance.detach().clamp_min(1e-8).reciprocal()
            yield (sr.square() + si.square()) * inverse_variance, incoherent * inverse_variance


class InterferenceLift(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(32, 32, bias=False)
        # The scalar starts at zero. A nonzero readout lets it learn on step 1.
        nn.init.eye_(self.projection.weight)
        self.scale = nn.Parameter(torch.zeros(()))
        self.observe = nn.Identity()

    def forward(self, scan, drive, collapsed):
        with torch.autocast(drive.device.type, enabled=False):
            real, imag = (part.unflatten(-1, (32, 2)) for part in drive.float().chunk(2, -1))
            px, py = ComplexScanStage.pole_coefficients(scan, (*drive.shape[:-1], 32))
            kx, ky = axis_kernel(px, drive.shape[2]), axis_kernel(py, drive.shape[1])
            visibility = 0.0
            for coherent, incoherent in directional_energy(real, imag, kx, ky, scan.product_gain_normalization):
                visibility = visibility + ((coherent - incoherent) / (coherent + incoherent + 1e-6)).mean(-1)
            visibility = self.observe(visibility * 0.25)
            gain = 1 + self.scale * F.linear(visibility, self.projection.weight).tanh()
            output = collapsed.unflatten(-1, (2, 32, 4)) * gain[..., None, :, None]
            return output.flatten(-3).to(collapsed.dtype)
