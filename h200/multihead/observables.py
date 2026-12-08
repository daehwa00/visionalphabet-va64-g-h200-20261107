"""Add residual observables at the output of the certified grouped scan."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def unpack(fields, grouped):
    # Return channel, pixel, path, head for the real and imaginary planes.
    if grouped:
        return fields.reshape(4, -1, 4, 2, 32).float().unbind(3)
    planes = fields.reshape(-1, 4, 2, 32, 4).float().unbind(2)
    return tuple(plane.permute(3, 0, 1, 2) for plane in planes)


def unit_rms(real, imag, axis):
    scale = torch.rsqrt((real.square() + imag.square()).mean(axis, keepdim=True) + 1e-6)
    return real * scale, imag * scale


def identity_depthwise(layer):
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, 0, 1, 1] = 1


def zero_projection(layer):
    with torch.no_grad():
        layer.weight.zero_()
        if layer.bias is not None:
            layer.bias.zero_()


class Router(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.dwconv = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.down = nn.Linear(width, 32)
        self.up = nn.Linear(32, 128)
        identity_depthwise(self.dwconv)
        zero_projection(self.up)

    def logits(self, source):
        normalized = F.rms_norm(source.float(), (self.width,), eps=1e-6)
        context = self.dwconv(normalized.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.up(F.silu(self.down(context))).float().unflatten(-1, (32, 4))


class QueryResidual(nn.Module):
    def __init__(self, width, generator, *, complementary):
        super().__init__()
        self.router = Router(width)
        self.complementary = complementary
        # MCO stores only the allowed coefficients. Axis 1 is the output channel.
        shape = (5 if complementary else 4, 4, 32, 4)
        self.delta_re = nn.Parameter(torch.randn(shape, generator=generator) * 0.5)
        self.delta_im = nn.Parameter(torch.randn(shape, generator=generator) * 0.5)
        self.lambda_scale = nn.Parameter(torch.zeros(32))

    def weights(self, source):
        return self.router.logits(source).softmax(-1)

    @staticmethod
    def anomalous(real, imag):
        # Divide the coherence square by the positive population product.
        # Normalize across the four paths before projecting the new basis.
        g0r, g1r, g2r, _ = real.unbind(0)
        g0i, g1i, g2i, _ = imag.unbind(0)
        product = ((g1r.square() + g1i.square()) * (g2r.square() + g2i.square()) + 1e-12).sqrt()
        return unit_rms((g0r.square() - g0i.square()) / product, (2 * g0r * g0i) / product, 1)

    def complementary_residual(self, real, imag, alpha):
        ar, ai = self.anomalous(real, imag)
        g0r, g1r, g2r, s12r = real.unbind(0)
        g0i, g1i, g2i, s12i = imag.unbind(0)
        g0r, g0i = unit_rms(g0r, g0i, 1)
        g1r, g1i = unit_rms(g1r, g1i, 1)
        g2r, g2i = unit_rms(g2r, g2i, 1)
        s12r, s12i = unit_rms(s12r, s12i, 1)
        rr, ri = 0.0, 0.0
        for index, (basis, zr, zi) in enumerate((
            (0, g0r, g0i), (1, g1r, g1i), (1, g2r, g2i), (2, s12r, s12i), (3, ar, ai),
        )):
            dr = self.delta_re[index].transpose(-1, -2)
            di = self.delta_im[index].transpose(-1, -2)
            weight = alpha[basis][None]
            zr, zi = zr.unsqueeze(0), zi.unsqueeze(0)
            rr = rr + (dr[:, None] * zr + di[:, None] * zi).sum(2) * weight
            ri = ri + (dr[:, None] * zi - di[:, None] * zr).sum(2) * weight
        return rr * self.lambda_scale, ri * self.lambda_scale

    def query_residual(self, real, imag, alpha):
        inv_rms = torch.rsqrt((real.square() + imag.square()).mean(2) + 1e-6)

        def mix(delta):
            d0, d1, d2, d3 = delta.transpose(-1, -2).unsqueeze(2).unbind(0)
            a0, a1, a2, a3 = (weight[:, None, :] for weight in alpha)
            return d0 * a0 + d1 * a1 + d2 * a2 + d3 * a3

        dr, di = mix(self.delta_re), mix(self.delta_im)
        scale = inv_rms * self.lambda_scale
        return (dr * real + di * imag).sum(2) * scale, (dr * imag - di * real).sum(2) * scale

    def forward(self, source, fields, collapsed, *, grouped):
        alpha = self.weights(source)
        alpha_flat = alpha.reshape(-1, 32, 4).to(fields.dtype).float().unbind(-1)
        real, imag = unpack(fields, grouped)
        if self.complementary:
            rr, ri = self.complementary_residual(real, imag, alpha_flat)
        else:
            rr, ri = self.query_residual(real, imag, alpha_flat)
        residual = torch.stack((rr, ri), dim=1).permute(2, 1, 3, 0).reshape(*alpha.shape[:-2], 256)
        return collapsed + residual.to(collapsed.dtype)


class CrossHeadCoherentObs(nn.Module):
    def __init__(self, width, rank, generator):
        super().__init__()
        self.rank = rank
        for name in ("a_re", "a_im", "b_re", "b_im"):
            coordinate = torch.empty(4, rank, 32).normal_(std=1 / math.sqrt(32), generator=generator)
            setattr(self, name, nn.Parameter(coordinate))
        self.out_proj = nn.Linear((4 if rank == 8 else 2) * 4 * rank, width, bias=False)
        zero_projection(self.out_proj)

    def features(self, fields, grouped):
        with torch.autocast(fields.device.type, enabled=False):
            real, imag = unit_rms(*unpack(fields, grouped), 2)
            re = torch.cat((self.a_re, self.b_re), dim=1)
            im = torch.cat((self.a_im, self.b_im), dim=1)
            weights = torch.cat((torch.cat((re, -im), -1), torch.cat((im, re), -1)), dim=1)
            state = torch.cat((real, imag), -1).permute(0, 3, 1, 2).flatten(2)
            ar, br, ai, bi = torch.bmm(weights, state).unflatten(-1, (-1, 4)).chunk(4, dim=1)
            ar, ai = unit_rms(ar, ai, -1)
            br, bi = unit_rms(br, bi, -1)
            terms = ((ar * br + ai * bi).mean(-1), (ar * bi - ai * br).mean(-1))
            if self.rank == 8:
                terms += ((ar * br - ai * bi).mean(-1), (ar * bi + ai * br).mean(-1))
            return torch.cat(tuple(term.flatten(0, 1).transpose(0, 1) for term in terms), -1)

    def forward(self, fields, memory, *, grouped):
        features = self.features(fields, grouped).reshape(*memory.shape[:-1], -1)
        return memory + self.out_proj(features.to(memory.dtype))

    @torch.no_grad()
    def off_diagonal_ratio(self):
        a, b = torch.complex(self.a_re, self.a_im), torch.complex(self.b_re, self.b_im)
        ratios = {}
        for name, matrix in (("relative_phase", a.mH @ b), ("phase_sum", a.mT @ b)):
            power = matrix.abs().square()
            off_diagonal = power.sum() - power.diagonal(dim1=-2, dim2=-1).sum()
            ratios[name] = float(off_diagonal / power.sum().clamp_min(1e-12))
        return ratios
