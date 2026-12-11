"""Selective complex zero-order hold and bounded rank-one feedback."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .scan import affine_scan, load_cuda_scan

HALF_LIVES = (2, 8, 16, 64, 128, 512, 1024, 4096)


def complex_zoh(sigma, omega, delta):
    """Real-pair form of exp(lambda * delta) and complex expm1 / lambda."""
    real = -sigma * delta
    imag = omega * delta
    radius = real.exp()
    zr, zi = radius * imag.cos(), radius * imag.sin()

    numerator_re = real.expm1() * imag.cos() - 2 * (imag / 2).sin().square()
    denominator = sigma.square() + omega.square()
    wr = (-sigma * numerator_re + omega * zi) / denominator
    wi = (-sigma * zi - omega * numerator_re) / denominator

    square_re = real.square() - imag.square()
    square_im = 2 * real * imag
    small = (real.square() + imag.square()) < 1e-6
    taylor_re = delta * (1 + real / 2 + square_re / 6 + (square_re * real - square_im * imag) / 24)
    taylor_im = delta * (imag / 2 + square_im / 6 + (square_re * imag + square_im * real) / 24)
    return zr, zi, torch.where(small, taylor_re, wr), torch.where(small, taylor_im, wi)


class LaplaceEvolution(nn.Module):
    def __init__(self, heads, poles, eta):
        super().__init__()
        rates = math.log(2) / torch.tensor(HALF_LIVES[:poles])
        self.log_sigma = nn.Parameter(rates.expm1().log().expand(heads, poles).clone())
        self.omega = nn.Parameter(torch.linspace(-0.75, 0.75, poles).expand(heads, poles).clone())
        self.b_raw = nn.Parameter(torch.zeros(heads))
        self.d_raw = nn.Parameter(torch.zeros(heads))
        phases = (torch.arange(heads) + 0.5) * (math.pi / heads) - math.pi / 2
        self.phi = nn.Parameter(torch.where(phases == 0, math.pi / (4 * heads), phases))
        self.eta = eta

    def rates(self):
        return F.softplus(self.log_sigma).clamp_min(1e-5)

    def coefficients(self, write):
        ur, ui = write.unbind(-1)
        inv = (1 + ur.square() + ui.square()).rsqrt()
        ur, ui = ur * inv, ui * inv
        cos, sin = self.phi.cos()[:, None], self.phi.sin()[:, None]
        vr, vi = cos * ur - sin * ui, sin * ur + cos * ui
        b, d = self.b_raw.tanh()[:, None], 0.5 * self.d_raw.tanh()[:, None]
        kr, ki = b * ur + d * vr, b * ui + d * vi
        a, c = 1 + kr * vr, ki * vr
        e, f = kr * vi, 1 + ki * vi

        # The conformal factor of R(z) cancels from the norm ratio. The
        # anti-conformal part is zero at identity and uses the zero subgradient.
        norm = (
            torch.linalg.vector_norm(torch.stack((a + f, c - e), -1), dim=-1)
            + torch.linalg.vector_norm(torch.stack((a - f, c + e), -1), dim=-1)
        ) * 0.5
        return a, e, c, f, norm

    def scan(self, write, delta):
        if not write.is_cuda or self.log_sigma.shape[1] * write.shape[-2] > 128 or write.shape[1] == 0:
            return affine_scan(*self(write, delta))
        if not torch.compiler.is_compiling():
            load_cuda_scan()
        poles = torch.stack((self.rates(), self.omega), -1)
        feedback = torch.stack((self.b_raw.tanh(), 0.5 * self.d_raw.tanh(), self.phi), -1)
        return torch.ops.alphabet_lm.evolution(write.contiguous(), delta.contiguous(), poles, feedback, self.eta)

    def forward(self, write, delta):
        sigma = self.rates()
        delta = delta.unsqueeze(-1)
        zr, zi, wr, wi = (term.unsqueeze(-1) for term in complex_zoh(sigma, self.omega, delta))
        a, e, c, f, norm = (term.unsqueeze(-2) for term in self.coefficients(write))
        cap = 1.0 if self.eta == 1.0 else ((1 - self.eta) * sigma * delta).exp().unsqueeze(-1)
        scale = torch.where(norm > cap, cap / norm.clamp_min(1e-12), 1.0)
        a, e, c, f = a * scale, e * scale, c * scale, f * scale
        matrix = torch.stack(
            (a * zr + e * zi, -a * zi + e * zr, c * zr + f * zi, -c * zi + f * zr),
            dim=-1,
        ).unflatten(-1, (2, 2))
        ur, ui = (term.unsqueeze(-2) for term in write.unbind(-1))
        injection = torch.stack((wr * ur - wi * ui, wi * ur + wr * ui), dim=-1)
        return matrix, injection
