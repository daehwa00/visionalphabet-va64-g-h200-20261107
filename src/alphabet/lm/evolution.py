"""Complex zero-order hold with Selective Coherent Erase-and-Write."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .scan import affine_scan, load_cuda_scan

HALF_LIVES = (2, 8, 16, 64, 128, 512, 1024, 4096)
EXPREL_COEFFICIENTS = tuple(1 / math.factorial(k + 1) for k in range(19))


def complex_zoh(sigma, omega, delta):
    """Real-pair form of exp(lambda * delta) and complex expm1 / lambda."""
    real = -sigma * delta
    imag = omega * delta
    radius = real.exp()
    zr, zi = radius * imag.cos(), radius * imag.sin()

    magnitude_sq = real.square() + imag.square()
    small = magnitude_sq < 1e-6
    # Extend the series through |x| < 1 so the rate gradient does not
    # subtract two nearly equal terms in the closed-form quotient.
    use_series = magnitude_sq < 1.0
    numerator_re = real.expm1() * imag.cos() - 2 * (imag / 2).sin().square()
    denominator = torch.where(use_series, 1.0, sigma.square() + omega.square())
    wr = (-sigma * numerator_re + omega * zi) / denominator
    wi = (-sigma * zi - omega * numerator_re) / denominator

    square_re = real.square() - imag.square()
    square_im = 2 * real * imag
    taylor_re = delta * (1 + real / 2 + square_re / 6 + (square_re * real - square_im * imag) / 24)
    taylor_im = delta * (imag / 2 + square_im / 6 + (square_re * imag + square_im * real) / 24)
    series_x = torch.where(use_series, real, 0.0)
    series_y = torch.where(use_series, imag, 0.0)
    series_re, series_im = EXPREL_COEFFICIENTS[-1], 0.0
    for coefficient in reversed(EXPREL_COEFFICIENTS[:-1]):
        series_re, series_im = (
            coefficient + series_re * series_x - series_im * series_y,
            series_re * series_y + series_im * series_x,
        )
    wr = torch.where(use_series, delta * series_re, wr)
    wi = torch.where(use_series, delta * series_im, wi)
    return zr, zi, torch.where(small, taylor_re, wr), torch.where(small, taylor_im, wi)


class LaplaceEvolution(nn.Module):
    def __init__(self, dim, heads, poles, bottleneck, beta_max):
        super().__init__()
        rates = math.log(2) / torch.tensor(HALF_LIVES[:poles], dtype=torch.get_default_dtype())
        self.log_sigma = nn.Parameter(rates.expm1().log().expand(heads, poles).clone())
        self.omega = nn.Parameter(torch.linspace(-0.75, 0.75, poles).expand(heads, poles).clone())
        # Midpoints of symmetric bins. An odd grid's center uses a quarter-bin offset.
        count = heads * poles
        phases = (torch.arange(count, dtype=rates.dtype) + 0.5 - count / 2) * (math.pi / count)
        phases = torch.where(phases == 0, math.pi / (4 * count), phases)
        self.phi = nn.Parameter(phases.reshape(heads, poles))
        self.beta_proj = nn.Sequential(
            nn.Linear(dim, bottleneck, bias=False),
            nn.SiLU(),
            nn.Linear(bottleneck, heads * poles, bias=False),
        )
        self.beta_bias = nn.Parameter(torch.zeros(heads, poles))
        self.beta_max = beta_max
        self.reset_beta()

    def reset_beta(self):
        nn.init.zeros_(self.beta_proj[-1].weight)
        nn.init.zeros_(self.beta_bias)

    def rates(self):
        return F.softplus(self.log_sigma).clamp_min(1e-5)

    def select_beta(self, context):
        raw_beta = self.beta_proj(context).unflatten(-1, self.beta_bias.shape)
        return self.beta_max * (raw_beta + self.beta_bias).sigmoid()

    def erase_matrix(self, write, beta):
        ur, ui = (term.unsqueeze(-2) for term in write.unbind(-1))
        inv = (1 + ur.square() + ui.square()).rsqrt()
        ur, ui = ur * inv, ui * inv
        cos, sin = self.phi.cos().unsqueeze(-1), self.phi.sin().unsqueeze(-1)
        vr, vi = cos * ur - sin * ui, sin * ur + cos * ui
        beta = beta.unsqueeze(-1)
        off_diagonal = -beta * vr * vi
        return 1 - beta * vr.square(), off_diagonal, 1 - beta * vi.square()

    def scan(self, write, delta, beta):
        if (not write.is_cuda or self.log_sigma.shape[1] * write.shape[-2] > 128
                or write.shape[0] == 0 or write.shape[1] == 0):
            return affine_scan(*self(write, delta, beta))
        if not torch.compiler.is_compiling():
            load_cuda_scan()
        poles = torch.stack((self.rates(), self.omega), -1)
        return torch.ops.alphabet_lm.evolution(
            write.contiguous(), delta.contiguous(), beta.contiguous(), poles, self.phi.contiguous()
        )

    def forward(self, write, delta, beta):
        zr, zi, wr, wi = (
            term.unsqueeze(-1) for term in complex_zoh(self.rates(), self.omega, delta.unsqueeze(-1))
        )
        f00, f01, f11 = self.erase_matrix(write, beta)
        matrix = torch.stack(
            (f00 * zr + f01 * zi, -f00 * zi + f01 * zr,
             f01 * zr + f11 * zi, -f01 * zi + f11 * zr),
            dim=-1,
        ).unflatten(-1, (2, 2))
        ur, ui = (term.unsqueeze(-2) for term in write.unbind(-1))
        injection = beta[..., None, None] * torch.stack((wr * ur - wi * ui, wi * ur + wr * ui), dim=-1)
        return matrix, injection
