"""Complex zero-order hold with Quadrature Coupling."""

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


def sinc_rad(x):
    """Unnormalized radial sinc with a polynomial continuation at zero."""
    small = x.abs() < 1e-3
    square = x.square()
    taylor = 1 + square * (-1 / 6 + square * (1 / 120 - square / 5040))
    safe_x = torch.where(small, 1.0, x)
    return torch.where(small, taylor, x.sin() / safe_x)


def quadrature_coupling(ur, ui, theta1, theta2, phi):
    """Return the three independent entries of each symmetric coupling."""
    radius_sq = ur.square() + ui.square()
    denominator = radius_sq + 0.01
    difference = theta1 - theta2
    half = 0.5 * (radius_sq / denominator) * difference
    mid = theta2 + half
    scale = sinc_rad(half) * (difference / denominator)
    kc, ks = -mid.sin() * scale, mid.cos() * scale
    cos, sin = phi.cos(), phi.sin()
    vr, vi = cos * ur - sin * ui, sin * ur + cos * ui
    rr, ri, ii = vr.square(), vr * vi, vi.square()
    c, d = theta2.cos(), theta2.sin()
    return (c + kc * rr, kc * ri, c + kc * ii), (d + ks * rr, ks * ri, d + ks * ii)


def factorized_modal_write(u_base, r, A_re, A_im, poles):
    """Add a shared complex basis projected independently into each mode."""
    r_re, r_im = r.chunk(2, dim=-1)
    du_re = F.linear(r_re, A_re) - F.linear(r_im, A_im)
    du_im = F.linear(r_re, A_im) + F.linear(r_im, A_re)
    heads, channels = u_base.shape[2:4]
    residual = torch.stack((du_re, du_im), dim=-1).unflatten(-2, (heads, poles, channels))
    return u_base.unsqueeze(3) + residual


class LaplaceEvolution(nn.Module):
    def __init__(self, dim, heads, poles, bottleneck, theta_max, delta_min=1e-4, delta_max=4.0):
        super().__init__()
        rates = math.log(2) / torch.tensor(HALF_LIVES[:poles], dtype=torch.get_default_dtype())
        self.log_sigma = nn.Parameter(rates.expm1().log().expand(heads, poles).clone())
        self.omega = nn.Parameter(torch.linspace(-0.75, 0.75, poles).expand(heads, poles).clone())
        # Midpoints of symmetric bins. For odd counts, offset the zero midpoint.
        count = heads * poles
        phases = (torch.arange(count, dtype=rates.dtype) + 0.5 - count / 2) * (math.pi / count)
        phases = torch.where(phases == 0, math.pi / (4 * count), phases)
        self.phi = nn.Parameter(phases.reshape(heads, poles))
        self.control_proj = nn.Sequential(
            nn.Linear(dim, bottleneck, bias=False),
            nn.SiLU(),
            nn.Linear(bottleneck, heads * poles * 3, bias=False),
        )
        self.theta_bias = nn.Parameter(torch.empty(heads, poles, 2))
        self.delta_bias = nn.Parameter(torch.zeros(heads, poles))
        self.theta_max = theta_max
        self.delta_min = delta_min
        self.delta_max = delta_max
        self.reset_controls()

    @torch.no_grad()
    def reset_controls(self):
        nn.init.zeros_(self.control_proj[-1].weight)
        nn.init.zeros_(self.delta_bias)
        poles = self.theta_bias.shape[1]
        scale = self.theta_bias.new_tensor(
            [(1 / 3) ** (p / max(poles - 1, 1)) for p in range(poles)]
        )
        angles = scale[:, None] * self.theta_bias.new_tensor([math.pi / 3, math.pi / 6])
        self.theta_bias.copy_((angles / (self.theta_max - angles)).log())

    def rates(self):
        return F.softplus(self.log_sigma)

    def bound_delta(self, logit):
        # This weighted average gives exactly 1 at a zero logit for default bounds.
        lower = (self.delta_max - 1.0) * (-logit).sigmoid()
        upper = (1.0 - self.delta_min) * logit.sigmoid()
        return (self.delta_min * lower + self.delta_max * upper) / (lower + upper)

    def select_controls(self, context):
        raw = self.control_proj(context).unflatten(-1, (*self.delta_bias.shape, 3))
        theta = self.theta_max * (raw[..., :2] + self.theta_bias).sigmoid()
        delta = self.bound_delta(raw[..., 2] + self.delta_bias)
        return delta, theta

    def scan(self, write, delta, theta):
        if (not write.is_cuda or self.log_sigma.shape[1] * write.shape[-2] > 128
                or write.shape[0] == 0 or write.shape[1] == 0):
            return affine_scan(*self(write, delta, theta))
        if not torch.compiler.is_compiling():
            load_cuda_scan()
        poles = torch.stack((self.rates(), self.omega), -1)
        return torch.ops.alphabet_lm.evolution(
            write.contiguous(), delta.contiguous(), theta.contiguous(), poles, self.phi.contiguous()
        )

    def forward(self, write, delta, theta):
        zr, zi, wr, wi = (
            term.unsqueeze(-1) for term in complex_zoh(self.rates(), self.omega, delta)
        )
        ur, ui = write.unbind(-1)
        theta1, theta2 = (term.unsqueeze(-1) for term in theta.unbind(-1))
        (c00, c01, c11), (d00, d01, d11) = quadrature_coupling(
            ur, ui, theta1, theta2, self.phi.unsqueeze(-1)
        )
        matrix = torch.stack(
            (c00 * zr + c01 * zi, -c00 * zi + c01 * zr,
             c01 * zr + c11 * zi, -c01 * zi + c11 * zr),
            dim=-1,
        ).unflatten(-1, (2, 2))
        wr_u, wi_u = wr * ur - wi * ui, wi * ur + wr * ui
        injection = torch.stack((d00 * wr_u + d01 * wi_u, d01 * wr_u + d11 * wi_u), dim=-1)
        return matrix, injection
