"""Pole-major Rayleigh, grouped RMS and legacy SoftNorm observables."""
from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn

from .softball_lindblad_unified import UnifiedObservable

UPPER = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
CHANNEL_RMS_EPSILON = 1e-6
OBSERVABLE_NORM_EPSILON = 1e-6
NormMode = Literal["rayleigh", "rms", "softnorm"]


def _inverse_radius(power: Tensor, epsilon: float) -> Tensor:
    denominator = power + epsilon
    # At epsilon=0 the normalized quadratic has no unique derivative at zero.
    # Choose zero for its contribution and gradient, retaining the linear anchor.
    positive = denominator > 0
    return torch.where(positive, torch.where(positive, denominator, 1.0).rsqrt(), 0.0)


def _sum_direction_terms(u, v, a, b, *, conjugate):
    return (
        (a * u + b * v).sum(-2),
        ((b * u - a * v) if conjugate else (a * v - b * u)).sum(-2),
    )


def _normal(u, v, re, im):
    u, v = u.transpose(-2, -1), v.transpose(-2, -1)
    real, imag = [], []
    for row in range(4):
        tr = (re[:, row] * u - im[:, row] * v).sum(-1)
        ti = (re[:, row] * v + im[:, row] * u).sum(-1)
        real.append(u[..., row] * tr + v[..., row] * ti)
        imag.append(u[..., row] * ti - v[..., row] * tr)
    return tuple((v0 + v1) + (v2 + v3) for v0, v1, v2, v3 in (real, imag))


def _pairing(u, v, ar, br, ai, bi):
    difference = (u.square() - v.square()).transpose(-2, -1)
    cross = (-2 * u * v).transpose(-2, -1)
    qr = (ar[:, :4] * difference + br[:, :4] * cross).sum(-1)
    qi = (ai[:, :4] * difference + bi[:, :4] * cross).sum(-1)
    for k, (i, j) in enumerate(UPPER, start=4):
        ui, uj = u[..., i, :], u[..., j, :]
        vi, vj = v[..., i, :], v[..., j, :]
        difference = math.sqrt(2) * (ui * uj - vi * vj)
        cross = -math.sqrt(2) * (ui * vj + uj * vi)
        qr = qr + (ar[:, k] * difference + br[:, k] * cross)
        qi = qi + (ai[:, k] * difference + bi[:, k] * cross)
    return qr, qi


def bogoliubov_coefficients(real: Tensor, imag: Tensor, beta_max: float = 0.7):
    """Return (cosh(beta), Re(s), Im(s)) with a finite Jacobian at zero."""
    dtype = torch.float64 if real.dtype == torch.float64 else torch.float32
    real, imag = real.to(dtype), imag.to(dtype)
    radius2 = real.square() + imag.square()
    small = radius2 < 1e-6
    # Mask before sqrt and division so their inactive backward paths are finite.
    radius = torch.where(small, 1.0, radius2).sqrt()
    beta = beta_max * torch.tanh(radius / beta_max)
    cosh = torch.where(small, 1 + 0.5 * radius2, torch.cosh(beta))
    scale = torch.where(
        small, 1 + (1 / 6 - 1 / (3 * beta_max**2)) * radius2, torch.sinh(beta) / radius
    )
    return cosh, scale * real, scale * imag


def _reference(source, channel, observable, bdg, squeeze, epsilon, unified_5x5, norm_mode):
    dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    fields = source.to(dtype).reshape(-1, 2, 32, 4).permute(2, 0, 1, 3).flatten(-2)
    re, im = (p.to(dtype) for p in channel)
    weight = torch.cat((torch.cat((re, -im), -1), torch.cat((im, re), -1)), -2)
    mixed = fields + torch.bmm(fields, weight)
    states = mixed.unflatten(-1, (2, 4)).permute(1, 2, 0, 3).reshape(source.shape)

    u, v = states.chunk(2, -1)
    if squeeze:
        c, sr, si = squeeze
        u, v = (c + sr) * u + si * v, si * u + (c - sr) * v
    if norm_mode != "softnorm":
        anchor_re, anchor_im, ore, oim = observable
        lr, li = _sum_direction_terms(u, v, anchor_re, anchor_im, conjugate=False)
        power = (u.square() + v.square()).sum(-2)
        if norm_mode == "rms":
            grouped_power = power.unflatten(-1, (32, 4)).mean(-2, keepdim=True) * 0.25
            power = grouped_power.expand(*grouped_power.shape[:-2], 32, 4).flatten(-2)
        inv = _inverse_radius(power, epsilon)
        qr, qi = _normal(u, v, ore, oim)
        return torch.cat((lr + qr * inv, li + qi * inv), -1)
    power = (u.square() + v.square()).unflatten(-1, (32, 4)).mean((-3, -2))
    nonzero = power > 0
    rms = torch.where(nonzero, torch.where(nonzero, power, 1.0).sqrt(), 0.0)
    if unified_5x5:
        inverse_rms = torch.where(power + epsilon > 0, power + epsilon, 1.0).rsqrt()
        u, v = ((part.unflatten(-1, (32, 4)) * inverse_rms.unsqueeze(-2).unsqueeze(-2))
                .flatten(-2).transpose(-1, -2) for part in (u, v))
        u = torch.cat((torch.ones_like(u[..., :1]), u), -1)
        v = torch.cat((torch.zeros_like(v[..., :1]), v), -1)
        re, im = (part.to(dtype) for part in observable)
        zr, zi = 0.0, 0.0
        for row in range(5):
            tr = (re[:, row] * u - im[:, row] * v).sum(-1)
            ti = (re[:, row] * v + im[:, row] * u).sum(-1)
            zr = zr + u[..., row] * tr + v[..., row] * ti
            zi = zi + u[..., row] * ti - v[..., row] * tr
        zr, zi = (part.unflatten(-1, (32, 4)) for part in (zr, zi))
        soft = torch.rsqrt(1 + (zr.square() + zi.square()).mean(-2)).unsqueeze(-2)
        return torch.cat(tuple((part * soft * rms.unsqueeze(-2)).flatten(-2)
                               for part in (zr, zi)), -1)
    inv = torch.where(nonzero, power + epsilon, 1.0).reciprocal().unsqueeze(-2)
    anchor_re, anchor_im, ore, oim = observable
    lr, li = _sum_direction_terms(u, v, anchor_re, anchor_im, conjugate=False)
    nr, ni = (q.unflatten(-1, (32, 4)) * inv for q in _normal(u, v, ore, oim))
    if bdg:
        cr, ci = _sum_direction_terms(u, v, *bdg[:2], conjugate=True)
        lr, li = lr + cr, li + ci
        ar, ai = (q.unflatten(-1, (32, 4)) * inv for q in _pairing(u, v, *bdg[2:]))
        qr, qi = nr + ar, ni + ai
    else:
        qr, qi = nr, ni
    outer = (rms * torch.rsqrt(1 + (qr.square() + qi.square()).mean(-2))).unsqueeze(-2)
    qr, qi = nr * outer, ni * outer
    if bdg:
        qr, qi = qr + ar * outer, qi + ai * outer
    return torch.cat((lr + qr.flatten(-2), li + qi.flatten(-2)), -1)


def _pack(channel, observable, bdg, squeeze, unified_5x5):
    # One row per coefficient, with lanes spanning consecutive poles in a channel.
    def direction_weights(p):
        return p.unflatten(-1, (32, 4)).transpose(-1, -2).flatten(1)

    def mode_weights(p):
        return p.reshape(32, 4, -1).permute(2, 1, 0).flatten(1)

    pieces = [p.permute(1, 2, 0).flatten(1) for p in channel]
    if unified_5x5:
        return torch.cat([*pieces, *(mode_weights(p) for p in observable)], 0)
    pieces.extend(direction_weights(p) for p in observable[:2])
    pieces.extend(mode_weights(p) for p in observable[2:])
    if bdg:
        pieces.extend(direction_weights(p) for p in bdg[:2])
        pieces.extend(mode_weights(p) for p in bdg[2:])
    pieces.extend(direction_weights(p) for p in squeeze)
    return torch.cat(pieces, 0)


def bdg_nambu_readout(
    source: Tensor,
    channel: tuple[Tensor, Tensor],
    observable: tuple[Tensor, ...],
    bdg: tuple[Tensor, ...] = (),
    *,
    epsilon: float = CHANNEL_RMS_EPSILON,
    grouped: bool = False,
    fused: bool = True,
    bogoliubov: tuple[Tensor, Tensor] | tuple[()] = (),
    bogoliubov_beta_max: float = 0.7,
    unified_5x5: bool = False,
    norm_mode: NormMode = "softnorm",
) -> Tensor:
    """Read post-W_pole† states, already in Pauli direction order.

    The packed layout is [..., 4, 256], with separate real/imaginary planes
    and mode index 4*p+g in each plane. The grouped layout is
    [4, ..., 4, 64], with a leading channel axis and contiguous poles.
    Supply the six Nambu tensors for R4 or the two Lie-algebra tensors for
    squeezing. With both tuples empty this is the R2 readout, or R6 when
    unified_5x5 is set and observable is a pair of 5×5 matrix planes.
    """
    if source.shape[-2:] != (4, 64 if grouped else 256) or (
        grouped and (source.ndim < 3 or source.size(0) != 4)
    ):
        raise ValueError("Invalid direction or mode layout for the readout")
    if epsilon < 0 or not math.isfinite(epsilon):
        raise ValueError("epsilon must be finite and nonnegative")
    if norm_mode not in ("rayleigh", "rms", "softnorm"):
        raise ValueError("Invalid observable normalization mode")
    if norm_mode != "softnorm" and (bdg or unified_5x5):
        raise ValueError("Rayleigh and RMS require the anchored four-state quadratic")
    if unified_5x5 and (bdg or bogoliubov):
        raise ValueError("The unified five-state observable replaces the BdG and squeezing sectors")
    expected = ((32, 4, 4),) * 2
    expected += ((128, 5, 5),) * 2 if unified_5x5 else ((4, 128),) * 2 + ((128, 4, 4),) * 2
    if bogoliubov:
        if bdg:
            raise ValueError("Bogoliubov squeezing requires the lean path")
        if not math.isfinite(bogoliubov_beta_max) or bogoliubov_beta_max <= 0:
            raise ValueError("bogoliubov_beta_max must be finite and positive")
        expected += ((4, 128),) * 2
    if bdg:
        expected += ((4, 128),) * 2 + ((128, 10),) * 4
    parameters = (*channel, *observable, *bdg, *bogoliubov)
    if tuple(p.shape for p in parameters) != expected:
        raise ValueError("Invalid channel, anchor, or quadratic parameter shapes")
    with torch.autocast(source.device.type, enabled=False):
        squeeze = bogoliubov_coefficients(*bogoliubov, bogoliubov_beta_max) if bogoliubov else ()
        if fused and source.is_cuda:
            from .bdg_nambu_readout_fast import readout, supports

            if supports(source, parameters):
                weights = _pack(channel, observable, bdg, squeeze, unified_5x5)
                if norm_mode == "softnorm":
                    return readout(source, weights, epsilon, len(bdg) != 0, grouped)
                return readout(source, weights, epsilon, len(bdg) != 0, grouped, norm_mode)
        if grouped:
            source = source.movedim(0, -1).reshape(*source.shape[1:-2], 4, 256)
        return _reference(source, channel, observable, bdg, squeeze, epsilon, unified_5x5, norm_mode)


class _GroupedResidualPoleMix(torch.autograd.Function):
    """Accumulate the pole product in FP32 and store the selected output precision."""

    @staticmethod
    def forward(ctx, paths, weight, tile, fp32_output):
        from .grouped_pole_gemm import grouped_pole_residual

        source = paths.reshape(4, -1, 64)
        rounded = weight.bfloat16()
        from .early_nambu_scan import is_hopper
        ctx.hopper = is_hopper(paths.device)
        if ctx.hopper:
            from .grouped_pole_gemm import hopper_grouped_pole_residual as grouped_pole_residual
        ctx.save_for_backward(source, rounded)
        ctx.tile = tile or source.shape[1]
        ctx.path_shape = paths.shape
        return grouped_pole_residual(source, rounded, False, fp32_output).reshape_as(paths)

    @staticmethod
    def backward(ctx, grad):
        from .grouped_pole_gemm import grouped_pole_residual

        if ctx.hopper:
            from .grouped_pole_gemm import hopper_grouped_pole_residual as grouped_pole_residual
        source, weight = ctx.saved_tensors
        dy = grad.reshape_as(source)
        block = ctx.tile
        dw = torch.stack([
            torch.bmm(
                source[g].reshape(-1, block, 64).transpose(1, 2),
                dy[g].reshape(-1, block, 64).bfloat16(),
                out_dtype=torch.float32,
            ).sum(0)
            for g in range(4)
        ])
        dx = grouped_pole_residual(dy, weight.transpose(1, 2), True)
        return dx.reshape(ctx.path_shape), dw, None, None


class BdGNambuReadout(UnifiedObservable):
    """Channel-equilibrated readout for the unified Lindblad blocks.

    `unified_5x5` replaces the linear/quadratic split with one anchored
    measurement. `direction_magnitude` factors the entire 5×5 matrix in
    that mode and the joint quadratic sector in the legacy modes.
    """

    def __init__(self, order="pre_adjoint", backend="cuda", *, adjoint_precision="bf16",
                 fused_norm=True, use_bdg=True, bogoliubov_squeezing: bool = False,
                 bogoliubov_beta_max: float = 0.7, unified_5x5: bool = False,
                 direction_magnitude: bool | None = None, rho_max: float | None = None,
                 norm_mode: NormMode = "softnorm", fused_readout: bool = True):
        if order != "pre_adjoint":
            raise ValueError("The channel readout requires the pre-adjoint order")
        if unified_5x5 and bogoliubov_squeezing:
            raise ValueError("The unified five-state observable uses unsqueezed fields")
        use_bdg = use_bdg and not unified_5x5
        if norm_mode not in ("rayleigh", "rms", "softnorm"):
            raise ValueError("Invalid observable normalization mode")
        if direction_magnitude is None:
            direction_magnitude = norm_mode != "softnorm"
        if norm_mode != "softnorm":
            if not direction_magnitude:
                raise ValueError("Rayleigh and RMS modules require direction–magnitude observables")
            if unified_5x5:
                raise ValueError("Rayleigh and RMS require the anchored four-state quadratic")
            use_bdg = False
        if bogoliubov_squeezing and use_bdg:
            raise ValueError("Bogoliubov squeezing requires use_bdg=False")
        if not math.isfinite(bogoliubov_beta_max) or bogoliubov_beta_max <= 0:
            raise ValueError("bogoliubov_beta_max must be finite and positive")
        super().__init__(order, backend, adjoint_precision=adjoint_precision, fused_norm=fused_norm)
        self.channel_rms_epsilon = CHANNEL_RMS_EPSILON
        self.norm_mode = norm_mode
        self.fused_readout = fused_readout
        self.use_bdg = use_bdg
        self.unified_5x5 = unified_5x5
        self.direction_magnitude = direction_magnitude
        self.bogoliubov_squeezing = bogoliubov_squeezing
        self.bogoliubov_beta_max = bogoliubov_beta_max
        self.channel_delta_re = nn.Parameter(torch.zeros(32, 4, 4))
        self.channel_delta_im = nn.Parameter(torch.zeros_like(self.channel_delta_re))
        if use_bdg:
            self.conj_anchor_re = nn.Parameter(torch.zeros_like(self.anchor_re))
            self.conj_anchor_im = nn.Parameter(torch.zeros_like(self.anchor_im))
            self.anom_ar = nn.Parameter(torch.zeros(128, 10))
            self.anom_br = nn.Parameter(torch.zeros_like(self.anom_ar))
            self.anom_ai = nn.Parameter(torch.zeros_like(self.anom_ar))
            self.anom_bi = nn.Parameter(torch.zeros_like(self.anom_ar))
        if bogoliubov_squeezing:
            self.bogoliubov_re = nn.Parameter(torch.zeros_like(self.anchor_re))
            self.bogoliubov_im = nn.Parameter(torch.zeros_like(self.anchor_re))
        self.rho_max = (2.0 if unified_5x5 else 1.5 if use_bdg else 1.0) if rho_max is None else rho_max
        if not math.isfinite(self.rho_max) or self.rho_max <= 0:
            raise ValueError("rho_max must be finite and positive")
        if norm_mode == "rayleigh" and direction_magnitude and self.rho_max > 1:
            raise ValueError("Rayleigh direction–magnitude requires rho_max <= 1")
        if unified_5x5:
            del self.anchor_re, self.anchor_im
            matrix = torch.zeros(128, 5, 5)
            matrix[:, 0, 1:] = 0.25
            self.observable_re = nn.Parameter(matrix)
            self.observable_im = nn.Parameter(torch.zeros_like(matrix))
        if direction_magnitude:
            self._init_direction_magnitude()

    def _init_direction_magnitude(self):
        if self.unified_5x5 and self.rho_max <= 0.5:
            raise ValueError("The unified direction–magnitude initialization requires rho_max > 0.5")
        if self.unified_5x5:
            direction = torch.stack((self.observable_re.detach() * 2, self.observable_im.detach()), -1)
            rho_initial = math.atanh(0.5 / self.rho_max)
        else:
            coordinates = 72 if self.use_bdg else 32
            direction = torch.full((128, coordinates), 1 / math.sqrt(coordinates))
            rho_initial = 0.0
        del self.observable_re, self.observable_im
        if self.use_bdg:
            del self.anom_ar, self.anom_br, self.anom_ai, self.anom_bi
        self._direction_shape = direction.shape
        # The optimizer builders group 1-D parameters at zero decay. Keep the
        # per-mode magnitudes as a column so they enter standard AdamW decay.
        self.obs_dir = nn.Parameter(direction.flatten())
        self.obs_dir._no_weight_decay = True
        self.obs_rho_raw = nn.Parameter(torch.full((128, 1), rho_initial))

    def no_weight_decay(self) -> set[str]:
        return {"obs_dir"} if self.direction_magnitude else set()

    def _magnitude(self, dtype):
        rho = self.rho_max * self.obs_rho_raw.to(dtype).tanh()
        if self.norm_mode == "rayleigh":
            limit = 1.0 - torch.finfo(dtype).eps
            rho = rho.clamp(-limit, limit)
        return rho

    def _quadratic_parameters(self):
        if not self.direction_magnitude:
            return self.observable_re, self.observable_im
        direction = self.obs_dir.reshape(self._direction_shape)
        if direction.dtype != torch.float64:
            direction = direction.float()
        flat = direction.flatten(1)
        norm = torch.linalg.vector_norm(flat, dim=-1, keepdim=True)
        rho = self._magnitude(direction.dtype)
        effective = flat * (rho / (norm + OBSERVABLE_NORM_EPSILON))
        if self.unified_5x5:
            return effective.reshape(self._direction_shape).unbind(-1)
        normal = tuple(part.reshape(128, 4, 4) for part in effective[:, :32].split(16, dim=-1))
        return (*normal, *effective[:, 32:].split(10, dim=-1)) if self.use_bdg else normal

    def observable_parameters(self):
        matrix = self._quadratic_parameters()[:2]
        return matrix if self.unified_5x5 else (self.anchor_re, self.anchor_im, *matrix)

    def hermitian_parts(self):
        re, im = self._quadratic_parameters()[:2]
        matrix = torch.complex(re, im)
        return (matrix + matrix.mH) * 0.5, (matrix - matrix.mH) * (-0.5j)

    def nambu_parameters(self):
        if self.use_bdg:
            if self.direction_magnitude:
                return (self.conj_anchor_re, self.conj_anchor_im, *self._quadratic_parameters()[2:])
            return (self.conj_anchor_re, self.conj_anchor_im,
                    self.anom_ar, self.anom_br, self.anom_ai, self.anom_bi)
        return ()

    def _pack_anchored_direction(self):
        # Reconstruct directly in coefficient/channel/pole order for the CUDA reader.
        direction = self.obs_dir.reshape(32, 4, 32)
        scale = self._magnitude(direction.dtype).reshape(32, 4) / (
            direction.norm(dim=-1) + OBSERVABLE_NORM_EPSILON
        )
        matrix = direction.permute(2, 1, 0) * scale.T
        return torch.cat([
            *(p.permute(1, 2, 0).flatten(1) for p in (self.channel_delta_re, self.channel_delta_im)),
            *(p.reshape(4, 32, 4).transpose(1, 2).flatten(1) for p in (self.anchor_re, self.anchor_im)),
            matrix.flatten(1),
        ])

    def from_pole_mixed(self, states, *, grouped=False):
        if (self.norm_mode != "softnorm" and self.direction_magnitude and self.fused_readout
                and self.backend == "cuda" and not self.bogoliubov_squeezing and states.is_cuda):
            from .bdg_nambu_readout_fast import readout, supports
            parameters = (self.channel_delta_re, self.channel_delta_im, self.anchor_re,
                          self.anchor_im, self.obs_dir, self.obs_rho_raw)
            valid_layout = states.shape[-2:] == (4, 64 if grouped else 256) and (
                not grouped or (states.ndim >= 3 and states.size(0) == 4)
            )
            if (valid_layout and math.isfinite(self.channel_rms_epsilon)
                    and self.channel_rms_epsilon >= 0 and supports(states, parameters)):
                with torch.autocast("cuda", enabled=False):
                    return readout(states, self._pack_anchored_direction(), self.channel_rms_epsilon,
                                   False, grouped, self.norm_mode)
        squeeze = (self.bogoliubov_re, self.bogoliubov_im) if self.bogoliubov_squeezing else ()
        with torch.autocast(states.device.type, enabled=False):
            matrix = self._quadratic_parameters()
        observable = matrix if self.unified_5x5 else (self.anchor_re, self.anchor_im, *matrix[:2])
        bdg = ((self.conj_anchor_re, self.conj_anchor_im, *matrix[2:])
               if self.use_bdg and self.direction_magnitude else self.nambu_parameters())
        return bdg_nambu_readout(
            states, (self.channel_delta_re, self.channel_delta_im),
            observable, bdg,
            epsilon=self.channel_rms_epsilon, grouped=grouped,
            fused=self.backend == "cuda" and self.fused_readout,
            bogoliubov=squeeze, bogoliubov_beta_max=self.bogoliubov_beta_max,
            unified_5x5=self.unified_5x5, norm_mode=self.norm_mode,
        )

    def forward(self, states):
        with torch.autocast(states.device.type, enabled=False):
            return self.from_pole_mixed(self._adjoint(states)).chunk(2, -1)

    def collapse_grouped(self, paths):
        with torch.autocast(paths.device.type, enabled=False):
            grouped = paths.reshape(4, -1, 64)
            tile = self._mixer_tile(grouped.shape[1], paths.device)
            output = getattr(self, "experimental_pole_output", None)
            if (output is not None and paths.is_cuda and paths.dtype == torch.bfloat16
                    and self.adjoint_precision == "bf16"):
                from .early_nambu_scan import is_hopper, is_rtx4090
                enabled = (grouped.shape[1] in (25088, 100352, 401408) and is_rtx4090(paths.device)) or (
                    is_hopper(paths.device) and paths.shape[1] in (512, 1024, 2048)
                )
            else:
                enabled = False
            if enabled:
                mixed = _GroupedResidualPoleMix.apply(paths, self._mixer_weight(), tile, output == "fp32" or is_hopper(paths.device))
            else:
                mixed = self._mix_grouped(grouped, tile).reshape_as(paths)
            return self.from_pole_mixed(mixed, grouped=True)
