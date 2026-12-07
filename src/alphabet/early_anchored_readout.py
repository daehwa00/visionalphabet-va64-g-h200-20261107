"""Four-path scalar observable shared by early and transition scans."""

from __future__ import annotations

import math

import torch
from torch import nn

from .bdg_nambu_readout import (
    OBSERVABLE_NORM_EPSILON,
    _inverse_radius,
    _normal,
    _sum_direction_terms,
)


class ScalarAnchoredCoherentReadout(nn.Module):
    ordered_pole_gradients = True
    requires_full_product_cells = False
    collapses_product_paths = True

    def __init__(self, modes, norm_mode="rayleigh", *, fused=True, epsilon=1e-6):
        super().__init__()
        if (
            norm_mode not in ("rayleigh", "rms", "softnorm")
            or modes <= 0
            or not math.isfinite(epsilon)
            or epsilon < 0
        ):
            raise ValueError("invalid scalar readout configuration")
        self.modes = modes
        self.norm_mode = norm_mode
        self.fused = fused
        self.fuse_scan = fused and norm_mode != "softnorm"
        self.epsilon = epsilon
        self.anchor_re = nn.Parameter(torch.full((4, modes), 0.25))
        self.anchor_im = nn.Parameter(torch.zeros_like(self.anchor_re))
        self.obs_dir = nn.Parameter(torch.full((modes * 32,), 32**-0.5))
        self.obs_dir._no_weight_decay = True
        self.obs_rho_raw = nn.Parameter(torch.zeros(modes, 1))

    def observable_parameters(self):
        direction = self.obs_dir.reshape(self.modes, 32)
        if direction.dtype != torch.float64:
            direction = direction.float()
        rho = self.obs_rho_raw.to(direction.dtype).tanh()
        limit = 1 - torch.finfo(direction.dtype).eps
        scale = rho.clamp(-limit, limit) / (
            direction.norm(dim=1, keepdim=True) + OBSERVABLE_NORM_EPSILON
        )
        re, im = (x.reshape(self.modes, 4, 4) for x in (direction * scale).chunk(2, -1))
        return self.anchor_re, self.anchor_im, re, im

    def _measure(self, paths, ar, ai, re, im):
        if paths.shape[-2:] != (4, 2 * self.modes):
            raise ValueError("expected four packed complex paths")
        if (
            self.fused
            and self.norm_mode != "softnorm"
            and 0 < paths.numel() < 2**31
            and paths.is_cuda
            and paths.is_contiguous()
            and paths.dtype in (torch.bfloat16, torch.float32)
            and self.modes in (32, 64)
            and all(p.dtype == torch.float32 and p.device == paths.device for p in (ar, ai, re, im))
        ):
            from .early_anchored_readout_fast import readout

            weights = torch.cat((ar, ai, re.flatten(1).T, im.flatten(1).T))
            return readout(paths, weights, self.epsilon, self.norm_mode == "rms")
        fields = paths if paths.dtype == torch.float64 else paths.float()
        u, v = fields.chunk(2, -1)
        lr, li = _sum_direction_terms(u, v, ar, ai, conjugate=False)
        qr, qi = _normal(u, v, re, im)
        power = (u.square() + v.square()).sum(-2)
        if self.norm_mode != "rayleigh":
            power = power.mean(-1, keepdim=True) * 0.25
        inv = _inverse_radius(power, self.epsilon)
        if self.norm_mode == "softnorm":
            qr, qi = qr * inv.square(), qi * inv.square()
            inv = (
                torch.where(power > 0, torch.where(power > 0, power, 1.0).sqrt(), 0.0)
                * (1 + (qr.square() + qi.square()).mean(-1, keepdim=True)).rsqrt()
            )
        return torch.cat((lr + qr * inv, li + qi * inv), -1).to(paths.dtype)

    def forward(self, paths):
        return self._measure(paths, *self.observable_parameters())

    def forward_packed(self, real, imag):
        return self(torch.cat((real, imag), -1)).unsqueeze(-2).chunk(2, -1)

    def scan(self, pole_x, pole_y, drive, *, coarse=False, **options):
        from .early_anchored_scan import scan, supported
        from .product_scan_contracts import gain_kind
        from .product_scan_pipeline import (
            product_scan_anchored_packed,
            run_product_scan_pipeline_packed,
        )

        idx = [0, 2, 1, 3]
        if (
            self.fuse_scan
            and all(
                p.dtype == torch.float32 and p.device == drive.device
                for p in (self.anchor_re, self.anchor_im, self.obs_dir, self.obs_rho_raw)
            )
            and supported(drive, (*pole_x, *pole_y), coarse=coarse)
        ):
            ar, ai, re, im = self.observable_parameters()
            weights = [ar[idx], ai[idx], re[:, idx][:, :, idx], im[:, idx][:, :, idx]]
            out, _ = scan(
                [*pole_x, *pole_y, drive],
                weights,
                gain_kind(options["gain_normalization"]),
                self.epsilon,
                coarse,
                self.norm_mode == "rms",
                options["memory_policy"] == "retain",
            )
            return out.chunk(2, -1)
        if coarse:
            fields, _ = run_product_scan_pipeline_packed(
                pole_x,
                pole_y,
                drive,
                epilogue="coarse",
                emit_descriptor=False,
                ordered_pole_gradients=True,
                **options,
            )
            return self(fields).chunk(2, -1)
        paths, _ = product_scan_anchored_packed(
            pole_x, pole_y, drive, ordered_pole_gradients=True, **options
        )
        # The vertical full-grid scan emits Pauli-ordered paths.
        if self.fused:
            ar, ai, re, im = self.observable_parameters()
            return self._measure(
                paths, ar[idx], ai[idx], re[:, idx][:, :, idx], im[:, idx][:, :, idx]
            ).chunk(2, -1)
        return self(paths[..., idx, :]).chunk(2, -1)
