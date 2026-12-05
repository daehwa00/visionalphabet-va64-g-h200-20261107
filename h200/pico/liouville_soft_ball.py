"""Six fixed-source 3×3 Liouville blocks for the IN-1K Pico recipe."""

from __future__ import annotations

import math
from types import MethodType

import torch
from torch import Tensor, nn

from alphabet.complex_layers import ComplexLinear, semi_orthogonal_complex_linear_
from alphabet.complex_scan_stage import ComplexScanStage
from alphabet.memory_backbone import MemoryReadProjection, PathCollapse
from alphabet.phase_gated_transition import PathOnlyCollapse
from alphabet.product_scan_reference import bidirectional_product_scan_reference
from alphabet.same_resolution_depth import SameResolutionPoleScanBlock
from alphabet.softball_liouville_fast import _block_poles, install_softball_liouville_fast_

EXACT_ROUNDING = True
RELATIONSHIP_PARAMETERS = ("theta_h", "theta_v", "eta_raw_h", "eta_raw_v")


def _expanded_coefficients(scan, shape):
    # The 32 base poles are shared across the four readout coordinates.
    axes = ComplexScanStage.pole_coefficients(scan, shape)
    expanded = []
    for axis in axes:
        real, imag = (p.repeat_interleave(4, -1) for p in axis[:2])
        expanded.append((real, imag, torch.ones_like(real), torch.zeros_like(real)))
    return tuple(expanded)


def _sweep(real: Tensor, imag: Tensor, decay_real: Tensor, decay_imag: Tensor) -> Tensor:
    decay_real, decay_imag = decay_real.flatten(), decay_imag.flatten()
    pole = (decay_real, decay_imag, torch.ones_like(decay_real), torch.zeros_like(decay_imag))
    return torch.stack(bidirectional_product_scan_reference(pole, (real, imag)))


class SoftBallBlock(SameResolutionPoleScanBlock):
    def _forward_packed(self, source: Tensor) -> Tensor:
        # Portable fallback for CPU and spatial sizes outside the Flash-2D tiles.
        drive = self.reader(source)
        batch, height, width, _ = drive.shape
        u = torch.complex(*drive.float().chunk(2, -1)).unflatten(-1, (32, 2))
        u = u * torch.rsqrt(1 + u.abs().square().sum(-1, keepdim=True))
        anchor = torch.cat((torch.ones_like(u[..., :1]), u), -1)
        vector = anchor / math.sqrt(2)
        entries = 0.5 * (anchor.unsqueeze(-1) * anchor.conj().unsqueeze(-2))
        entries = entries.flatten(-2)[..., 1:].flatten(-2)
        xr, xi, yr, yi = _block_poles(self.pole_scan, (batch, height, width, 256))
        horizontal = _sweep(entries.real, entries.imag, xr, xi)
        vertical = _sweep(
            horizontal[::2].transpose(2, 3).flatten(0, 1),
            horizontal[1::2].transpose(2, 3).flatten(0, 1),
            yr,
            yi,
        )
        states = torch.complex(vertical[::2], vertical[1::2])
        states = states.reshape(4, batch, width, height, 32, 8).permute(1, 3, 2, 0, 4, 5)
        matrix = torch.cat((torch.zeros_like(states[..., :1]), states), -1).unflatten(-1, (3, 3))
        vector = vector.unsqueeze(-3)
        response = 2 * (matrix * vector.unsqueeze(-2)).sum(-1)
        response = response - vector.abs().square().sum(-1, keepdim=True) * vector
        readout = torch.cat((response, states[..., 4:5]), -1).flatten(-2)
        packed = torch.cat((readout.real, readout.imag), -1).to(drive.dtype)
        memory = self.memory_projection(self.path_collapse(packed))
        return self.post_fusion.forward_residual_packed(source, memory)

    def forward(self, source: Tensor, imag: Tensor | None = None):
        if imag is None:
            return self._forward_packed(source)
        return self._forward_packed(torch.cat((source, imag), dim=-1)).chunk(2, dim=-1)


def install(model: nn.Module) -> None:
    backbone = model.backbone
    blocks = (
        backbone.same_resolution_blocks["14"],
        *backbone.extra_same_resolution_blocks["14"],
        backbone.same_resolution_blocks["7"],
    )
    if len(blocks) != 6:
        raise ValueError("Expected five Stage 3 blocks and one Stage 4 block")
    for block in blocks:
        block.__class__ = SoftBallBlock
        block.pole_modes = 128
        block.path_collapse = PathCollapse(PathOnlyCollapse(128, path_hidden=4))
        projection = ComplexLinear(128, block.modes)
        semi_orthogonal_complex_linear_(projection)
        block.memory_projection = MemoryReadProjection(projection)

        scan = block.pole_scan
        for name, value in list(scan.named_parameters(recurse=False)):
            setattr(scan, name, nn.Parameter(value.detach()[1::2].clone()))
        scan.modes = 32
        scan.pole_coefficients = MethodType(_expanded_coefficients, scan)
        for name in RELATIONSHIP_PARAMETERS:
            setattr(scan, name, nn.Parameter(torch.zeros(32, 2)))
    install_softball_liouville_fast_(
        model, block_type=SoftBallBlock, exact_rounding=EXACT_ROUNDING,
    )
