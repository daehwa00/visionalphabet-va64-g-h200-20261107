"""Six fixed-source 3×3 Lindblad blocks for the IN-1K Pico recipe."""

from __future__ import annotations

from types import MethodType

import torch
from torch import Tensor, nn

from alphabet.complex_layers import ComplexLinear, semi_orthogonal_complex_linear_
from alphabet.complex_scan_stage import ComplexScanStage
from alphabet.memory_backbone import MemoryReadProjection, PathCollapse
from alphabet.phase_gated_transition import PathOnlyCollapse
from alphabet.same_resolution_depth import SameResolutionPoleScanBlock
from alphabet.softball_lindblad_unified import install_unified_lindblad_

RELATIONSHIP_PARAMETERS = ("theta_h", "theta_v", "eta_raw_h", "eta_raw_v")


def _expanded_coefficients(scan, shape):
    # The 32 base poles are shared across the four readout coordinates.
    axes = ComplexScanStage.pole_coefficients(scan, shape)
    expanded = []
    for axis in axes:
        real, imag = (p.repeat_interleave(4, -1) for p in axis[:2])
        expanded.append((real, imag, torch.ones_like(real), torch.zeros_like(real)))
    return tuple(expanded)


class SoftBallBlock(SameResolutionPoleScanBlock):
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
    install_unified_lindblad_(model, block_type=SoftBallBlock, order="post_adjoint")
