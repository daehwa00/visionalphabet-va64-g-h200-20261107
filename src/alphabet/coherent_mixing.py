"""Complex residual mixing on the final mode axis of a collapsed scan."""

import math

import torch
from torch import Tensor, nn


class ComplexLowRankMixer(nn.Module):
    """Apply (I + U Vᴴ) x to corresponding real and imaginary mode planes."""

    def __init__(self, modes: int = 64, rank: int = 16):
        super().__init__()
        if modes < 1 or rank < 1:
            raise ValueError("modes and rank must be positive")
        self.u_real = nn.Parameter(torch.zeros(modes, rank))
        self.u_imag = nn.Parameter(torch.zeros(modes, rank))
        self.v_real = nn.Parameter(torch.randn(modes, rank) / math.sqrt(modes))
        self.v_imag = nn.Parameter(torch.randn(modes, rank) / math.sqrt(modes))

    def forward(self, real: Tensor, imag: Tensor) -> tuple[Tensor, Tensor]:
        """Use once on fused output, before memory projection or residual fusion."""
        vr, vi = self.v_real.to(real.dtype), self.v_imag.to(real.dtype)
        ur, ui = self.u_real.T.to(real.dtype), self.u_imag.T.to(real.dtype)
        down = torch.cat((torch.cat((vr, -vi), 1), torch.cat((vi, vr), 1)))
        up = torch.cat((torch.cat((ur, ui), 1), torch.cat((-ui, ur), 1)))
        dr, di = ((torch.cat((real, imag), -1) @ down) @ up).chunk(2, -1)
        return real + dr, imag + di
