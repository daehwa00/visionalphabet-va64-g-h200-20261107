"""The E100 anchored observable, with optional direct scan collapse."""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn.functional import linear

from .product_scan_contracts import ProductGainNormalization

SCAN_TO_PAULI = (0, 2, 1, 3)
ObservableOrder = Literal["pre_adjoint", "direct_epilogue", "post_adjoint"]
ObservableBackend = Literal["reference", "scan", "cuda"]


def pack_pauli_directions(real: Tensor, imag: Tensor) -> Tensor:
    """Pack canonical (+x,+y), (−x,+y), (+x,−y), (−x,−y) scan slots."""
    return torch.stack(
        tuple(torch.cat((real[..., slot, :], imag[..., slot, :]), dim=-1)
              for slot in SCAN_TO_PAULI),
        dim=-2,
    )


def softnorm(real: Tensor, imag: Tensor) -> tuple[Tensor, Tensor]:
    """Apply a common SoftNorm scale to the complex modes at each pixel."""
    scale = torch.rsqrt(1 + (real.square() + imag.square()).mean(dim=-1, keepdim=True))
    return real * scale, imag * scale


def apply_complex_adjoint(values: Tensor, delta_re: Tensor, delta_im: Tensor) -> Tensor:
    """Apply the residual adjoint with one GEMM over the packed coordinates."""
    rr, ri = delta_re.float().T, delta_im.float().T
    weight = torch.cat((torch.cat((rr, ri), 1), torch.cat((-ri, rr), 1)), 0)
    values = values.float()
    return values + linear(values, weight)


def observable_components(
    states: Tensor, anchor_re: Tensor, anchor_im: Tensor, matrix_re: Tensor, matrix_im: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return the linear and quadratic terms with the archived reduction order."""
    real, imag = states.float().chunk(2, dim=-1)
    lr = (anchor_re * real + anchor_im * imag).sum(-2)
    li = (anchor_re * imag - anchor_im * real).sum(-2)
    pr, pi = real.transpose(-1, -2), imag.transpose(-1, -2)
    qr, qi = [], []
    for row in range(4):
        ore, oim = matrix_re[:, row], matrix_im[:, row]
        tr = (ore * pr - oim * pi).sum(-1)
        ti = (ore * pi + oim * pr).sum(-1)
        qr.append(pr[..., row] * tr + pi[..., row] * ti)
        qi.append(pr[..., row] * ti - pi[..., row] * tr)
    return lr, li, (qr[0] + qr[1]) + (qr[2] + qr[3]), (qi[0] + qi[1]) + (qi[2] + qi[3])


class AnchoredFullRankObservableCollapse(nn.Module):
    """Keep the E100 parameter names and trainable coordinates.

    For arbitrary complex O, H = (O + O†)/2 and K = (O − O†)/(2i).
    Keeping O's Cartesian coordinates also preserves the AdamW update and
    checkpoint layout of the archived parameterization.
    """

    def __init__(
        self, modes: int, *, order: ObservableOrder = "pre_adjoint",
        backend: ObservableBackend = "cuda",
    ) -> None:
        super().__init__()
        if modes <= 0 or order not in ("pre_adjoint", "direct_epilogue", "post_adjoint"):
            raise ValueError("expected positive modes and a supported observable order")
        if backend not in ("reference", "scan", "cuda"):
            raise ValueError("unsupported observable backend")
        self.modes = modes
        self.order = order
        self.backend = backend
        if order != "direct_epilogue":
            self.delta_re = nn.Parameter(torch.zeros(modes, modes))
            self.delta_im = nn.Parameter(torch.zeros(modes, modes))
        self.anchor_re = nn.Parameter(torch.full((4, modes), 0.25))
        self.anchor_im = nn.Parameter(torch.zeros(4, modes))
        self.observable_re = nn.Parameter(torch.zeros(modes, 4, 4))
        self.observable_im = nn.Parameter(torch.zeros(modes, 4, 4))

    def hermitian_parts(self) -> tuple[Tensor, Tensor]:
        matrix = torch.complex(self.observable_re, self.observable_im)
        return (matrix + matrix.mH) * 0.5, (matrix - matrix.mH) * (-0.5j)

    def _adjoint(self, values: Tensor) -> Tensor:
        return apply_complex_adjoint(values, self.delta_re, self.delta_im)

    def observable_parameters(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.anchor_re, self.anchor_im, self.observable_re, self.observable_im

    def components(self, states: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        with torch.autocast(states.device.type, enabled=False):
            if self.order == "pre_adjoint":
                states = self._adjoint(states)
            return observable_components(states, *self.observable_parameters())

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        """Collapse packed, Pauli-ordered states with shape [..., 4, 2*modes]."""
        from .anchored_fullrank_observable_fast import collapse, supports_collapse

        with torch.autocast(states.device.type, enabled=False):
            if self.order == "pre_adjoint":
                states = self._adjoint(states)
            if self.backend == "cuda" and supports_collapse(states, self.observable_parameters()):
                output = collapse(states, *self.observable_parameters())
            else:
                lr, li, qr, qi = observable_components(states, *self.observable_parameters())
                nr, ni = softnorm(qr, qi)
                output = torch.cat((lr + nr, li + ni), dim=-1)
            if self.order == "post_adjoint":
                output = self._adjoint(output)
            return output.chunk(2, dim=-1)

    def scan(
        self, pole_x: tuple[Tensor, Tensor, Tensor, Tensor],
        pole_y: tuple[Tensor, Tensor, Tensor, Tensor], drive: Tensor, *,
        gain_normalization: ProductGainNormalization,
        memory_policy: Literal["retain", "recompute"],
    ) -> tuple[Tensor, Tensor]:
        from .product_scan_pipeline import product_scan_anchored_packed

        direct = self.order != "pre_adjoint"
        output, fused = product_scan_anchored_packed(
            pole_x, pole_y, drive, gain_normalization=gain_normalization,
            memory_policy=memory_policy, native=self.backend != "reference",
            direct_parameters=self.observable_parameters() if direct and self.backend == "cuda"
            else (),
        )
        if fused:
            if self.order == "post_adjoint":
                with torch.autocast(drive.device.type, enabled=False):
                    output = self._adjoint(output)
            real, imag = output.chunk(2, dim=-1)
        else:
            real, imag = self(output)
        return real.to(drive.dtype), imag.to(drive.dtype)


def install_anchored_fullrank_observable_(
    model: nn.Module, *, order: ObservableOrder = "pre_adjoint",
    backend: ObservableBackend = "cuda",
) -> nn.Module:
    """Replace exactly the S3/S4 resolution-preserving PathMLPs."""
    backbone = model.backbone
    blocks = [backbone.same_resolution_blocks["14"],
              *backbone.extra_same_resolution_blocks["14"],
              backbone.same_resolution_blocks["7"]]
    if len(blocks) != 6 or any(b.feature_nr4_correlation for b in blocks):
        raise ValueError("expected six ordinary S3/S4 blocks")
    for block in blocks:
        parameter = next(block.path_collapse.parameters())
        block.path_collapse = AnchoredFullRankObservableCollapse(
            block.pole_modes, order=order, backend=backend,
        ).to(parameter)
        block.path_collapse.train(block.training)
    return model
