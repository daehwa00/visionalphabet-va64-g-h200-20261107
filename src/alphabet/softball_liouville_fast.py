"""Opt-in Flash-2D with the archived Method A, Θ and Γ+Θ pole parameterizations."""

from __future__ import annotations

import math
from types import MethodType

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .softball_liouville_flash import flash_mlp

_RELATIONSHIP_SHIFT = math.log(math.expm1(1.0))


def lindblad_damping(sigma: Tensor, eta_raw: Tensor) -> Tensor:
    """Map the two trainable coordinates to nonnegative damping."""
    return 0.5 * sigma.reshape(-1, 1) * F.softplus(eta_raw - 4.0)


def effective_poles(
    real: Tensor,
    imag: Tensor,
    theta: Tensor | None = None,
    *,
    sigma: Tensor | None = None,
    eta_raw: Tensor | None = None,
    lindblad: bool = False,
) -> tuple[Tensor, Tensor]:
    """Return the FP32 real and imaginary planes in row-major nonzero entry order.

    Coordinate zero is the reference, with fixed phase and damping offsets of
    zero. The two other coordinates have one trainable phase each and, for
    Γ+Θ, one trainable damping offset each.
    """
    real, imag = real.float().reshape(32, 1), imag.float().reshape(32, 1)
    if (sigma is None) != (eta_raw is None):
        raise ValueError("Relationship damping requires both sigma and eta_raw")
    if theta is None:
        if eta_raw is not None:
            raise ValueError("Relationship damping requires theta")
        return real.expand(-1, 8).contiguous(), imag.expand(-1, 8).contiguous()

    first, second = theta.float().unbind(-1)
    beat = first - second
    zero = torch.zeros_like(first)
    offset = torch.stack((-first, -second, first, zero, beat, second, -beat, zero), -1)
    cos, sin = offset.cos(), offset.sin()
    out_real, out_imag = real * cos - imag * sin, imag * cos + real * sin

    if eta_raw is not None:
        sigma, eta_raw = sigma.float(), eta_raw.float()
        if lindblad:
            eta = lindblad_damping(sigma, eta_raw)
        else:
            eta = 0.5 * sigma.reshape(32, 1) * (F.softplus(eta_raw + _RELATIONSHIP_SHIFT) - 1)
        first, second = eta.unbind(-1)
        pair = first + second
        attenuation = torch.stack(
            (-first, -second, -first, -2 * first, -pair, -second, -pair, -2 * second), -1,
        ).exp()
        out_real, out_imag = out_real * attenuation, out_imag * attenuation
    return out_real, out_imag


def _block_poles(scan: nn.Module, shape: tuple[int, int, int, int],
                 *, lindblad: bool = False) -> tuple[Tensor, ...]:
    horizontal, vertical = scan.pole_coefficients(shape)
    # The archived block expands each of the 32 base poles to four readout
    # modes. The recurrence uses the base pole before any readout expansion.
    h_real, h_imag = (p[..., ::4] for p in horizontal[:2])
    v_real, v_imag = (p[..., ::4] for p in vertical[:2])
    theta_h, theta_v = getattr(scan, "theta_h", None), getattr(scan, "theta_v", None)
    eta_h, eta_v = getattr(scan, "eta_raw_h", None), getattr(scan, "eta_raw_v", None)
    sigma_h, sigma_v = scan._damping_fields() if eta_h is not None else (None, None)
    return (
        *effective_poles(h_real, h_imag, theta_h, sigma=sigma_h, eta_raw=eta_h, lindblad=lindblad),
        *effective_poles(v_real, v_imag, theta_v, sigma=sigma_v, eta_raw=eta_v, lindblad=lindblad),
    )


def _forward_packed(block: nn.Module, source: Tensor) -> Tensor:
    batch, height, width, _ = source.shape
    if not (source.is_cuda and height in (7, 14) and width in (7, 14)):
        return type(block)._forward_packed(block, source)
    wi, bi, wo, bo = block.path_collapse.packed_parameters()
    if wi.shape[1] not in (8, 16):
        return type(block)._forward_packed(block, source)
    drive = block.reader(source)
    exact, threads, lindblad = block._softball_liouville_config
    poles = _block_poles(block.pole_scan, (batch, height, width, 256), lindblad=lindblad)
    promote = torch.is_autocast_enabled("cuda")
    dtype = torch.get_autocast_dtype("cuda") if promote else drive.dtype
    collapsed = flash_mlp(
        drive, *poles, *(p.to(dtype) for p in (wi, bi, wo, bo)),
        exact, promote, threads[0 if height == 7 else 1],
    )
    memory = F.linear(collapsed, block.memory_projection.weight)
    return block.post_fusion.forward_residual_packed(source, memory)


def install_softball_liouville_fast_(
    model: nn.Module,
    *,
    block_type: type[nn.Module],
    exact_rounding: bool = True,
    mlp_threads: tuple[int, int] = (128, 512),
    lindblad: bool = False,
) -> nn.Module:
    """Swap execution of six archived S3/S4 blocks while preserving their parameters.

    Pass the checkpoint builder's MatrixBlock type. The terminal and its
    optional Coherent G parameters are outside this patch.
    """
    if len(mlp_threads) != 2 or any(t not in (64, 128, 256, 512) for t in mlp_threads):
        raise ValueError("Expected two Flash-2D CTA sizes in {64, 128, 256, 512}")
    blocks = [block for block in model.modules() if isinstance(block, block_type)]
    if len(blocks) != 6 or any(block.pole_modes != 128 or block.pole_scan.modes != 32
                              for block in blocks):
        raise ValueError("Expected six Soft-Ball 3×3 blocks with 32 base poles")
    for block in blocks:
        block._softball_liouville_config = (exact_rounding, mlp_threads, lindblad)
        block._forward_packed = MethodType(_forward_packed, block)
    return model
