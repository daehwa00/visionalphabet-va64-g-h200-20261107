"""Opt-in Flash-2D execution for the archived Soft-Ball Method B blocks."""

from __future__ import annotations

from types import MethodType

import torch
from torch import Tensor, nn

from .softball_methodb_flash import (
    BF16_READOUT,
    FP32_READOUT,
    PROMOTED_BF16_READOUT,
    flash_mlp,
)
from .softball_ref3x3_fast import _Magnitude


def scan_coefficients(real: Tensor, imag: Tensor) -> Tensor:
    """Form paired real decays from the reference's 64 poles on one axis."""
    real, imag = real.reshape(32, 2), imag.reshape(32, 2)
    radius = _Magnitude.apply(real, imag).sqrt()
    a, b = (real / radius).unbind(-1)
    c, d = (imag / radius).unbind(-1)
    return torch.stack((a, c, b, d, _Magnitude.apply(a, c).square(),
                        _Magnitude.apply(b, d).square(), a*b + c*d, c*b - a*d), -1)


def _forward_packed(block: nn.Module, source: Tensor) -> Tensor:
    original, exact, threads, pairs = block._softball_methodb_config
    b, h, w, _ = source.shape
    cast = torch.is_autocast_enabled("cuda")
    if (not source.is_cuda or h not in (7, 14) or w not in (7, 14)
            or source.dtype not in (torch.float32, torch.bfloat16)
            or (cast and torch.get_autocast_dtype("cuda") != torch.bfloat16)):
        return original(block, source)
    drive = block.reader(source)
    axes = block.pole_scan.pole_coefficients((b, h, w, 64))
    poles = tuple(scan_coefficients(*axis[:2]) for axis in axes)
    wi, bi, wo, bo = block.path_collapse.packed_parameters()
    dtype = torch.bfloat16 if cast else drive.dtype
    precision = FP32_READOUT
    if cast or drive.dtype == torch.bfloat16:
        differentiated = torch.is_grad_enabled() and (
            drive.requires_grad or any(p.requires_grad for p in poles)
        )
        precision = BF16_READOUT if differentiated else PROMOTED_BF16_READOUT
    tile = 0 if h == 7 else 1
    collapsed = flash_mlp(drive, *poles, *(p.to(dtype) for p in (wi, bi, wo, bo)),
                          exact, precision, threads[tile], pairs[tile])
    memory = block.memory_projection(collapsed)
    return block.post_fusion.forward_residual_packed(source, memory)


def install_softball_methodb_fast_(
    model: nn.Module, *, block_type: type[nn.Module], variant: str = "flash_mlp",
    exact_rounding: bool = True, mlp_threads: tuple[int, int] = (128, 512),
    pole_pairs_per_cta: tuple[int, int] = (1, 1),
) -> nn.Module:
    """Install on the reference MatrixBlocks with their existing parameters.

    Both launch tuples are indexed by the tile height (7, 14). Each pole-pair
    subgroup packs two internal poles and all five Hermitian entries.
    """
    if variant != "flash_mlp":
        raise ValueError(f"Unknown Method B execution variant {variant!r}")
    if len(mlp_threads) != 2 or any(t not in (64, 128, 256, 512) for t in mlp_threads):
        raise ValueError("Expected two per-pair thread counts in {64, 128, 256, 512}")
    if len(pole_pairs_per_cta) != 2 or any(p not in (1, 2) for p in pole_pairs_per_cta):
        raise ValueError("Expected two pole-pair group counts in {1, 2}")
    blocks = [block for block in model.modules() if isinstance(block, block_type)]
    if not blocks or any(
        block.pole_modes != 128 or block.pole_scan.modes != 64
        or block.path_collapse.packed_parameters()[0].shape[1] not in (8, 16)
        for block in blocks
    ):
        raise ValueError("Expected fixed Method B blocks with 64 internal poles and 128 readout modes")
    for block in blocks:
        original = type(block)._forward_packed
        block._softball_methodb_config = (original, exact_rounding, mlp_threads, pole_pairs_per_cta)
        block._forward_packed = MethodType(_forward_packed, block)
    return model
