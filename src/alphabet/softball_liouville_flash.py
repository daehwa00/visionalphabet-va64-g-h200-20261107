"""Flash-2D CUDA ops for four planes of entrywise complex poles."""

from __future__ import annotations

from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from . import softball_ref3x3_flash as phase3

_POLE_SHAPE = (32, 8)


@cache
def _source(*, fused: bool) -> str:
    folder = Path(__file__).parent
    filenames = ["softball_ref3x3_flash.cu", "softball_liouville_flash.cu"]
    if fused:
        filenames.append("softball_ref3x3_epilogue.cu")
    return "\n".join((folder / name).read_text() for name in filenames)


@cache
def _scan_module(device, height, width, dtype):
    source = _source(fused=False)
    scalar = phase3._TYPES[dtype]
    source += f"\nINSTANTIATE_LAYOUT({height}, {width}, {scalar}, tile, EntryPoleLayout)\n"
    return phase3._load_scan_module(device, source)


@cache
def _mlp_module(device, height, width, hidden, drive_dtype, dtype, exact, promote, threads):
    return phase3._load_mlp_module(
        _source(fused=True), device, height, width, hidden, drive_dtype, dtype, exact, promote,
        threads, layout="EntryPoleLayout",
    )


def _partials(query):
    return query.new_empty((query.shape[0], 32, 4, 8), dtype=torch.float32)


def _pole_gradients(partials, poles):
    reduced = partials.sum(dim=0).unbind(-2)
    return tuple(g.reshape_as(p) for g, p in zip(reduced, poles, strict=True))


@custom_op("alphabet::softball_liouville_readout", mutates_args=(), device_types="cuda")
def flash_readout(query: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor,
                  dtype: torch.dtype, promote_sum: bool) -> Tensor:
    """Contract an FP32 normalized query to the mode-major PathMLP inputs."""
    out = phase3._output(query, dtype)
    name = "forward_promoted_tile" if promote_sum else "forward_tile"
    phase3._launch(name, query, (xr, xi, yr, yi), dtype, (out,),
                   module_factory=_scan_module, pole_shape=_POLE_SHAPE)
    return out


@flash_readout.register_fake
def _fake_readout(query, xr, xi, yr, yi, dtype, promote_sum):
    return phase3._output(query, dtype)


@custom_op("alphabet::softball_liouville_readout_backward", mutates_args=(), device_types="cuda")
def _readout_backward(query: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor,
                      dy: Tensor) -> tuple[Tensor, Tensor]:
    dq, partials = _fake_readout_backward(query, xr, xi, yr, yi, dy)
    phase3._launch("backward_tile", query, (xr, xi, yr, yi), dy.dtype, (dy, dq, partials),
                   module_factory=_scan_module, pole_shape=_POLE_SHAPE)
    return dq, partials


@_readout_backward.register_fake
def _fake_readout_backward(query, xr, xi, yr, yi, dy):
    return query.new_empty(query.shape), _partials(query)


def _save_query(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])


def _differentiate_query(ctx, dy):
    query, *poles = ctx.saved_tensors
    dq, partials = _readout_backward(query, *poles, dy.contiguous())
    return dq, *_pole_gradients(partials, poles), None, None


flash_readout.register_autograd(_differentiate_query, setup_context=_save_query)


@custom_op("alphabet::softball_liouville_mlp", mutates_args=(), device_types="cuda")
def flash_mlp(drive: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor, wi: Tensor,
              bi: Tensor, wo: Tensor, bo: Tensor, exact: bool, promote: bool,
              threads: int) -> Tensor:
    """Normalize the drive, scan all four directions, and run grouped PathMLP."""
    out = _fake_mlp(drive, xr, xi, yr, yi, wi, bi, wo, bo, exact, promote, threads)
    phase3._launch_mlp((drive, xr, xi, yr, yi, wi, bi, wo, bo), (out,), exact, promote,
                       threads, False, module_factory=_mlp_module, pole_shape=_POLE_SHAPE)
    return out


@flash_mlp.register_fake
def _fake_mlp(drive, xr, xi, yr, yi, wi, bi, wo, bo, exact, promote, threads):
    return phase3._fake_mlp(drive, xr, xi, yr, yi, wi, bi, wo, bo, exact, promote, threads)


@custom_op("alphabet::softball_liouville_mlp_backward", mutates_args=(), device_types="cuda")
def _mlp_backward(drive: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor, wi: Tensor,
                  bi: Tensor, wo: Tensor, bo: Tensor, dy: Tensor, exact: bool, promote: bool,
                  threads: int) -> tuple[Tensor, Tensor, Tensor]:
    outputs = _fake_mlp_backward(drive, xr, xi, yr, yi, wi, bi, wo, bo, dy, exact, promote, threads)
    phase3._launch_mlp((drive, xr, xi, yr, yi, wi, bi, wo, bo), (dy, *outputs), exact, promote,
                       threads, True, module_factory=_mlp_module, pole_shape=_POLE_SHAPE)
    return outputs


@_mlp_backward.register_fake
def _fake_mlp_backward(drive, xr, xi, yr, yi, wi, bi, wo, bo, dy, exact, promote, threads):
    return (
        drive.new_empty(drive.shape),
        _partials(drive),
        drive.new_empty((drive.shape[0], 128, 11 * wi.shape[1] + 2), dtype=torch.float32),
    )


def _differentiate_mlp(ctx, dy):
    tensors = ctx.saved_tensors
    _, *poles, wi, bi, wo, bo = tensors
    dx, pole_partials, mlp_partials = _mlp_backward(*tensors, dy, *ctx.config)
    hidden = wi.shape[1]
    mlp_grads = mlp_partials.sum(dim=0).split((8 * hidden, hidden, 2 * hidden, 2), dim=-1)
    return (
        dx, *_pole_gradients(pole_partials, poles),
        *(g.reshape_as(p).to(p.dtype) for g, p in zip(mlp_grads, (wi, bi, wo, bo), strict=True)),
        None, None, None,
    )


flash_mlp.register_autograd(_differentiate_mlp, setup_context=phase3._save_mlp)
