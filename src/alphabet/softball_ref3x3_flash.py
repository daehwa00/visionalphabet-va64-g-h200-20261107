"""SRAM-resident fixed Method A recurrence and contraction on CUDA.

Native kernels are compiled by the existing NVRTC loader on first use per
dtype and tile shape. Both the contraction-only and fused PathMLP variants
register a functional forward op and an analytical backward op. The fused
variant saves the raw drive, poles, and PathMLP parameters for recomputation.
"""

from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from .cuda_nvrtc import _CudaModule, _ensure_context

_TYPES = {torch.float32: "float", torch.bfloat16: "__nv_bfloat16", torch.float16: "__half"}


@cache
def _module(device: int, height: int, width: int, dtype: torch.dtype) -> _CudaModule:
    source = Path(__file__).with_suffix(".cu").read_text()
    source += f"\nINSTANTIATE({height}, {width}, {_TYPES[dtype]}, tile)\n"
    return _load_scan_module(device, source)


def _load_scan_module(device, source):
    from .fused_stem_ops import _compile_source

    module = _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source), device)
    for name in ("forward_tile", "forward_promoted_tile", "backward_tile"):
        module.load_function(name, 0)
    return module


def _launch(name: str, query: Tensor, axes: tuple[Tensor, ...],
            dtype: torch.dtype, buffers: tuple[Tensor, ...], *, module_factory=_module,
            pole_shape=None) -> None:
    batch, height, width, channels = query.shape
    if (height, width) not in ((7, 7), (7, 14), (14, 7), (14, 14)):
        raise ValueError("Flash-2D requires height and width in {7, 14}")
    if channels != 128 or query.dtype != torch.float32:
        raise ValueError("Flash-2D requires a normalized FP32 query with 128 channels")
    _validate_poles(axes, query.device, pole_shape)
    device = query.get_device()
    with torch.cuda.device(device):
        module = module_factory(device, height, width, dtype)
        _ensure_context(module.driver, device)
        # Keep any contiguous copies alive until the asynchronous launch.
        source = query.contiguous()
        if source.data_ptr() % 8:
            source = source.clone()
        operands = (source, *(p.contiguous() for p in axes))
        args = [ct.c_void_p(t.data_ptr()) for t in operands]
        args.append(ct.c_int(batch * height * width))
        args.extend(ct.c_void_p(t.data_ptr()) for t in buffers)
        if batch:
            module.launch(name, (batch * 32, 1, 1), (128, 1, 1), 0,
                          torch.cuda.current_stream(device).cuda_stream, args)


def _validate_poles(axes, device, shape):
    for pole in axes:
        shape_ok = pole.numel() == 32 if shape is None else (
            tuple(pole.shape) in (shape, (shape[0] * shape[1],))
        )
        if not shape_ok or pole.dtype != torch.float32 or pole.device != device:
            expected = "32 shared poles" if shape is None else str(shape)
            raise ValueError(f"Expected four FP32 pole tensors with {expected} on {device}")


def _output(query: Tensor, dtype: torch.dtype) -> Tensor:
    batch, height, width, _ = query.shape
    return query.new_empty((128, batch * height * width, 8), dtype=dtype)


@custom_op("alphabet::softball_flash_readout", mutates_args=(), device_types="cuda")
def flash_readout(query: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor,
                  dtype: torch.dtype, promote_sum: bool) -> Tensor:
    """Return the compact [mode, pixel, path] input to the original PathMLP."""
    out = _output(query, dtype)
    name = "forward_promoted_tile" if promote_sum else "forward_tile"
    _launch(name, query, (xr, xi, yr, yi), dtype, (out,))
    return out


@flash_readout.register_fake
def _fake_readout(query, xr, xi, yr, yi, dtype, promote_sum):
    return _output(query, dtype)


@custom_op("alphabet::softball_flash_backward", mutates_args=(), device_types="cuda")
def _flash_backward(query: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor,
                    dy: Tensor) -> tuple[Tensor, Tensor]:
    dq, partial = _fake_backward(query, xr, xi, yr, yi, dy)
    _launch("backward_tile", query, (xr, xi, yr, yi), dy.dtype, (dy.contiguous(), dq, partial))
    return dq, partial


@_flash_backward.register_fake
def _fake_backward(query, xr, xi, yr, yi, dy):
    return query.new_empty(query.shape), query.new_empty((query.shape[0], 32, 4))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])


def _differentiate(ctx, dy):
    query, *axes = ctx.saved_tensors
    dq, partial = _flash_backward(query, *axes, dy)
    decay = partial.sum(dim=0).unbind(dim=-1)
    return (dq, *(g.reshape_as(p) for g, p in zip(decay, axes, strict=True)), None, None)


flash_readout.register_autograd(_differentiate, setup_context=_save)


@cache
def _mlp_module(device, height, width, hidden, drive_dtype, dtype, exact, promote, threads):
    source = Path(__file__).with_suffix(".cu").read_text()
    source += Path(__file__).with_name("softball_ref3x3_epilogue.cu").read_text()
    return _load_mlp_module(
        source, device, height, width, hidden, drive_dtype, dtype, exact, promote, threads,
    )


def _load_mlp_module(source, device, height, width, hidden, drive_dtype, dtype, exact, promote,
                     threads, layout="SharedPoleLayout", *, legacy_backward=False):
    from .fused_stem_ops import _compile_source

    if legacy_backward:
        source = "#define SOFTBALL_LEGACY_BACKWARD 1\n" + source
    source += (
        f"\nEPILOGUE_LAYOUT({height}, {width}, {threads}, {hidden}, {_TYPES[drive_dtype]}, "
        f"{_TYPES[dtype]}, {str(exact).lower()}, {str(promote).lower()}, {layout})\n"
    )
    module = _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source), device)
    area = height * width
    warps = threads // 32
    slots = 11 * hidden + 2
    compact = (height, width, hidden, threads) == (14, 14, 8, 512) and exact
    if compact and dtype == torch.bfloat16 and not legacy_backward:
        row = 64 * width
        mlp = 4 * (4 + warps) * slots
        adjoint = height * row + 16 * area
        shared = (height + 6) * row + 16 * area + max(mlp, adjoint)
        shared += 64 * (area | 1)
        shared += 16 * warps
    else:
        # Scratch (q, dq, h, v, dh, pole partials), path tile, and staged weights.
        scratch = 32 * area + 3 * 64 * height * (width | 1) + 64
        shared = scratch + 4 * 32 * (area | 1) + 16 * slots
        shared += 16 * warps + (4 * warps * slots if threads > 128 else 4)
    shared = (shared + 15) // 16 * 16
    module.load_function("mlp_forward", 0)
    module.load_function("mlp_backward", shared)
    return module, shared


def _launch_mlp(operands, buffers, exact, promote, threads, backward, *,
                module_factory=_mlp_module, pole_shape=None):
    drive, *axes, wi, bi, wo, bo = operands
    batch, height, width, channels = drive.shape
    hidden = wi.shape[1]
    if (height not in (7, 14) or width not in (7, 14) or channels != 128
            or drive.dtype not in _TYPES or wi.dtype not in _TYPES
            or hidden not in (8, 16) or threads not in (64, 128, 256, 512)):
        raise ValueError("Unsupported Flash-2D PathMLP tile, precision or hidden width")
    if tuple(wi.shape) != (128, hidden, 8) or tuple(bi.shape) != (128, hidden) or (
        tuple(wo.shape) != (128, 2, hidden) or tuple(bo.shape) != (128, 2)
    ):
        raise ValueError("Expected 128 grouped 8-to-hidden-to-2 PathMLP parameters")
    _validate_poles(axes, drive.device, pole_shape)
    if any(t.device != drive.device for t in (wi, bi, wo, bo)) or any(
        p.dtype != wi.dtype for p in (bi, wo, bo)
    ):
        raise ValueError("Flash-2D PathMLP operands must share the CUDA device and expected dtype")
    if not batch:
        return
    device = drive.get_device()
    with torch.cuda.device(device):
        module, shared = module_factory(
            device, height, width, hidden, drive.dtype, wi.dtype, exact, promote, threads,
        )
        _ensure_context(module.driver, device)
        contiguous = tuple(t.contiguous() for t in (*operands, *buffers))
        args = [ct.c_void_p(t.data_ptr()) for t in contiguous]
        module.launch("mlp_backward" if backward else "mlp_forward",
                      (batch * 32, 1, 1), (threads, 1, 1), shared if backward else 0,
                      torch.cuda.current_stream(device).cuda_stream, args)


@custom_op("alphabet::softball_flash_mlp", mutates_args=(), device_types="cuda")
def flash_mlp(drive: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor, wi: Tensor,
              bi: Tensor, wo: Tensor, bo: Tensor, exact: bool, promote: bool,
              threads: int) -> Tensor:
    out = _fake_mlp(drive, xr, xi, yr, yi, wi, bi, wo, bo, exact, promote, threads)
    _launch_mlp((drive, xr, xi, yr, yi, wi, bi, wo, bo), (out,),
                exact, promote, threads, False)
    return out


@flash_mlp.register_fake
def _fake_mlp(drive, xr, xi, yr, yi, wi, bi, wo, bo, exact, promote, threads):
    return drive.new_empty((*drive.shape[:-1], 256), dtype=wi.dtype)


@custom_op("alphabet::softball_flash_mlp_backward", mutates_args=(), device_types="cuda")
def _flash_mlp_backward(drive: Tensor, xr: Tensor, xi: Tensor, yr: Tensor, yi: Tensor,
                        wi: Tensor, bi: Tensor, wo: Tensor, bo: Tensor, dy: Tensor,
                        exact: bool, promote: bool, threads: int) -> tuple[Tensor, Tensor, Tensor]:
    outputs = _fake_mlp_backward(drive, xr, xi, yr, yi, wi, bi, wo, bo, dy, exact, promote,
                                 threads)
    _launch_mlp((drive, xr, xi, yr, yi, wi, bi, wo, bo), (dy, *outputs),
                exact, promote, threads, True)
    return outputs


@_flash_mlp_backward.register_fake
def _fake_mlp_backward(drive, xr, xi, yr, yi, wi, bi, wo, bo, dy, exact, promote, threads):
    batch = drive.shape[0]
    return (
        drive.new_empty(drive.shape),
        drive.new_empty((batch, 32, 4), dtype=torch.float32),
        drive.new_empty((batch, 128, 11 * wi.shape[1] + 2), dtype=torch.float32),
    )


def _save_mlp(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:9])
    ctx.config = inputs[9:]


def _differentiate_mlp(ctx, dy):
    tensors = ctx.saved_tensors
    drive, *axes, wi, bi, wo, bo = tensors
    dx, pole_partials, mlp_partials = _flash_mlp_backward(*tensors, dy, *ctx.config)
    pole_grads = pole_partials.sum(dim=0).unbind(-1)
    hidden = wi.shape[1]
    mlp_grads = mlp_partials.sum(dim=0).split((8 * hidden, hidden, 2 * hidden, 2), dim=-1)
    return (
        dx,
        *(g.reshape_as(p) for g, p in zip(pole_grads, axes, strict=True)),
        *(g.reshape_as(p).to(p.dtype) for g, p in zip(mlp_grads, (wi, bi, wo, bo), strict=True)),
        None, None, None,
    )


flash_mlp.register_autograd(_differentiate_mlp, setup_context=_save_mlp)
