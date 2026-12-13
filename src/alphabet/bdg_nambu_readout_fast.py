"""Autograd and fake-tensor registration for the VA-Lite readout."""
from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from .cuda_nvrtc import _CudaModule, _ensure_context

_TYPES = {torch.float32: "fp32", torch.bfloat16: "bf16"}
_MODES = 128
_TILE_PIXELS = 16


@cache
def _module(device: int) -> _CudaModule:
    from .fused_stem_ops import _compile_source

    source = Path(__file__).with_name("va_lite.cu").read_text()
    compiled = _compile_source(torch.cuda.get_device_capability(device), source)
    return _CudaModule(compiled, device)


def _launch(name, reference, blocks, threads, operands):
    device = reference.get_device()
    with torch.cuda.device(device):
        module = _module(device)
        _ensure_context(module.driver, device)
        if name not in module.functions:
            module.load_function(name, 0)
        arguments = [
            ctypes.c_void_p(arg.data_ptr()) if isinstance(arg, Tensor)
            else ctypes.c_float(arg) if isinstance(arg, float) else ctypes.c_int(arg)
            for arg in operands
        ]
        module.launch(name, (blocks, 1, 1), (threads, 1, 1), 0,
                      torch.cuda.current_stream(device).cuda_stream, arguments)


def _kernel(direction, source, weights, use_bdg, norm_mode):
    if use_bdg or weights.shape != (40,128) or not norm_mode.startswith("polynomial"):
        raise ValueError("VA requires a native 40-row polynomial readout")
    return f"bdg_{direction}_lite_{norm_mode}_{_TYPES[source.dtype]}"


@custom_op("alphabet::bdg_nambu_readout", mutates_args=(), device_types="cuda")
def readout(source: Tensor, weights: Tensor, epsilon: float, use_bdg: bool,
            grouped: bool, norm_mode: str = "softnorm") -> Tensor:
    out = _fake_readout(source, weights, epsilon, use_bdg, grouped, norm_mode)
    pixels = out.numel() // (2 * _MODES)
    _launch(_kernel("forward", source, weights, use_bdg, norm_mode), source, pixels, _MODES,
            (source, weights, pixels, grouped, epsilon, out))
    return out


@readout.register_fake
def _fake_readout(source, weights, epsilon, use_bdg, grouped, norm_mode="softnorm"):
    spatial_batch = source.shape[1:-2] if grouped else source.shape[:-2]
    return source.new_empty((*spatial_batch, 2 * _MODES), dtype=source.dtype if norm_mode == "polynomial_native" else torch.float32)


@custom_op("alphabet::bdg_nambu_readout_backward", mutates_args=(), device_types="cuda")
def _backward(source: Tensor, weights: Tensor, dy: Tensor, epsilon: float, use_bdg: bool,
              grouped: bool, norm_mode: str) -> tuple[Tensor, Tensor]:
    dx, dw = _fake_backward(source, weights, dy, epsilon, use_bdg, grouped, norm_mode)
    pixels = dy.numel() // (2 * _MODES)
    tile = _TILE_PIXELS
    if norm_mode in ("polynomial", "polynomial_native"):
        tile = 64 if pixels >= 16384 else 32 if pixels >= 4096 else _TILE_PIXELS
    tiles = (pixels + tile - 1) // tile
    partials = weights.new_empty((tiles, weights.numel()))
    name = _kernel("backward", source, weights, use_bdg, norm_mode)
    if grouped and name == "bdg_backward_lite_polynomial_native_bf16":
        name = "bdg_backward_lite_polynomial_grouped_native_bf16"
    _launch(name, source, tiles, _MODES,
            (source, weights, dy.contiguous(), pixels, grouped, epsilon, dx, partials))
    _launch("bdg_lite_reduce", source, weights.numel() // 32, 256,
            (partials, tiles, weights.numel(), dw))
    return dx, dw


@_backward.register_fake
def _fake_backward(source, weights, dy, epsilon, use_bdg, grouped, norm_mode):
    return source.new_empty(source.shape), weights.new_empty(weights.shape)


def _save(ctx, inputs, output):
    source, weights, ctx.epsilon, ctx.use_bdg, ctx.grouped, ctx.norm_mode = inputs
    ctx.save_for_backward(source, weights)


def _differentiate(ctx, dy):
    dx, dw = _backward(*ctx.saved_tensors, dy, ctx.epsilon, ctx.use_bdg, ctx.grouped, ctx.norm_mode)
    return dx, dw, None, None, None, None


readout.register_autograd(_differentiate, setup_context=_save)


def supports(source: Tensor, parameters: tuple[Tensor, ...]) -> bool:
    return (
        source.is_cuda and source.is_contiguous() and source.dtype in _TYPES
        and 0 < source.numel() < 2**31
        and all(p.dtype == torch.float32 and p.device == source.device for p in parameters)
    )

