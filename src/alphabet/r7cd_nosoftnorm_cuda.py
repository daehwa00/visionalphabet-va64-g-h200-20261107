"""Autograd and fake-tensor registration for the CUDA R5-CD readout without SoftNorm."""
from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from alphabet.cuda_nvrtc import _CudaModule, _ensure_context

_TYPES = {torch.float32: "fp32", torch.bfloat16: "bf16"}
_MODES = 128
_TILE_PIXELS = 64


@cache
def _module(device: int) -> _CudaModule:
    from alphabet.fused_stem_ops import _compile_source

    source = Path(__file__).with_name("r7cd_nosoftnorm_cuda.cu").read_text()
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


@custom_op("alphabet::r7cd_nosoftnorm", mutates_args=(), device_types="cuda")
def readout(source: Tensor, weights: Tensor, epsilon: float,
            grouped: bool) -> Tensor:
    out = _fake_readout(source, weights, epsilon, grouped)
    pixels = out.numel() // (2 * _MODES)
    _launch(f"r7cd_nosoftnorm_forward_{_TYPES[source.dtype]}", source, pixels, _MODES,
            (source, weights, pixels, grouped, epsilon, out))
    return out


@readout.register_fake
def _fake_readout(source, weights, epsilon, grouped):
    spatial_batch = source.shape[1:-2] if grouped else source.shape[:-2]
    return source.new_empty((*spatial_batch, 2 * _MODES), dtype=torch.float32)


@custom_op("alphabet::r7cd_nosoftnorm_bf16_output", mutates_args=(), device_types="cuda")
def readout_bf16(source: Tensor, weights: Tensor, epsilon: float, grouped: bool) -> Tensor:
    out = _fake_bf16(source, weights, epsilon, grouped)
    pixels = out.numel() // (2 * _MODES)
    _launch("r7cd_nosoftnorm_forward_bf16_native", source, pixels, _MODES,
            (source, weights, pixels, grouped, epsilon, out))
    return out


@readout_bf16.register_fake
def _fake_bf16(source, weights, epsilon, grouped):
    spatial_batch = source.shape[1:-2] if grouped else source.shape[:-2]
    return source.new_empty((*spatial_batch, 2 * _MODES))


@custom_op("alphabet::r7cd_nosoftnorm_backward", mutates_args=(), device_types="cuda")
def _backward(source: Tensor, weights: Tensor, dy: Tensor, epsilon: float,
              grouped: bool) -> tuple[Tensor, Tensor]:
    dx, dw = _fake_backward(source, weights, dy, epsilon, grouped)
    pixels = dy.numel() // (2 * _MODES)
    tiles = (pixels + _TILE_PIXELS - 1) // _TILE_PIXELS
    partials = weights.new_empty((tiles, weights.numel()))
    suffix = "bf16_native" if dy.dtype == torch.bfloat16 else _TYPES[source.dtype]
    _launch(f"r7cd_nosoftnorm_backward_{suffix}", source, tiles, _MODES,
            (source, weights, dy.contiguous(), pixels, grouped, epsilon, dx, partials))
    _launch("r7cd_nosoftnorm_reduce", source, weights.numel() // 32, 256,
            (partials, tiles, weights.numel(), dw))
    return dx, dw


@_backward.register_fake
def _fake_backward(source, weights, dy, epsilon, grouped):
    return source.new_empty(source.shape), weights.new_empty(weights.shape)


def _save(ctx, inputs, output):
    source, weights, ctx.epsilon, ctx.grouped = inputs
    ctx.save_for_backward(source, weights)


def _differentiate(ctx, dy):
    dx, dw = _backward(*ctx.saved_tensors, dy, ctx.epsilon, ctx.grouped)
    return dx, dw, None, None


readout.register_autograd(_differentiate, setup_context=_save)
readout_bf16.register_autograd(_differentiate, setup_context=_save)


def supports(source: Tensor, parameters: tuple[Tensor, ...]) -> bool:
    return (
        source.is_cuda and source.is_contiguous() and source.dtype in _TYPES
        and 0 < source.numel() // (8 * _MODES) < 2**31
        and all(p.dtype == torch.float32 and p.device == source.device for p in parameters)
    )
