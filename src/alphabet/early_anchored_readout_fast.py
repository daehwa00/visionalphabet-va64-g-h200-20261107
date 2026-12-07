"""Autograd and fake-tensor registration for the scalar four-path CUDA readout."""

from __future__ import annotations

import ctypes
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from .cuda_nvrtc import _CudaModule, _ensure_context

_TYPES = {torch.float32: "fp32", torch.bfloat16: "bf16"}


@cache
def _module(device: int) -> _CudaModule:
    from .fused_stem_ops import _compile_source

    source = Path(__file__).with_name("early_anchored_readout.cu").read_text()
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
            ctypes.c_void_p(arg.data_ptr())
            if isinstance(arg, Tensor)
            else ctypes.c_float(arg)
            if isinstance(arg, float)
            else ctypes.c_int(arg)
            for arg in operands
        ]
        module.launch(
            name,
            (blocks, 1, 1),
            (threads, 1, 1),
            0,
            torch.cuda.current_stream(device).cuda_stream,
            arguments,
        )


def _name(direction, x, rms):
    return f"early_{direction}_{_TYPES[x.dtype]}_{'rms' if rms else 'local'}"


@custom_op("alphabet::scalar_anchored", mutates_args=(), device_types="cuda")
def readout(x: Tensor, w: Tensor, eps: float, rms: bool) -> Tensor:
    y = _fake(x, w, eps, rms)
    m = w.size(1)
    pixels = x.numel() // (8 * m)
    _launch(_name("f", x, rms), x, pixels, m, (x, w, y, pixels, m, eps))
    return y


@readout.register_fake
def _fake(x, w, eps, rms):
    return x.new_empty((*x.shape[:-2], x.size(-1)))


@custom_op("alphabet::scalar_anchored_backward", mutates_args=(), device_types="cuda")
def _back(x: Tensor, w: Tensor, dy: Tensor, eps: float, rms: bool) -> tuple[Tensor, Tensor]:
    m = w.size(1)
    pixels = x.numel() // (8 * m)
    tiles = (pixels + 31) // 32
    dx = torch.empty_like(x)
    partials = w.new_empty((tiles, *w.shape))
    _launch(_name("b", x, rms), x, tiles, m, (x, w, dy.contiguous(), dx, partials, pixels, m, eps))
    return dx, partials.sum(0)


@_back.register_fake
def _fake_back(x, w, dy, eps, rms):
    return torch.empty_like(x), torch.empty_like(w)


def _save(ctx, inputs, output):
    x, w, ctx.eps, ctx.rms = inputs
    ctx.save_for_backward(x, w)


def _grad(ctx, dy):
    return (*_back(*ctx.saved_tensors, dy, ctx.eps, ctx.rms), None, None)


readout.register_autograd(_grad, setup_context=_save)
