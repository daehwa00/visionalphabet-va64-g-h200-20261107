"""CUDA and autograd bindings for independent 4-by-4 unitary channel mixers."""

import ctypes
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from .cuda_nvrtc import _CudaModule, _ensure_context
from .fused_stem_ops import _compile_source


@cache
def _module(device):
    source = Path(__file__).with_suffix(".cu").read_text()
    module = _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source), device)
    for name in ("channel_forward", "channel_backward"):
        module.load_function(name, 0)
    return module


def _launch(name, tensors, strides=()):
    if tensors[0].shape[0] == 0:
        return
    device = tensors[0].get_device()
    with torch.cuda.device(device):
        module = _module(device)
        _ensure_context(module.driver, device)
        module.launch(name, (tensors[0].shape[0], 1, 1), (32, 1, 1), 0,
                      torch.cuda.current_stream().cuda_stream,
                      [ctypes.c_void_p(t.data_ptr()) for t in tensors] + [ctypes.c_int64(s) for s in strides])


@custom_op("alphabet::channel_cayley", mutates_args=(), device_types="cuda")
def cayley(raw: Tensor) -> tuple[Tensor, Tensor]:
    re, im = _fake(raw)
    _launch("channel_forward", (raw.contiguous(), re, im))
    return re, im


@cayley.register_fake
def _fake(raw):
    if raw.ndim != 2 or raw.shape[1] != 16 or raw.dtype != torch.float32:
        raise ValueError("Expected float32 Cayley coordinates of shape [groups, 16]")
    return tuple(raw.new_empty((raw.shape[0], 4, 4)) for _ in range(2))


@custom_op("alphabet::channel_cayley_backward", mutates_args=(), device_types="cuda")
def _back(re: Tensor, im: Tensor, gr: Tensor, gi: Tensor) -> Tensor:
    out = _fake_back(re, im, gr, gi)
    _launch("channel_backward", (re, im, gr, gi, out), (*gr.stride(), *gi.stride()))
    return out


@_back.register_fake
def _fake_back(re, im, gr, gi):
    return re.new_empty((re.shape[0], 16))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*output)


def _grad(ctx, gr, gi):
    return _back(*ctx.saved_tensors, gr, gi)


cayley.register_autograd(_grad, setup_context=_save)
