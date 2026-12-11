"""Standalone scalar Born-Write operator and its CUDA adjoint.

Build v8_wavefront.cu as a shared library with nvcc and set ALPHABET_V8_LIBRARY
to its path before running. Input coordinates use split Cartesian pairs on
the last axis. The output stores directions (+,+), (-,+), (+,-), (-,-)
in physical pixel order. The optional crop selects odd direction-relative
endpoints and returns floor(N / 2) positions per axis and direction.
"""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=1)
def _entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V8_LIBRARY"])
    entry = library.alphabet_v8_scan
    entry.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _launch(u, poles, control, out, grad, du, dp, dc, mode, crop, compressed):
    precision = 2 if u.dtype == torch.float64 else int(compressed)
    batch, size, _, heads, _ = u.shape
    with torch.cuda.device(u.device):
        stream = torch.cuda.current_stream(u.device).cuda_stream
        tensors = u, poles, control, out, grad, du, dp, dc
        pointers = [value.data_ptr() if value is not None else None for value in tensors]
        result = _entry()(*pointers, batch, heads, crop, mode, size, precision, stream)
    if result:
        raise RuntimeError(f"Born-Write CUDA launch returned error {result}")


def _empty_output(u, crop):
    size = u.shape[1] // 2 if crop else u.shape[1]
    return u.new_empty((u.shape[0], size, size, u.shape[3], 4, 2))


@torch.library.custom_op("alphabet_v8::wavefront", mutates_args=(), device_types="cuda")
def wavefront(
    u: Tensor, poles: Tensor, control: Tensor, mode: int, crop: bool, compressed: bool = False
) -> Tensor:
    """Scan drives [B,N,N,H,2], poles [H,4,3,2], and controls [H,4].

    Pole order is x, y, injection. Direction-specific conjugation belongs
    to the caller. Control order is effective b, effective d, phi, tau.
    FP32 may use BF16 saved states in the adjoint when compressed is true.
    """
    if u.ndim != 5 or u.shape[1] not in (7, 14, 28, 56) or u.shape[1] != u.shape[2]:
        raise ValueError("expected [batch, size, size, heads, 2] drives at size 7, 14, 28, or 56")
    heads = u.shape[3]
    if u.shape[-1] != 2 or poles.shape != (heads, 4, 3, 2) or control.shape != (heads, 4):
        raise ValueError("drive, pole, or control shape does not match the scan layout")
    if any(value.device != u.device or value.dtype != u.dtype for value in (poles, control)):
        raise ValueError("drive, poles, and controls must have the same device and dtype")
    if u.dtype not in (torch.float32, torch.float64) or mode not in (0, 1, 2, 3):
        raise ValueError("unsupported scan precision or ablation")
    if compressed and u.dtype != torch.float32:
        raise ValueError("compressed adjoint requires an FP32 forward")
    out = _empty_output(u, crop)
    if u.numel():
        _launch(u.contiguous(), poles.contiguous(), control.contiguous(), out,
                None, None, None, None, mode, crop, compressed)
    return out


wavefront.register_fake(lambda u, poles, control, mode, crop, compressed=False: _empty_output(u, crop))


@torch.library.custom_op("alphabet_v8::wavefront_adjoint", mutates_args=(), device_types="cuda")
def _adjoint(
    u: Tensor, poles: Tensor, control: Tensor, grad: Tensor,
    mode: int, crop: bool, compressed: bool
) -> tuple[Tensor, Tensor, Tensor]:
    du, dp, dc = (torch.zeros_like(tensor, memory_format=torch.contiguous_format)
                  for tensor in (u, poles, control))
    if u.numel():
        _launch(u.contiguous(), poles.contiguous(), control.contiguous(), None,
                grad.contiguous(), du, dp, dc, mode, crop, compressed)
    return du, dp, dc


@_adjoint.register_fake
def _fake_adjoint(u, poles, control, grad, mode, crop, compressed):
    return tuple(torch.empty_like(tensor, memory_format=torch.contiguous_format)
                 for tensor in (u, poles, control))


def _save(ctx, inputs, output):
    u, poles, control, ctx.mode, ctx.crop, ctx.compressed = inputs
    ctx.save_for_backward(u, poles, control)


def _backward(ctx, grad):
    return (
        *_adjoint(*ctx.saved_tensors, grad, ctx.mode, ctx.crop, ctx.compressed),
        None, None, None,
    )


wavefront.register_autograd(_backward, setup_context=_save)
