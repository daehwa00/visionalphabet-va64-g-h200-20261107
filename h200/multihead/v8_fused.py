"""Torch bindings for fused Early directional observation."""

import ctypes
import os
from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=1)
def _entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V8_LIBRARY"])
    entry = library.alphabet_v8_early
    entry.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _launch(drive, poles, controls, coeff, inverse, mode, crop, bf16, compressed, outputs):
    batch, n, _, lanes, _ = drive.shape
    with torch.cuda.device(drive.device):
        stream = torch.cuda.current_stream(drive.device).cuda_stream
        tensors = tuple(v.contiguous() if v is not None else None
                        for v in (drive, poles, controls, coeff, inverse, *outputs))
        pointers = [v.data_ptr() if v is not None else None for v in tensors]
        status = _entry()(*pointers, batch, n, lanes, mode, crop, bf16, compressed, stream)
    if status:
        raise RuntimeError(f"Fused Early CUDA launch returned error {status}")


def _output(drive, crop):
    m = drive.shape[1] // 2 if crop else drive.shape[1]
    return drive.new_empty((drive.shape[0], m, m, drive.shape[-2] * 2))


@torch.library.custom_op("alphabet_v8::early_fused", mutates_args=(), device_types="cuda")
def early_fused(
    drive: Tensor, poles: Tensor, controls: Tensor, coeff: Tensor, inverse: Tensor,
    mode: int, crop: bool, bf16: bool, compressed: bool = True,
) -> Tensor:
    out = _output(drive, crop)
    _launch(drive, poles, controls, coeff, inverse, mode, crop, bf16, compressed,
            (out, None, None, None, None, None))
    return out


@early_fused.register_fake
def _fake_early(drive, poles, controls, coeff, inverse, mode, crop, bf16, compressed=True):
    return _output(drive, crop)


@torch.library.custom_op("alphabet_v8::early_fused_adjoint", mutates_args=(), device_types="cuda")
def _early_adjoint(
    drive: Tensor, poles: Tensor, controls: Tensor, coeff: Tensor, inverse: Tensor,
    upstream: Tensor, mode: int, crop: bool, bf16: bool, compressed: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    grads = tuple(torch.zeros_like(v, memory_format=torch.contiguous_format)
                  for v in (drive, poles, controls, coeff))
    _launch(drive, poles, controls, coeff, inverse, mode, crop, bf16, compressed,
            (None, upstream, *grads))
    return grads


@_early_adjoint.register_fake
def _fake_adjoint(drive, poles, controls, coeff, inverse, upstream, mode, crop, bf16, compressed):
    return tuple(torch.empty_like(v, memory_format=torch.contiguous_format)
                 for v in (drive, poles, controls, coeff))


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])
    ctx.options = inputs[5:]


def _backward(ctx, upstream):
    return (*_early_adjoint(*ctx.saved_tensors, upstream, *ctx.options), None, None, None, None, None)


early_fused.register_autograd(_backward, setup_context=_save)


@lru_cache(maxsize=1)
def _late_entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V8_LIBRARY"])
    entry = library.alphabet_v8_late
    entry.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _late_launch(query, poles, controls, mode, bf16, promote, outputs):
    batch, n, _, heads, _, _ = query.shape
    directional_grad = query.new_empty((4, *query.shape)) if outputs[1] is not None else None
    with torch.cuda.device(query.device):
        stream = torch.cuda.current_stream(query.device).cuda_stream
        tensors = tuple(v.contiguous() if v is not None else None
                        for v in (query, poles, controls, *outputs, directional_grad))
        pointers = [v.data_ptr() if v is not None else None for v in tensors]
        status = _late_entry()(*pointers, batch, n, heads, mode, bf16, promote, stream)
    if status:
        raise RuntimeError(f"Fused Late CUDA launch returned error {status}")


def _late_output(query, bf16):
    return query.new_empty((4, *query.shape[:3], 4, query.shape[-3] * 2),
                           dtype=torch.bfloat16 if bf16 else torch.float32)


@torch.library.custom_op("alphabet_v8::late_fused", mutates_args=(), device_types="cuda")
def late_fused(query: Tensor, poles: Tensor, controls: Tensor,
               mode: int, bf16: bool, promote: bool) -> Tensor:
    output = _late_output(query, bf16)
    _late_launch(query, poles, controls, mode, bf16, promote, (output, None, None, None, None))
    return output


@late_fused.register_fake
def _fake_late(query, poles, controls, mode, bf16, promote):
    return _late_output(query, bf16)


@torch.library.custom_op("alphabet_v8::late_fused_adjoint", mutates_args=(), device_types="cuda")
def _late_adjoint(
    query: Tensor, poles: Tensor, controls: Tensor, upstream: Tensor, mode: int, bf16: bool, promote: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    grads = tuple(torch.zeros_like(v, memory_format=torch.contiguous_format)
                  for v in (query, poles, controls))
    _late_launch(query, poles, controls, mode, bf16, promote, (None, upstream, *grads))
    return grads


@_late_adjoint.register_fake
def _fake_late_adjoint(query, poles, controls, upstream, mode, bf16, promote):
    return tuple(torch.empty_like(v, memory_format=torch.contiguous_format) for v in (query, poles, controls))


def _save_late(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3])
    ctx.options = inputs[3:]


def _backward_late(ctx, upstream):
    return (*_late_adjoint(*ctx.saved_tensors, upstream, *ctx.options), None, None, None)


late_fused.register_autograd(_backward_late, setup_context=_save_late)
