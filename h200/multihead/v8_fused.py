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
    entry.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    replay_entry = getattr(library, "alphabet_v8_early_replay", None)
    if replay_entry is not None:
        replay_entry.argtypes = entry.argtypes + [ctypes.c_void_p]
        replay_entry.restype = ctypes.c_int
    return entry, replay_entry


def _launch(drive, poles, controls, coeff, inverse, mode, crop, bf16, compressed, outputs, replay):
    batch, n, _, lanes, _ = drive.shape
    seeds = None
    if n == 56 and bf16:
        if outputs[1] is None and not crop:
            seeds = drive.new_empty((batch,lanes,4,64,2),dtype=torch.bfloat16)
        elif outputs[1] is not None and crop and compressed:
            m = n // 2
            seeds = drive.new_empty((batch,lanes,4,m,m,2),dtype=torch.bfloat16)
    with torch.cuda.device(drive.device):
        stream = torch.cuda.current_stream(drive.device).cuda_stream
        tensors = tuple(v.contiguous() if v is not None else None
                        for v in (drive, poles, controls, coeff, inverse, *outputs, seeds))
        pointers = [v.data_ptr() if v is not None else None for v in tensors]
        entry, replay_entry = _entry()
        args = (*pointers, batch, n, lanes, mode, crop, bf16, compressed, stream)
        if replay.numel() and replay_entry is not None:
            status = replay_entry(*args, replay.data_ptr())
        else:
            status = entry(*args)
    if status:
        raise RuntimeError(f"Fused Early CUDA launch returned error {status}")


def _output(drive, crop, bf16):
    m = drive.shape[1] // 2 if crop else drive.shape[1]
    return drive.new_empty((drive.shape[0], m, m, drive.shape[-2] * 2),
                           dtype=torch.bfloat16 if bf16 and not crop else drive.dtype)


def _replay_buffer(drive, bf16, compressed):
    batch, n, _, lanes, _ = drive.shape
    shape = (batch, lanes, 4, n, n, 2) if n == 56 and bf16 and compressed else (0,)
    return drive.new_empty(shape, dtype=torch.bfloat16)


@torch.library.custom_op("alphabet_v8::early_fused", mutates_args=(), device_types="cuda")
def _early_fused(
    drive: Tensor, poles: Tensor, controls: Tensor, coeff: Tensor, inverse: Tensor,
    mode: int, crop: bool, bf16: bool, compressed: bool, save_replay: bool,
) -> tuple[Tensor, Tensor]:
    out = _output(drive,crop,bf16)
    replay = _replay_buffer(drive,bf16,compressed and save_replay)
    _launch(drive,poles,controls,coeff,inverse,mode,crop,bf16,compressed,
            (out,None,None,None,None,None),replay)
    return out, replay


@_early_fused.register_fake
def _fake_early(drive,poles,controls,coeff,inverse,mode,crop,bf16,compressed,save_replay):
    return _output(drive,crop,bf16), _replay_buffer(drive,bf16,compressed and save_replay)


def early_fused(drive,poles,controls,coeff,inverse,mode,crop,bf16,compressed=True):
    return _early_fused(drive,poles,controls,coeff,inverse,mode,crop,bf16,compressed,torch.is_grad_enabled())[0]


@torch.library.custom_op("alphabet_v8::early_fused_adjoint", mutates_args=(), device_types="cuda")
def _early_adjoint(
    drive: Tensor, poles: Tensor, controls: Tensor, coeff: Tensor, inverse: Tensor,
    upstream: Tensor, replay: Tensor, mode: int, crop: bool, bf16: bool, compressed: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    grads = tuple(torch.zeros_like(v,memory_format=torch.contiguous_format) for v in (drive,poles,controls,coeff))
    _launch(drive,poles,controls,coeff,inverse,mode,crop,bf16,compressed,(None,upstream,*grads),replay)
    return grads


@_early_adjoint.register_fake
def _fake_adjoint(drive,poles,controls,coeff,inverse,upstream,replay,mode,crop,bf16,compressed):
    return tuple(torch.empty_like(v,memory_format=torch.contiguous_format) for v in (drive,poles,controls,coeff))


def _save(ctx, inputs, output):
    _, replay = output
    ctx.mark_non_differentiable(replay)
    ctx.save_for_backward(*inputs[:5], replay)
    ctx.options = inputs[5:9]


def _backward(ctx, upstream, unused):
    *inputs, replay = ctx.saved_tensors
    return (*_early_adjoint(*inputs,upstream,replay,*ctx.options),None,None,None,None,None,None)


_early_fused.register_autograd(_backward, setup_context=_save)


@lru_cache(maxsize=1)
def _late_entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V8_LIBRARY"])
    entry = library.alphabet_v8_late
    entry.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _late_launch(query, poles, controls, mode, bf16, promote, outputs):
    batch, n, _, heads, _, _ = query.shape
    with torch.cuda.device(query.device):
        stream = torch.cuda.current_stream(query.device).cuda_stream
        tensors = tuple(v.contiguous() if v is not None else None
                        for v in (query, poles, controls, *outputs))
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
