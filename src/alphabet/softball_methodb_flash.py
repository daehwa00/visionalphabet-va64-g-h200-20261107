"""CUDA dispatch and recomputing autograd for the five-entry Method B scan."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from .cuda_nvrtc import _CudaModule, _ensure_context

_TYPES = {torch.float32: "float", torch.bfloat16: "__nv_bfloat16"}
_THREADS = (64, 128, 256, 512)
FP32_READOUT = 0
BF16_READOUT = 1
PROMOTED_BF16_READOUT = 2


def shared_bytes(height, width, hidden, threads, pairs, backward):
    area = height * width
    states = 32 * height * (width | 1)
    slots = 11 * hidden + 2
    size = (16 * area + (16 * area if backward else 16)
            + 2 * states + (states if backward else 8)
            + 128 * (area | 1) + 16 * slots + 64 * (threads // 32))
    size += 4 * (threads // 32 * slots if backward and threads > 128 else 1)
    return pairs * ((size + 15) // 16 * 16)


@cache
def _module(device, height, width, hidden, drive_dtype, dtype, exact, precision, threads, pairs,
            backward):
    from .fused_stem_ops import _compile_source

    source = Path(__file__).with_name("softball_ref3x3_flash.cu").read_text()
    source += "\n#define SOFTBALL_SHARED_MLP_ONLY\n"
    source += Path(__file__).with_name("softball_ref3x3_epilogue.cu").read_text()
    source += Path(__file__).with_suffix(".cu").read_text()
    source += (
        f"\nMETHODB({height}, {width}, {hidden}, {threads}, {pairs}, "
        f"{_TYPES[drive_dtype]}, {_TYPES[dtype]}, {str(exact).lower()}, {precision})\n"
    )
    module = _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source), device)
    name = "methodb_backward" if backward else "methodb_forward"
    shared = shared_bytes(height, width, hidden, threads, pairs, backward)
    module.load_function(name, shared)
    return module, name, shared


def _launch(operands, outputs, exact, precision, threads, pairs, *, backward):
    drive, px, py, wi, bi, wo, bo = operands
    batch, height, width, channels = drive.shape
    hidden = wi.shape[1]
    if (height not in (7, 14) or width not in (7, 14) or channels != 128
            or drive.dtype not in _TYPES or wi.dtype not in _TYPES
            or precision not in (FP32_READOUT, BF16_READOUT, PROMOTED_BF16_READOUT)
            or hidden not in (8, 16) or threads not in _THREADS or pairs not in (1, 2)):
        raise ValueError("Unsupported Method B Flash-2D tile, precision or launch geometry")
    if any(t.device != drive.device for t in operands):
        raise ValueError("Method B Flash-2D operands must share one CUDA device")
    if any(p.shape != (32, 8) or p.dtype != torch.float32 for p in (px, py)):
        raise ValueError("Expected two FP32 axes with eight decay components per pair")
    if (wi.shape != (128, hidden, 8) or bi.shape != (128, hidden)
            or wo.shape != (128, 2, hidden) or bo.shape != (128, 2)
            or any(t.dtype != wi.dtype for t in (bi, wo, bo))):
        raise ValueError("Expected 128 grouped 8-to-hidden-to-2 PathMLP parameters")
    if not batch:
        return
    device = drive.get_device()
    shared_limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    # The 14x14 backward tile may exceed the per-CTA limit when packed.
    if pairs == 2 and shared_bytes(height, width, hidden, threads, pairs, backward) > shared_limit:
        pairs = 1
    with torch.cuda.device(device):
        module, name, shared = _module(
            device, height, width, hidden, drive.dtype, wi.dtype, exact, precision, threads, pairs,
            backward,
        )
        _ensure_context(module.driver, device)
        contiguous = tuple(t.contiguous() for t in (*operands, *outputs))
        args = [ct.c_void_p(t.data_ptr()) for t in contiguous]
        module.launch(name, (batch * 32 // pairs, 1, 1), (threads * pairs, 1, 1), shared,
                      torch.cuda.current_stream(device).cuda_stream, args)


@custom_op("alphabet::softball_methodb_flash", mutates_args=(), device_types="cuda")
def flash_mlp(drive: Tensor, px: Tensor, py: Tensor, wi: Tensor, bi: Tensor, wo: Tensor,
              bo: Tensor, exact: bool, precision: int, threads: int, pairs: int) -> Tensor:
    """Return the packed PathMLP output, with no global scan or hidden tensors."""
    out = _fake_mlp(drive, px, py, wi, bi, wo, bo, exact, precision, threads, pairs)
    _launch((drive, px, py, wi, bi, wo, bo), (out,), exact, precision, threads, pairs, backward=False)
    return out


@flash_mlp.register_fake
def _fake_mlp(drive, px, py, wi, bi, wo, bo, exact, precision, threads, pairs):
    return drive.new_empty((*drive.shape[:-1], 256), dtype=wi.dtype)


@custom_op("alphabet::softball_methodb_flash_backward", mutates_args=(), device_types="cuda")
def _flash_backward(drive: Tensor, px: Tensor, py: Tensor, wi: Tensor, bi: Tensor,
                    wo: Tensor, bo: Tensor, dy: Tensor, exact: bool, precision: int, threads: int,
                    pairs: int) -> tuple[Tensor, Tensor, Tensor]:
    outputs = _fake_backward(drive, px, py, wi, bi, wo, bo, dy, exact, precision, threads, pairs)
    _launch((drive, px, py, wi, bi, wo, bo), (dy, *outputs), exact, precision, threads, pairs,
            backward=True)
    return outputs


@_flash_backward.register_fake
def _fake_backward(drive, px, py, wi, bi, wo, bo, dy, exact, precision, threads, pairs):
    batch = drive.shape[0]
    return (
        drive.new_empty(drive.shape),
        drive.new_empty((batch, 32, 2, 8), dtype=torch.float32),
        drive.new_empty((batch, 128, 11 * wi.shape[1] + 2), dtype=torch.float32),
    )


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:7])
    ctx.config = inputs[7:]


def _differentiate(ctx, dy):
    drive, px, py, wi, bi, wo, bo = ctx.saved_tensors
    dx, decays, mlp = _flash_backward(drive, px, py, wi, bi, wo, bo, dy, *ctx.config)
    dpx, dpy = decays.sum(dim=0).unbind(-2)
    hidden = wi.shape[1]
    grads = mlp.sum(dim=0).split((8 * hidden, hidden, 2 * hidden, 2), dim=-1)
    return (dx, dpx, dpy,
            *(g.reshape_as(p).to(p.dtype) for g, p in zip(grads, (wi, bi, wo, bo), strict=True)),
            None, None, None, None)


flash_mlp.register_autograd(_differentiate, setup_context=_save)
