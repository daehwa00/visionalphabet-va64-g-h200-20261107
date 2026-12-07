"""NVRTC launch and autograd for the two unified Soft-Ball readout orders."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from .cuda_nvrtc import _CudaModule, _ensure_context
from .softball_ref3x3_flash import _TYPES


@cache
def _source():
    parent = Path(__file__).parent
    return (
        "#define UNIFIED_NVRTC\n"
        + (parent / "softball_ref3x3_flash.cu").read_text()
        + "\n"
        + (parent / "softball_lindblad_unified_flash.cu").read_text()
    )


def kernel_spec(
    height, width, dtype, jump, direct, backward, promote, threads=None, grad=None, grouped=False
):
    """Return the specialization macro and exact dynamic shared memory per CTA."""
    area = height * width
    if threads is None:
        threads = _threads(height, width, dtype, jump, direct, backward)
    item = 4 if dtype == torch.float32 else 2
    paths = 32 * area * item if direct else item
    horizontal = max(1024, 64 * area) if backward else 64 * area
    size = (16 * area + horizontal + paths + 15) // 16 * 16
    size += 16 * area + 64 * area + max(8, ((height - 1) // 2) * width * 64) if backward else 16 + 8 + 8
    size = (size + 15) // 16 * 16
    if threads == 512 and direct and not backward:
        size += 72 * area

    def flag(value: bool) -> str:
        return str(value).lower()

    definition = (
        f"UNIFIED_KERNEL_THREADS({height}, {width}, {threads}, {_TYPES[dtype]}, "
        f"{flag(jump)}, {flag(direct)}, "
        f"{flag(backward)}, {flag(promote)}, unified_tile)"
    )
    if grad is not None:
        definition = (
            f"UNIFIED_KERNEL_NORM({height}, {width}, {threads}, {_TYPES[dtype]}, "
            f"{_TYPES[grad]}, {flag(jump)}, {flag(promote)}, unified_tile)"
        )
    if grouped:
        definition = (
            f"UNIFIED_KERNEL_GROUPED({height}, {width}, {threads}, {_TYPES[dtype]}, "
            f"{flag(jump)}, {flag(backward)}, {flag(promote)}, unified_tile)"
        )
    return definition, size


@cache
def _module(
    device, height, width, dtype, jump, direct, backward, promote, threads, grad=None, grouped=False, narrow=False, cache_inputs=True
):
    from .fused_stem_ops import _compile_source

    definition, shared = kernel_spec(
        height, width, dtype, jump, direct, backward, promote, threads, grad, grouped
    )
    source = _source() + "\n" + definition + "\n"
    if narrow:
        source = "#define UNIFIED_NARROW_OFFSETS\n" + source
    capability = torch.cuda.get_device_capability(device)
    if (
        capability >= (8, 0)
        and shared + 12 * height * width + 256 <= torch.cuda.get_device_properties(device).shared_memory_per_block_optin
        and cache_inputs and dtype == torch.bfloat16 and grouped and backward and promote
        and not jump
    ):
        source = "#define UNIFIED_CACHE_GROUPED_INPUTS\n" + source
        shared += 12 * height * width
    if grouped and not backward and not direct and not jump and promote and dtype == torch.bfloat16:
        area = height * width
        packed_bytes = 32 * area * 2
        limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
        if capability >= (8, 0) and area * 8 % 16 == 0 and shared + packed_bytes + 256 <= limit:
            source = "#define UNIFIED_VECTOR_STORE\n" + source
            shared += packed_bytes
    module = _CudaModule(_compile_source(capability, source), device)
    module.load_function("unified_tile", shared)
    return module, shared


def _launch(
    drive,
    x,
    y,
    weights,
    outputs,
    upstream,
    grads,
    jump,
    direct,
    backward,
    promote,
    *,
    norm_grad=None,
    grouped=False,
):
    batch, height, width, channels = drive.shape
    if (
        not (0 < height <= 16 and 0 < width <= 16)
        or channels != 128
        or drive.dtype not in _TYPES
    ):
        raise ValueError("Expected at most sixteen rows and columns and 128 Cartesian drive channels")
    if any(
        tuple(p.shape) != (32, 9, 2) or p.dtype != torch.float32 or p.device != drive.device
        for p in (x, y)
    ):
        raise ValueError("Expected FP32 [32,9,2] transfers on the drive device")
    if direct and any(
        tuple(p.shape) != shape or p.dtype != torch.float32 or p.device != drive.device
        for p, shape in zip(weights, ((4, 128), (4, 128), (128, 4, 4), (128, 4, 4)), strict=True)
    ):
        raise ValueError("Expected FP32 Cartesian observable weights on the drive device")
    if batch == 0:
        return
    device = drive.get_device()
    if grouped:
        threads = 128 if backward or 8 * max(height, width) <= 64 else 256
    else:
        threads = _threads(height, width, drive.dtype, jump, direct, backward)
    # 1024 readout components per pixel bound both input and output offsets.
    multi_pass_adjoint = grouped and backward and height * width > threads
    narrow = multi_pass_adjoint and batch * height * width * 1024 < 2**31
    with torch.cuda.device(device):
        module, shared = _module(
            device,
            height,
            width,
            drive.dtype,
            jump,
            direct,
            backward,
            promote,
            threads,
            norm_grad,
            grouped,
            narrow,
            # Wide addresses and cached amplitudes compete with the live scan history.
            not multi_pass_adjoint or narrow,
        )
        _ensure_context(module.driver, device)
        buffers = (
            *(t.contiguous() if t is not None else None for t in (drive, x, y, *weights)),
            *outputs,
            *(t.contiguous() if t is not None and not grouped else t for t in upstream),
            *grads,
        )
        args = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in buffers]
        module.launch(
            "unified_tile",
            (batch * 32, 1, 1),
            (threads, 1, 1),
            shared,
            torch.cuda.current_stream(device).cuda_stream,
            args,
        )


_NONE3 = (None, None, None)
_NONE4 = (*_NONE3, None)


def _threads(height, width, dtype, jump, direct, backward):
    area = height * width
    if area <= 128:
        return 128
    if dtype == torch.bfloat16 and direct and not jump:
        return 512
    return 256


def _pole_partials(drive):
    return drive.new_empty((drive.shape[0], 32, 2, 9, 2), dtype=torch.float32)


@custom_op("alphabet::softball_unified_readout", mutates_args=(), device_types="cuda")
def flash_readout(drive: Tensor, x: Tensor, y: Tensor, jump: bool, promote: bool) -> Tensor:
    out = _fake_readout(drive, x, y, jump, promote)
    _launch(drive, x, y, _NONE4, (out, None, None), _NONE3, _NONE3, jump, False, False, promote)
    return out


@flash_readout.register_fake
def _fake_readout(drive, x, y, jump, promote):
    return drive.new_empty((*drive.shape[:-1], 4, 256))


@custom_op("alphabet::softball_unified_readout_backward", mutates_args=(), device_types="cuda")
def _readout_backward(
    drive: Tensor, x: Tensor, y: Tensor, dout: Tensor, jump: bool, promote: bool
) -> tuple[Tensor, Tensor]:
    dd, dp = _fake_readout_backward(drive, x, y, dout, jump, promote)
    _launch(
        drive, x, y, _NONE4, _NONE3, (dout, None, None), (dd, dp, None), jump, False, True, promote
    )
    return dd, dp


@_readout_backward.register_fake
def _fake_readout_backward(drive, x, y, dout, jump, promote):
    return drive.new_empty(drive.shape), _pole_partials(drive)


def _save(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-2])
    ctx.options = inputs[-2:]


def _readout_adjoint(ctx, dout):
    dd, da = _readout_backward(*ctx.saved_tensors, dout, *ctx.options)
    return dd, *da.sum(dim=0).unbind(dim=1), None, None


flash_readout.register_autograd(_readout_adjoint, setup_context=_save)


@custom_op("alphabet::softball_unified_grouped_readout", mutates_args=(), device_types="cuda")
def flash_grouped_readout(drive: Tensor, x: Tensor, y: Tensor, jump: bool, promote: bool) -> Tensor:
    output = _fake_grouped_readout(drive, x, y, jump, promote)
    _launch(
        drive,
        x,
        y,
        _NONE4,
        (output, None, None),
        _NONE3,
        _NONE3,
        jump,
        False,
        False,
        promote,
        grouped=True,
    )
    return output


@flash_grouped_readout.register_fake
def _fake_grouped_readout(drive, x, y, jump, promote):
    return drive.new_empty((4, 64, *drive.shape[:-1], 4)).movedim(1, -1)


@custom_op("alphabet::softball_unified_grouped_backward", mutates_args=(), device_types="cuda")
def _grouped_backward(
    drive: Tensor, x: Tensor, y: Tensor, upstream: Tensor, jump: bool, promote: bool
) -> tuple[Tensor, Tensor]:
    dx, da = _fake_readout_backward(drive, x, y, upstream, jump, promote)
    _launch(
        drive,
        x,
        y,
        _NONE4,
        _NONE3,
        (upstream, None, None),
        (dx, da, None),
        jump,
        False,
        True,
        promote,
        grouped=True,
    )
    return dx, da


_grouped_backward.register_fake(_fake_readout_backward)


def _grouped_adjoint(ctx, upstream):
    upstream = upstream.movedim(-1, 1).contiguous().movedim(1, -1)
    dx, da = _grouped_backward(*ctx.saved_tensors, upstream, *ctx.options)
    return dx, *da.sum(dim=0).unbind(dim=1), None, None


flash_grouped_readout.register_autograd(_grouped_adjoint, setup_context=_save)


@custom_op("alphabet::softball_unified_components", mutates_args=(), device_types="cuda")
def flash_components(
    drive: Tensor,
    x: Tensor,
    y: Tensor,
    ar: Tensor,
    ai: Tensor,
    ore: Tensor,
    oim: Tensor,
    jump: bool,
    promote: bool,
) -> tuple[Tensor, Tensor]:
    linear, quadratic = _fake_components(drive, x, y, ar, ai, ore, oim, jump, promote)
    _launch(
        drive,
        x,
        y,
        (ar, ai, ore, oim),
        (None, linear, quadratic),
        _NONE3,
        _NONE3,
        jump,
        True,
        False,
        promote,
    )
    return linear, quadratic


@flash_components.register_fake
def _fake_components(drive, x, y, ar, ai, ore, oim, jump, promote):
    shape = (256, *drive.shape[:-1])
    return tuple(drive.new_empty(shape, dtype=torch.float32).movedim(0, -1) for _ in range(2))


@custom_op("alphabet::softball_unified_components_backward", mutates_args=(), device_types="cuda")
def _components_backward(
    drive: Tensor,
    x: Tensor,
    y: Tensor,
    ar: Tensor,
    ai: Tensor,
    ore: Tensor,
    oim: Tensor,
    dl: Tensor,
    dq: Tensor,
    jump: bool,
    promote: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    grads = _fake_components_backward(drive, x, y, ar, ai, ore, oim, dl, dq, jump, promote)
    _launch(
        drive, x, y, (ar, ai, ore, oim), _NONE3, (None, dl, dq), grads, jump, True, True, promote
    )
    return grads


@_components_backward.register_fake
def _fake_components_backward(drive, x, y, ar, ai, ore, oim, dl, dq, jump, promote):
    return (
        drive.new_empty(drive.shape),
        _pole_partials(drive),
        drive.new_empty((drive.shape[0], 128, 20, 2), dtype=torch.float32),
    )


def _components_adjoint(ctx, dl, dq):
    grads = _components_backward(*ctx.saved_tensors, dl, dq, *ctx.options)
    return (*_unpack_adjoint(grads, ctx.saved_tensors[3:]), None, None)


def _unpack_adjoint(grads, weights):
    dd, da, dw = grads
    ar, ai, ore, oim = weights
    dr, di = dw.sum(dim=0).unbind(dim=-1)
    return (
        dd,
        *da.sum(dim=0).unbind(dim=1),
        dr[:, :4].T.reshape_as(ar),
        di[:, :4].T.reshape_as(ai),
        dr[:, 4:].reshape_as(ore),
        di[:, 4:].reshape_as(oim),
    )


flash_components.register_autograd(_components_adjoint, setup_context=_save)


@cache
def _norm_module(device, dtype, backward, reduce):
    from .fused_stem_ops import _compile_source

    flag = str(backward).lower()
    source = _source() + f"\nUNIFIED_SOFTNORM({_TYPES[dtype]}, {flag}, norm_tile)\n"
    if reduce:
        source = _source() + f"\nUNIFIED_NORM_REDUCE({_TYPES[dtype]}, norm_tile)\n"
    module = _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source), device)
    module.load_function("norm_tile", 0)
    return module


def _launch_norm(linear, quadratic, upstream, output, dl, dq, dtype, *, backward, reduce=False):
    pixels = quadratic.numel() // 256
    if not pixels:
        return
    device = quadratic.get_device()
    with torch.cuda.device(device):
        module = _norm_module(device, dtype, backward, reduce)
        _ensure_context(module.driver, device)
        packed = quadratic.movedim(-1, 0).contiguous()
        other = upstream.contiguous() if backward else linear.movedim(-1, 0).contiguous()
        buffers = (
            (None, packed, other, None, dl, dq)
            if backward
            else (other, packed, None, output, None, None)
        )
        args = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in buffers]
        args.append(ct.c_int(pixels))
        module.launch(
            "norm_tile",
            ((pixels + 7) // 8, 1, 1),
            (128, 1, 1),
            0,
            torch.cuda.current_stream(device).cuda_stream,
            args,
        )


@custom_op("alphabet::softball_unified_softnorm", mutates_args=(), device_types="cuda")
def flash_softnorm(linear: Tensor, quadratic: Tensor, dtype: torch.dtype) -> Tensor:
    output = _fake_softnorm(linear, quadratic, dtype)
    _launch_norm(linear, quadratic, None, output, None, None, dtype, backward=False)
    return output


@flash_softnorm.register_fake
def _fake_softnorm(linear, quadratic, dtype):
    return quadratic.new_empty(quadratic.shape, dtype=dtype)


@custom_op("alphabet::softball_unified_softnorm_backward", mutates_args=(), device_types="cuda")
def _softnorm_backward(quadratic: Tensor, upstream: Tensor) -> tuple[Tensor, Tensor]:
    dl, dq = _fake_softnorm_backward(quadratic, upstream)
    _launch_norm(None, quadratic, upstream, None, dl, dq, upstream.dtype, backward=True)
    return dl, dq


@_softnorm_backward.register_fake
def _fake_softnorm_backward(quadratic, upstream):
    return quadratic.new_empty(quadratic.shape), quadratic.new_empty(quadratic.shape)


def _save_softnorm(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])


def _softnorm_adjoint(ctx, upstream):
    return (*_softnorm_backward(ctx.saved_tensors[0], upstream), None)


flash_softnorm.register_autograd(_softnorm_adjoint, setup_context=_save_softnorm)


@custom_op("alphabet::softball_unified_normalized_components", mutates_args=(), device_types="cuda")
def flash_normalized_components(
    drive: Tensor,
    x: Tensor,
    y: Tensor,
    ar: Tensor,
    ai: Tensor,
    ore: Tensor,
    oim: Tensor,
    jump: bool,
    promote: bool,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    linear, quadratic = _fake_components(drive, x, y, ar, ai, ore, oim, jump, promote)
    output = _fake_softnorm(linear, quadratic, dtype)
    _launch(
        drive,
        x,
        y,
        (ar, ai, ore, oim),
        (None, linear, quadratic),
        _NONE3,
        _NONE3,
        jump,
        True,
        False,
        promote,
    )
    _launch_norm(linear, quadratic, None, output, None, None, dtype, backward=False)
    return output, quadratic


@flash_normalized_components.register_fake
def _fake_normalized_components(drive, x, y, ar, ai, ore, oim, jump, promote, dtype):
    linear, quadratic = _fake_components(drive, x, y, ar, ai, ore, oim, jump, promote)
    return _fake_softnorm(linear, quadratic, dtype), quadratic


@custom_op("alphabet::softball_unified_normalized_backward", mutates_args=(), device_types="cuda")
def _normalized_backward(
    drive: Tensor,
    x: Tensor,
    y: Tensor,
    ar: Tensor,
    ai: Tensor,
    ore: Tensor,
    oim: Tensor,
    quad: Tensor,
    upstream: Tensor,
    jump: bool,
    promote: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    grads = _fake_normalized_backward(drive, x, y, ar, ai, ore, oim, quad, upstream, jump, promote)
    stats = quad.new_empty((*quad.shape[:-1], 2))
    upstream = upstream.contiguous()
    _launch_norm(
        None, quad, upstream, None, stats, None, upstream.dtype, backward=True, reduce=True
    )
    _launch(
        drive,
        x,
        y,
        (ar, ai, ore, oim),
        (None, None, quad),
        (upstream, stats, None),
        grads,
        jump,
        True,
        True,
        promote,
        norm_grad=upstream.dtype,
    )
    return grads


@_normalized_backward.register_fake
def _fake_normalized_backward(drive, x, y, ar, ai, ore, oim, quad, upstream, jump, promote):
    return _fake_components_backward(drive, x, y, ar, ai, ore, oim, None, None, jump, promote)


def _save_normalized(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:7], output[1])
    ctx.options = inputs[7:9]
    ctx.mark_non_differentiable(output[1])
    ctx.set_materialize_grads(False)


def _normalized_adjoint(ctx, upstream, unused):
    grads = _normalized_backward(*ctx.saved_tensors, upstream, *ctx.options)
    return (*_unpack_adjoint(grads, ctx.saved_tensors[3:7]), None, None, None)


flash_normalized_components.register_autograd(_normalized_adjoint, setup_context=_save_normalized)


@cache
def _collapse_grouped_module(device, dtype, backward, residual=False):
    from .fused_stem_ops import _compile_source

    parent = Path(__file__).parent
    entry = "UNIFIED_GROUPED_RESIDUAL" if residual else "UNIFIED_GROUPED_COLLAPSE"
    source = (
        "#define UNIFIED_GROUPED_NVRTC\n"
        + (parent / "anchored_fullrank_observable.cu").read_text()
        + "\n"
        + (parent / "softball_lindblad_unified_grouped.cu").read_text()
        + f"\n{entry}({_TYPES[dtype]}, {str(backward).lower()}, grouped_collapse)\n"
    )
    module = _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source), device)
    module.load_function("grouped_collapse", 0)
    return module


def _launch_grouped_collapse(
    fields, weights, upstream, out, dx, partials, dtype, backward, *, residual=None, gemm_grad=None
):
    pixels = fields.numel() // 1024
    if not pixels:
        return
    tile = 16 if backward else (4 if residual is not None else 1)
    device = fields.get_device()
    with torch.cuda.device(device):
        module = _collapse_grouped_module(device, dtype, backward, residual is not None)
        _ensure_context(module.driver, device)
        inputs = (fields, *weights, upstream)
        buffers = (*(t.contiguous() if t is not None else None for t in inputs), out, dx, partials)
        args = [ct.c_void_p(t.data_ptr() if t is not None else 0) for t in buffers]
        args.append(ct.c_int(pixels))
        if residual is not None:
            args += [
                ct.c_void_p(residual.data_ptr()),
                ct.c_void_p(gemm_grad.data_ptr() if gemm_grad is not None else 0),
            ]
        module.launch(
            "grouped_collapse",
            ((pixels + tile - 1) // tile, 1, 1),
            (128, 1, 1),
            0,
            torch.cuda.current_stream(device).cuda_stream,
            args,
        )


@custom_op("alphabet::softball_unified_grouped_collapse", mutates_args=(), device_types="cuda")
def flash_grouped_collapse(
    fields: Tensor,
    ar: Tensor,
    ai: Tensor,
    re: Tensor,
    im: Tensor,
    dtype: torch.dtype,
) -> Tensor:
    out = _fake_grouped_collapse(fields, ar, ai, re, im, dtype)
    _launch_grouped_collapse(fields, (ar, ai, re, im), None, out, None, None, dtype, False)
    return out


@flash_grouped_collapse.register_fake
def _fake_grouped_collapse(fields, ar, ai, re, im, dtype):
    return fields.new_empty((*fields.shape[1:-2], 256), dtype=dtype)


@custom_op("alphabet::softball_unified_grouped_collapse_back", mutates_args=(), device_types="cuda")
def _grouped_collapse_back(
    fields: Tensor,
    ar: Tensor,
    ai: Tensor,
    re: Tensor,
    im: Tensor,
    upstream: Tensor,
) -> tuple[Tensor, Tensor]:
    dx, partials = _fake_grouped_collapse_back(fields, ar, ai, re, im, upstream)
    _launch_grouped_collapse(
        fields, (ar, ai, re, im), upstream, None, dx, partials, upstream.dtype, True
    )
    return dx, partials


@_grouped_collapse_back.register_fake
def _fake_grouped_collapse_back(fields, ar, ai, re, im, upstream):
    return fields.new_empty(fields.shape), fields.new_zeros((64, 40, 128))


def _save_grouped_collapse(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:-1])


def _grouped_collapse_adjoint(ctx, upstream):
    from .anchored_fullrank_observable_fast import _reduce

    dx, partials = _grouped_collapse_back(*ctx.saved_tensors, upstream)
    return dx, *_reduce(partials), None


flash_grouped_collapse.register_autograd(
    _grouped_collapse_adjoint, setup_context=_save_grouped_collapse
)


@custom_op("alphabet::softball_unified_residual_collapse", mutates_args=(), device_types="cuda")
def flash_residual_collapse(
    fields: Tensor,
    residual: Tensor,
    ar: Tensor,
    ai: Tensor,
    re: Tensor,
    im: Tensor,
) -> Tensor:
    out = _fake_residual_collapse(fields, residual, ar, ai, re, im)
    _launch_grouped_collapse(
        fields, (ar, ai, re, im), None, out, None, None, residual.dtype, False, residual=residual
    )
    return out


@flash_residual_collapse.register_fake
def _fake_residual_collapse(fields, residual, ar, ai, re, im):
    return _fake_grouped_collapse(fields, ar, ai, re, im, residual.dtype)


@custom_op("alphabet::softball_unified_residual_backward", mutates_args=(), device_types="cuda")
def flash_residual_backward(
    fields: Tensor,
    residual: Tensor,
    ar: Tensor,
    ai: Tensor,
    re: Tensor,
    im: Tensor,
    dy: Tensor,
) -> tuple[Tensor, Tensor]:
    partials, gemm_grad = _fake_residual_backward(fields, residual, ar, ai, re, im, dy)
    _launch_grouped_collapse(
        fields,
        (ar, ai, re, im),
        dy,
        None,
        None,
        partials,
        residual.dtype,
        True,
        residual=residual,
        gemm_grad=gemm_grad,
    )
    return partials, gemm_grad


@flash_residual_backward.register_fake
def _fake_residual_backward(fields, residual, ar, ai, re, im, dy):
    return fields.new_zeros((64, 40, 128)), fields.new_empty(fields.shape, dtype=torch.bfloat16)
