"""Local and coarse scalar observables in the vertical scan epilogue."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.library import custom_op, triton_op

from .anchored_fullrank_observable_fast import _launch, _reduce, _scan_inputs, resident_blocks
from .product_scan_contracts import DEFAULT_EPSILON


@torch.compiler.assume_constant_result
def supports_bf16_tiles(device):
    return torch.cuda.get_device_capability(device) >= (8, 0)


@torch.compiler.assume_constant_result
def max_block_threads(device):
    import ctypes
    from .cuda_nvrtc import _check_cu, _load_cuda_driver

    value = ctypes.c_int()
    index = torch.cuda.current_device() if device.index is None else device.index
    _check_cu(_load_cuda_driver().cuDeviceGetAttribute(ctypes.byref(value), 1, index),
              "cuDeviceGetAttribute(MAX_THREADS_PER_BLOCK)")
    return value.value


@torch.compiler.assume_constant_result
def smem_limit(device):
    return torch.cuda.get_device_properties(device).shared_memory_per_block_optin


def supported(drive, poles, *, coarse):
    if not drive.is_cuda or drive.dtype != torch.bfloat16 or not drive.is_contiguous():
        return False
    batch, height, width, channels = drive.shape
    modes = channels // 2
    return (
        supports_bf16_tiles(drive.device)
        and 0 < modes <= max_block_threads(drive.device) and min(batch, height, width) > 0
        and channels % 64 == 0
        and (not coarse or (height % 2 == 0 and width % 2 == 0))
        and batch * width < 2**31
        and all(p.dtype == torch.float32 and p.device == drive.device
                and p.shape == (1, 1, 1, modes) for p in poles)
    )


def _launch_vertical(states, weights, coarse, backward, arguments, prepared=False):
    _, batch, height, width, modes = states.shape
    columns = width // 2 if coarse else width
    # Four row workers share the raw directional states. Backward also stores the rounded adjoints.
    shared = 4 * height * modes * (8 + 2 * states.element_size() if backward else 8)
    if backward:
        shared = max(shared, 4 * (40 + weights[-1].shape[0]) * modes * 4)
    external = shared + 256 > smem_limit(states.device)
    direction = "backward" if backward else "forward"
    workers = 4 if modes <= 64 else (2 if modes <= 128 else 1)
    threads = workers * modes
    tile = (height, width, modes)
    name = _name("workspace" if external else "wide", coarse, direction, states, prepared)
    if not external and not resident_blocks(states.get_device(), name, tile, threads, shared):
        external = True
        name = _name("workspace", coarse, direction, states, prepared)
    dynamic_bytes = 0 if external else shared
    if external and not resident_blocks(states.get_device(), name, tile, threads, dynamic_bytes):
        raise RuntimeError("No resident CTA for the global-workspace scan")
    workspace = states.new_empty((batch * columns * shared,), dtype=torch.uint8) if external else states
    _launch(name, states, (batch * columns, 1), threads, dynamic_bytes,
            (*arguments, workspace), tile=tile)


def _operands(states, pole, tables, weights, kind, epsilon):
    _, batch, height, width, modes = states.shape
    return (
        states,
        *(p.contiguous() for p in (*pole, *tables)),
        DEFAULT_EPSILON,
        kind,
        batch,
        height,
        width,
        modes,
        epsilon,
        *(p.contiguous() for p in weights),
    )


def _name(kind, coarse, direction, states, prepared=False):
    dtype = "fp32" if states.dtype == torch.float32 else "bf16"
    return f"{kind}_{'squeezed_' if prepared else ''}{'coarse_' if coarse else ''}nambu_{direction}_{dtype}"


@custom_op("alphabet::early_nambu_vertical", mutates_args=(), device_types="cuda")
def _vertical(
    states: Tensor,
    pole: list[Tensor],
    tables: list[Tensor],
    weights: list[Tensor],
    kind: int,
    epsilon: float,
    coarse: bool,
    rms: bool,
    prepared: bool = False,
) -> Tensor:
    out = _fake_vertical(states, pole, tables, weights, kind, epsilon, coarse, rms)
    _launch_vertical(
        states, weights, coarse, False,
        (*_operands(states, pole, tables, weights, kind, epsilon), out), prepared,
    )
    return out


@_vertical.register_fake
def _fake_vertical(states, pole, tables, weights, kind, epsilon, coarse, rms, prepared=False):
    _, batch, height, width, modes = states.shape
    stride = 2 if coarse else 1
    return states.new_empty((batch, height // stride, width // stride, 2 * modes), dtype=torch.float32)


@custom_op("alphabet::early_nambu_vertical_backward_v2", mutates_args=(), device_types="cuda")
def _back(
    states: Tensor,
    pole: list[Tensor],
    tables: list[Tensor],
    weights: list[Tensor],
    dy: Tensor,
    kind: int,
    epsilon: float,
    coarse: bool,
    rms: bool,
    prepared: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    dx, dp, dw = _fake_back(states, pole, tables, weights, dy, kind, epsilon, coarse, rms)
    _launch_vertical(
        states, weights, coarse, True,
        (*_operands(states, pole, tables, weights, kind, epsilon), dy.contiguous(), dx, dp, dw), prepared,
    )
    return dx, dp, dw


@_back.register_fake
def _fake_back(states, pole, tables, weights, dy, kind, epsilon, coarse, rms, prepared=False):
    _, batch, _, width, modes = states.shape
    rows = batch * (width // 2 if coarse else width) * 4
    return (
        torch.empty_like(states),
        states.new_empty((rows, 4, modes), dtype=torch.float32),
        states.new_empty((rows // 4, 40 + weights[-1].shape[0], modes), dtype=torch.float32),
    )


@triton_op("alphabet::early_nambu_scan_v2", mutates_args=())
def scan(
    inputs: list[Tensor],
    weights: list[Tensor],
    kind: int,
    epsilon: float,
    coarse: bool,
    rms: bool,
    retain: bool,
    prepared: bool = False,
) -> tuple[Tensor, Tensor]:
    from .product_scan_pipeline import _packed_horizontal_forward

    px, py, source, tables = _scan_inputs(inputs, DEFAULT_EPSILON, kind)
    horizontal = _packed_horizontal_forward(px, source)
    out = _vertical(horizontal, list(py), list(tables), weights, kind, epsilon, coarse, rms, prepared)
    return out, horizontal if retain else horizontal.new_empty((0,))


@triton_op("alphabet::early_nambu_scan_backward_v2", mutates_args=())
def _scan_back(
    inputs: list[Tensor],
    weights: list[Tensor],
    horizontal: Tensor,
    dy: Tensor,
    kind: int,
    epsilon: float,
    coarse: bool,
    rms: bool,
    prepared: bool = False,
) -> list[Tensor]:
    from .general_cuda_scans import (
        can_use_general_hscan,
        general_scans_enabled,
        horizontal_backward,
    )
    from .product_scan_pipeline import (
        HORIZONTAL_BACKWARD_LAUNCH_NAME,
        _launch_horizontal_backward,
        _packed_horizontal_forward,
    )

    px, py, source, tables = _scan_inputs(inputs, DEFAULT_EPSILON, kind)
    if not horizontal.numel():
        horizontal = _packed_horizontal_forward(px, source)
    dh, dp, dw = _back(horizontal, list(py), list(tables), weights, dy, kind, epsilon, coarse, rms, prepared)
    dpy = [g.reshape_as(p).clone() for g, p in zip(dp.sum(0).unbind(0), py, strict=True)]
    if general_scans_enabled() and can_use_general_hscan(*source, list(px)):
        *dpx, dx = horizontal_backward(list(px), list(source), horizontal, dh)
    else:
        dx = torch.empty_like(inputs[8])
        dpx = _launch_horizontal_backward(
            px,
            source,
            tuple(horizontal.unbind(0)),
            tuple(dh.unbind(0)),
            launch_name=HORIZONTAL_BACKWARD_LAUNCH_NAME,
            source_gradient_buffer=dx,
        )[:4]
    return [*dpx, *dpy, dx, *_reduce(dw[:, :40]), dw[:, 40:].sum(0)]


def _save(ctx, inputs, output):
    args, weights, ctx.kind, ctx.eps, ctx.coarse, ctx.rms, _, ctx.prepared = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*args, *weights, output[1])


def _grad(ctx, dy, unused):
    saved = ctx.saved_tensors
    grads = _scan_back(
        list(saved[:9]), list(saved[9:-1]), saved[-1], dy, ctx.kind, ctx.eps, ctx.coarse, ctx.rms, ctx.prepared
    )
    # The dispatcher omits trailing arguments equal to their schema defaults.
    return (grads[:9], grads[9:]) + (None,) * (len(ctx.needs_input_grad) - 2)


scan.register_autograd(_grad, setup_context=_save)
