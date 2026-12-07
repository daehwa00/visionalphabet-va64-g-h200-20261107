"""Local and coarse scalar observables in the vertical scan epilogue."""

from __future__ import annotations

import torch
from torch import Tensor
from torch.library import custom_op, triton_op

from .anchored_fullrank_observable_fast import _launch, _reduce, _scan_inputs
from .scan_tuning import selected
from .product_scan_contracts import DEFAULT_EPSILON


@torch.compiler.assume_constant_result
def device_limits(device):
    props = torch.cuda.get_device_properties(device)
    return props.major, props.shared_memory_per_block_optin, props.max_threads_per_multi_processor


def supported(drive, poles, *, coarse):
    if not drive.is_cuda or drive.dtype != torch.bfloat16 or not drive.is_contiguous():
        return False
    batch, height, width, channels = drive.shape
    modes = channels // 2
    major, shared_limit, thread_limit = device_limits(drive.device)
    return (batch > 0 and major >= 8 and 0 < height <= 64 and width > 0
            and channels == 2 * modes and modes in (32, 64)
            and 4 * modes <= thread_limit
            and max(48 * height, 16 * 62) * modes + 256 <= shared_limit
            and (not coarse or not (height % 2 or width % 2))
            and all(p.dtype == torch.float32 and p.device == drive.device for p in poles))


def _geometry(states, coarse, backward):
    _, batch, height, width, modes = states.shape
    columns = width // 2 if coarse else width
    # Four row workers share the raw directional states. Backward also stores the rounded adjoints.
    shared = 4 * height * modes * (8 + 2 * states.element_size() if backward else 8)
    if backward and _trial(states, coarse, True):
        shared = max(4 * height * modes * 8, 4 * 8 * modes * 8)
        return (batch * columns, 1), 4 * modes, shared
    if backward:
        shared = max(shared, 4 * 62 * modes * 4)
    return (batch * columns, 1), 4 * modes, shared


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


def _trial(states, coarse, backward):
    _, _, height, width, _ = states.shape
    return states.dtype == torch.bfloat16 and selected("coarse" if coarse else "local", height, width, backward)


def _name(coarse, rms, direction, states):
    dtype = "fp32" if states.dtype == torch.float32 else "bf16"
    prefix = "replay" if _trial(states, coarse, direction=="backward") else "wide"
    return f"{prefix}_{'coarse_' if coarse else ''}nambu_{direction}_{dtype}"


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
) -> Tensor:
    out = _fake_vertical(states, pole, tables, weights, kind, epsilon, coarse, rms)
    _launch(
        _name(coarse, rms, "forward", states),
        states,
        *_geometry(states, coarse, False),
        (*_operands(states, pole, tables, weights, kind, epsilon), out),
    )
    return out


@_vertical.register_fake
def _fake_vertical(states, pole, tables, weights, kind, epsilon, coarse, rms):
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
) -> tuple[Tensor, Tensor, Tensor]:
    dx, dp, dw = _fake_back(states, pole, tables, weights, dy, kind, epsilon, coarse, rms)
    _launch(
        _name(coarse, rms, "backward", states),
        states,
        *_geometry(states, coarse, True),
        (*_operands(states, pole, tables, weights, kind, epsilon), dy.contiguous(), dx, dp, dw),
    )
    return dx, dp, dw


@_back.register_fake
def _fake_back(states, pole, tables, weights, dy, kind, epsilon, coarse, rms):
    _, batch, _, width, modes = states.shape
    rows = batch * (width // 2 if coarse else width) * 4
    return (
        torch.empty_like(states),
        states.new_empty((rows, 4, modes), dtype=torch.float32),
        states.new_empty((rows // 4, 62, modes), dtype=torch.float32),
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
) -> tuple[Tensor, Tensor]:
    from .product_scan_pipeline import _packed_horizontal_forward

    px, py, source, tables = _scan_inputs(inputs, DEFAULT_EPSILON, kind)
    horizontal = _packed_horizontal_forward(px, source)
    out = _vertical(horizontal, list(py), list(tables), weights, kind, epsilon, coarse, rms)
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
    dh, dp, dw = _back(horizontal, list(py), list(tables), weights, dy, kind, epsilon, coarse, rms)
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
    args, weights, ctx.kind, ctx.eps, ctx.coarse, ctx.rms, _ = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*args, *weights, output[1])


def _grad(ctx, dy, unused):
    saved = ctx.saved_tensors
    grads = _scan_back(
        list(saved[:9]), list(saved[9:-1]), saved[-1], dy, ctx.kind, ctx.eps, ctx.coarse, ctx.rms
    )
    return grads[:9], grads[9:], None, None, None, None, None


scan.register_autograd(_grad, setup_context=_save)


@custom_op("alphabet::hopper_inline_nambu", mutates_args=(), device_types="cuda")
def hopper_scan(inputs: list[Tensor], weights: list[Tensor], kind: int, epsilon: float,
                coarse: bool, rms: bool, retain: bool) -> tuple[Tensor, Tensor]:
    return scan(inputs, weights, kind, epsilon, coarse, rms, retain)


@hopper_scan.register_fake
def _fake_hopper_scan(inputs, weights, kind, epsilon, coarse, rms, retain):
    drive = inputs[8]
    batch, height, width, channels = drive.shape
    stride = 2 if coarse else 1
    output = drive.new_empty((batch, height // stride, width // stride, channels), dtype=torch.float32)
    horizontal = drive.new_empty((4, batch, height, width, channels // 2) if retain else (0,))
    return output, horizontal


@custom_op("alphabet::hopper_inline_nambu_backward", mutates_args=(), device_types="cuda")
def _hopper_scan_back(inputs: list[Tensor], weights: list[Tensor], horizontal: Tensor, dy: Tensor,
                      kind: int, epsilon: float, coarse: bool, rms: bool) -> list[Tensor]:
    return _scan_back(inputs, weights, horizontal, dy, kind, epsilon, coarse, rms)


@_hopper_scan_back.register_fake
def _fake_hopper_scan_back(inputs, weights, horizontal, dy, kind, epsilon, coarse, rms):
    return [torch.empty_like(v, memory_format=torch.contiguous_format) for v in (*inputs, *weights)]


def _hopper_grad(ctx, dy, unused):
    saved = ctx.saved_tensors
    grads = _hopper_scan_back(
        list(saved[:9]), list(saved[9:-1]), saved[-1], dy, ctx.kind, ctx.eps, ctx.coarse, ctx.rms
    )
    return grads[:9], grads[9:], None, None, None, None, None


hopper_scan.register_autograd(_hopper_grad, setup_context=_save)
