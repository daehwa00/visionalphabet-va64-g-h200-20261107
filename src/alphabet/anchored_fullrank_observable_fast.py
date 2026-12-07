"""Native packed full-grid scan and exact anchored observable operators."""

from __future__ import annotations

import ctypes as ct
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op, triton_op

from .cuda_nvrtc import _CudaModule, _ensure_context

_TYPES = {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}
_STRIPES = 64
_PARAMETERS = 40
_PIXELS_PER_BLOCK = 16


@cache
def _module(device: int, tile=None) -> _CudaModule:
    from .fused_stem_ops import _compile_source

    source = Path(__file__).with_name("anchored_fullrank_observable.cu").read_text()
    if tile is not None:
        height, width, modes = tile
        source = (f"#define NAMBU_TILE_HEIGHT {height}\n#define NAMBU_TILE_WIDTH {width}\n"
                  f"#define NAMBU_TILE_MODES {modes}\n" + source)
    compiled = _compile_source(torch.cuda.get_device_capability(device), source)
    return _CudaModule(compiled, device)


@cache
def _load(device: int, name: str, dynamic_opt_in: bool, tile=None) -> _CudaModule:
    module = _module(device, tile)
    shared_limit = 0
    if dynamic_opt_in:
        # Leave room for the direct epilogue's static shared reduction buffer.
        shared_limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin - 256
    module.load_function(name, shared_limit)
    return module


@cache
def resident_blocks(device, name, tile, threads, shared_bytes):
    from .cuda_nvrtc import _check_cu

    module = _load(device, name, shared_bytes > 49152, tile)
    blocks = ct.c_int()
    _check_cu(module.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ct.byref(blocks), module.functions[name], threads, ct.c_size_t(shared_bytes),
    ), "cuOccupancyMaxActiveBlocksPerMultiprocessor")
    return blocks.value


def _launch(name, reference, grid, threads, shared, args, *, tile=None):
    device = reference.get_device()
    with torch.cuda.device(device):
        module = _load(device, name, shared > 49152, tile)
        _ensure_context(module.driver, device)
        arguments = [
            ct.c_void_p(a.data_ptr()) if isinstance(a, Tensor) else
            ct.c_float(a) if isinstance(a, float) else ct.c_int(a)
            for a in args
        ]
        module.launch(name, (*grid, 1), (threads, 1, 1), shared,
                      torch.cuda.current_stream(device).cuda_stream, arguments)


def _supports_weights(weights: tuple[Tensor, ...], device: torch.device, modes: int) -> bool:
    return all(p.dtype == torch.float32 and p.device == device and p.shape == shape
               for p, shape in zip(weights, ((4, modes),) * 2 + ((modes, 4, 4),) * 2,
                                   strict=True))


def supports_collapse(states: Tensor, weights: tuple[Tensor, ...]) -> bool:
    modes = states.shape[-1] // 2
    return (
        states.is_cuda and states.dtype == torch.float32 and 0 < modes <= 128
        and states.shape[-2:] == (4, 2 * modes) and states.numel() < 2**31
        and states.numel() > 0 and not torch.are_deterministic_algorithms_enabled()
        and _supports_weights(weights, states.device, modes)
    )


def _partials(value: Tensor, modes: int) -> Tensor:
    return value.new_zeros((_STRIPES, _PARAMETERS, modes), dtype=torch.float32)


def _reduce(partials: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    reduced = partials.sum(0)
    modes = reduced.shape[-1]
    return (reduced[32:36].clone(), reduced[36:40].clone(),
            reduced[:16].T.clone(memory_format=torch.contiguous_format).view(modes, 4, 4),
            reduced[16:32].T.clone(memory_format=torch.contiguous_format).view(modes, 4, 4))


@custom_op("alphabet::anchored_observable", mutates_args=(), device_types="cuda")
def collapse(states: Tensor, ar: Tensor, ai: Tensor, ore: Tensor, oim: Tensor) -> Tensor:
    output = _collapse_fake(states, ar, ai, ore, oim)
    modes = output.shape[-1] // 2
    pixels = output.numel() // (2 * modes)
    operands = tuple(t.contiguous() for t in (states, ar, ai, ore, oim))
    _launch("observable_forward", states, (pixels, 1), ((modes + 31) // 32) * 32,
            0, (*operands, pixels, modes, output))
    return output


@collapse.register_fake
def _collapse_fake(states, ar, ai, ore, oim):
    return states.new_empty((*states.shape[:-2], states.shape[-1]))


@custom_op("alphabet::anchored_observable_backward", mutates_args=(), device_types="cuda")
def _collapse_backward(
    states: Tensor, ar: Tensor, ai: Tensor, ore: Tensor, oim: Tensor, dy: Tensor,
) -> tuple[Tensor, Tensor]:
    modes = states.shape[-1] // 2
    pixels = states.numel() // (8 * modes)
    dx = states.new_empty(states.shape)
    partials = _partials(states, modes)
    operands = tuple(t.contiguous() for t in (states, ar, ai, ore, oim))
    _launch("observable_backward", states, ((pixels + _PIXELS_PER_BLOCK - 1) // _PIXELS_PER_BLOCK, 1),
            ((modes + 31) // 32) * 32, 0,
            (*operands, pixels, modes, dy.contiguous(), dx, partials))
    return dx, partials


@_collapse_backward.register_fake
def _fake_collapse_backward(states, ar, ai, ore, oim, dy):
    return states.new_empty(states.shape), states.new_empty((_STRIPES, _PARAMETERS, ar.shape[-1]))


def _save_collapse(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _differentiate_collapse(ctx, dy):
    dx, partials = _collapse_backward(*ctx.saved_tensors, dy)
    return dx, *_reduce(partials)


collapse.register_autograd(_differentiate_collapse, setup_context=_save_collapse)


def supports_scan(poles: tuple[Tensor, ...], drive: Tensor, weights: tuple[Tensor, ...]) -> bool:
    b, h, w, channels = drive.shape
    modes = channels // 2
    padded_modes = ((modes + 31) // 32) * 32
    return (
        drive.is_cuda and drive.dtype in _TYPES and min(b, h, w, modes) > 0
        and channels % 2 == 0 and h <= 16 and 4 * drive.numel() < 2**31
        and not torch.are_deterministic_algorithms_enabled()
        and all(p.dtype == torch.float32 and p.device == drive.device
                and p.shape == (1, 1, 1, modes) for p in poles)
        and (len(weights) == 0 or (
            4 * h * padded_modes * (8 + 2 * drive.dtype.itemsize) <= 96 * 1024
            and modes <= 128 and _supports_weights(weights, drive.device, modes)
        ))
    )


def _geometry(states: Tensor, direct: bool, backward: bool) -> tuple[tuple[int, int], int, int]:
    _, batch, height, width, modes = states.shape
    threads = ((modes + 31) // 32) * 32 if direct else 32
    grid = (batch * width, 1 if direct else (modes + threads - 1) // threads)
    shared = 4 * height * threads * 8 if direct or backward else 0
    if direct and backward:
        shared += 4 * height * threads * 2 * states.dtype.itemsize
    return grid, threads, shared


def _scan_vertical(states, pole, tables, weights, epsilon, kind, grad=None):
    _, batch, height, width, modes = states.shape
    direct, backward = bool(weights), grad is not None
    grid, threads, shared = _geometry(states, direct, backward)
    epilogue = "direct" if direct else "grid"
    direction = "backward" if backward else "forward"
    name = f"{epilogue}_{direction}_{_TYPES[states.dtype]}"
    operands = (
        states, *(t.contiguous() for t in (*pole, *tables)),
        epsilon, kind, batch, height, width, modes, *(t.contiguous() for t in weights),
    )
    if not backward:
        out = _scan_output(states, direct)
        _launch(name, states, grid, threads, shared, (*operands, out))
        return out
    dx = states.new_empty(states.shape)
    pole_parts = states.new_empty((batch * width, 4, modes), dtype=torch.float32)
    args = (*operands, grad.contiguous(), dx, pole_parts)
    if direct:
        partials = _partials(states, modes)
        _launch(name, states, grid, threads, shared, (*args, partials))
    else:
        _launch(name, states, grid, threads, shared, args)
        partials = states.new_empty((0,), dtype=torch.float32)
    return dx, pole_parts, partials


def _scan_output(states: Tensor, direct: bool) -> Tensor:
    _, batch, height, width, modes = states.shape
    if direct:
        return states.new_empty((batch, height, width, 2 * modes), dtype=torch.float32)
    return states.new_empty((batch, height, width, 4, 2 * modes))


def _scan_inputs(inputs: list[Tensor], epsilon: float, kind: int):
    from .product_scan_normalization import static_product_scan_auxiliary
    from .product_scan_pipeline import _packed_source_coordinates

    drive = inputs[8]
    px = tuple(inputs[:4])
    py = tuple(inputs[4:8])
    source = _packed_source_coordinates(drive)
    tables = static_product_scan_auxiliary(px, py, source[0], epsilon=epsilon, gain_kind=kind)
    return px, py, source, tables


@custom_op("alphabet::anchored_vertical", mutates_args=(), device_types="cuda")
def _vertical_forward(
    states: Tensor, pole: list[Tensor], tables: list[Tensor], weights: list[Tensor],
    epsilon: float, kind: int,
) -> Tensor:
    return _scan_vertical(states, pole, tables, weights, epsilon, kind)


@_vertical_forward.register_fake
def _fake_vertical_forward(states, pole, tables, weights, epsilon, kind):
    return _scan_output(states, len(weights) != 0)


@custom_op("alphabet::anchored_vertical_backward", mutates_args=(), device_types="cuda")
def _vertical_backward(
    states: Tensor, pole: list[Tensor], tables: list[Tensor], weights: list[Tensor],
    dy: Tensor, epsilon: float, kind: int,
) -> tuple[Tensor, Tensor, Tensor]:
    return _scan_vertical(states, pole, tables, weights, epsilon, kind, grad=dy)


@_vertical_backward.register_fake
def _fake_vertical_backward(states, pole, tables, weights, dy, epsilon, kind):
    _, batch, _, width, modes = states.shape
    return (
        states.new_empty(states.shape),
        states.new_empty((batch * width, 4, modes), dtype=torch.float32),
        states.new_empty(
            (_STRIPES, _PARAMETERS, modes) if len(weights) else (0,), dtype=torch.float32,
        ),
    )


@triton_op("alphabet::anchored_full_grid_scan", mutates_args=())
def scan_packed(
    inputs: list[Tensor], weights: list[Tensor], epsilon: float, kind: int, retain: bool,
) -> tuple[Tensor, Tensor]:
    from .product_scan_pipeline import _packed_horizontal_forward

    px, py, source, tables = _scan_inputs(inputs, epsilon, kind)
    states = _packed_horizontal_forward(px, source)
    output = _vertical_forward(states, list(py), list(tables), weights, epsilon, kind)
    return output, states if retain else states.new_empty((0,))


@triton_op("alphabet::anchored_full_grid_scan_backward", mutates_args=())
def _scan_backward(
    inputs: list[Tensor], weights: list[Tensor], states: Tensor, dy: Tensor,
    epsilon: float, kind: int,
) -> list[Tensor]:
    from .general_cuda_scans import can_use_general_hscan, general_scans_enabled, horizontal_backward
    from .product_scan_pipeline import HORIZONTAL_BACKWARD_LAUNCH_NAME
    from .product_scan_pipeline import _launch_horizontal_backward, _packed_horizontal_forward

    px, py, source, tables = _scan_inputs(inputs, epsilon, kind)
    if not states.numel():
        states = _packed_horizontal_forward(px, source)
    dxh, pole_parts, partials = _vertical_backward(
        states, list(py), list(tables), weights, dy, epsilon, kind,
    )
    dpy = [g.reshape_as(p).clone() for g, p in zip(pole_parts.sum(0).unbind(0), py, strict=True)]
    dparams = _reduce(partials) if len(weights) else ()
    if general_scans_enabled() and can_use_general_hscan(*source, list(px)):
        *dpx, dx = horizontal_backward(list(px), list(source), states, dxh)
    else:
        dx = torch.empty_like(inputs[8])
        dpx = _launch_horizontal_backward(
            px, source, tuple(states.unbind(0)), tuple(dxh.unbind(0)),
            launch_name=HORIZONTAL_BACKWARD_LAUNCH_NAME, source_gradient_buffer=dx,
        )[:4]
    return [*dpx, *dpy, dx, *dparams]


def _save_scan(ctx, inputs, output):
    values, weights, ctx.epsilon, ctx.kind, _ = inputs
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*values, *weights, output[1])


def _differentiate_scan(ctx, dy, unused):
    values, weights = list(ctx.saved_tensors[:9]), list(ctx.saved_tensors[9:-1])
    gradients = _scan_backward(values, weights, ctx.saved_tensors[-1], dy, ctx.epsilon, ctx.kind)
    return gradients[:9], gradients[9:], None, None, None


scan_packed.register_autograd(_differentiate_scan, setup_context=_save_scan)
