"""Full-rank Coherent G for the four nonredundant terminal directions."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton

from .product_scan_reference import _causal_weights
from .terminal_imaginary_correlation import _scan, _vertical_scan
from .triton_bidirectional_product_scan import _compose_complex

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import nn

    from .terminal_imaginary_correlation import PoleTensors, SourcePair, StateQuad

    Scan = Callable[[PoleTensors, SourcePair], StateQuad]


@triton.jit
def _second_axis(
    forward_r, forward_i, reverse_r, reverse_i, decay_r, decay_i, gain_r, gain_i,
    fields, field_grad, source_grad, pole_grad,
    batch_size: tl.constexpr, height: tl.constexpr, width: tl.constexpr, modes: tl.constexpr,
    strides: tl.constexpr, direction_base: tl.constexpr, block_rows: tl.constexpr,
    block_cols: tl.constexpr, backward: tl.constexpr,
):
    batch = tl.program_id(1)
    direction = tl.program_id(2)
    row = tl.arange(0, block_rows)[:, None]
    col = tl.program_id(0) * block_cols + tl.arange(0, block_cols)
    mode = col % modes
    width_modes: tl.constexpr = width * modes
    plane: tl.constexpr = batch_size * height * width_modes
    valid = (row < height) & (col < width_modes)
    source_offset = (
        batch * strides[0] + row * strides[1] + (col // modes) * strides[2] + mode * strides[3]
    )
    xr = tl.load(tl.where(direction == 0, forward_r, reverse_r) + source_offset, valid, 0)
    xi = tl.load(tl.where(direction == 0, forward_i, reverse_i) + source_offset, valid, 0)
    xr, xi = xr.to(tl.float32), xi.to(tl.float32)
    ar = tl.where(row < height, tl.load(decay_r + mode), 1.0)
    ai = tl.where(row < height, tl.load(decay_i + mode), 0.0)
    gr, gi = tl.load(gain_r + mode), tl.load(gain_i + mode)
    sample = (direction + direction_base) * batch_size + batch
    offset = (sample * height + row) * (2 * width_modes) + 2 * col - mode
    field_size: tl.constexpr = 8 * plane
    if backward:
        dsr = tl.load(field_grad + offset, valid, 0)
        dsi = tl.load(field_grad + offset + modes, valid, 0)
        _, _, dr, di = tl.associative_scan((ar, -ai, dsr, dsi), 0, _compose_complex, reverse=True)
        wr = dr + tl.load(field_grad + field_size + offset, valid, 0)
        wi = di + tl.load(field_grad + field_size + offset + modes, valid, 0)
        grad_offset = ((2 * direction * batch_size + batch) * height + row) * width_modes + col
        tl.store(source_grad + grad_offset, gr * wr + gi * wi, valid)
        tl.store(source_grad + grad_offset + plane, gr * wi - gi * wr, valid)

        prev = offset - 2 * width_modes
        pr = tl.load(fields + prev, valid & (row > 0), 0)
        pi = tl.load(fields + prev + modes, valid & (row > 0), 0)
        dar = tl.sum(tl.where(valid, dr * pr + di * pi, 0.0), 0)
        dai = tl.sum(tl.where(valid, di * pr - dr * pi, 0.0), 0)
        dgr = tl.sum(tl.where(valid, wr * xr + wi * xi, 0.0), 0)
        dgi = tl.sum(tl.where(valid, wi * xr - wr * xi, 0.0), 0)
        partial_offset = (direction * batch_size + batch) * width_modes + col
        step: tl.constexpr = 2 * batch_size * width_modes
        tl.store(pole_grad + partial_offset, dar, col < width_modes)
        tl.store(pole_grad + partial_offset + step, dai, col < width_modes)
        tl.store(pole_grad + partial_offset + 2 * step, dgr, col < width_modes)
        tl.store(pole_grad + partial_offset + 3 * step, dgi, col < width_modes)
    else:
        ur, ui = gr * xr - gi * xi, gr * xi + gi * xr
        _, _, sr, si = tl.associative_scan((ar, ai, ur, ui), 0, _compose_complex)
        tl.store(fields + offset, sr, valid)
        tl.store(fields + offset + modes, si, valid)
        tl.store(fields + field_size + offset, ur, valid)
        tl.store(fields + field_size + offset + modes, ui, valid)


def _launch_second_axis(
    states: list[Tensor], pole: list[Tensor], fields: Tensor, field_grad: Tensor,
    source_grad: Tensor, pole_grad: Tensor, *, direction_base: int, backward: bool,
) -> None:
    batch, height, width, modes = states[0].shape
    block_rows = triton.next_power_of_2(height)
    grid = (triton.cdiv(width * modes, 32), batch, 2)
    wrap_triton(_second_axis)[grid](
        *states, *pole, fields, field_grad, source_grad, pole_grad,
        batch, height, width, modes, states[0].stride(), direction_base, block_rows, 32,
        backward, num_warps=1 if block_rows <= 16 else 4, enable_fp_fusion=False,
    )


@triton_op("alphabet::terminal_coherent_g_fields", mutates_args=())
def _fields(
    x_states: list[Tensor], y_states: list[Tensor], x_pole: list[Tensor], y_pole: list[Tensor],
) -> Tensor:
    # Pack FP32 [state/write, direction * batch, site, real/imag * mode].
    batch, height, width, modes = x_states[0].shape
    output = x_states[0].new_empty((2, 4 * batch, height * width, 2 * modes), dtype=torch.float32)
    _launch_second_axis(x_states, y_pole, output, output, output, output,
                        direction_base=0, backward=False)
    _launch_second_axis(y_states, x_pole, output, output, output, output,
                        direction_base=2, backward=False)
    return output


@triton_op("alphabet::terminal_coherent_g_field_adjoint", mutates_args=())
def _field_adjoint(
    x_states: list[Tensor], y_states: list[Tensor], x_pole: list[Tensor], y_pole: list[Tensor],
    fields: Tensor, grad: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    batch, height, width, modes = x_states[0].shape
    dx = x_states[0].new_empty((4, batch, height, width, modes))
    dy = y_states[0].new_empty((4, batch, width, height, modes))
    dpx = fields.new_empty((4, 2, batch, height, modes))
    dpy = fields.new_empty((4, 2, batch, width, modes))
    _launch_second_axis(x_states, y_pole, fields, grad, dx, dpy,
                        direction_base=0, backward=True)
    _launch_second_axis(y_states, x_pole, fields, grad, dy, dpx,
                        direction_base=2, backward=True)
    return dx, dy, dpx.sum((1, 2, 3)), dpy.sum((1, 2, 3))


def _save_fields(ctx, inputs, output) -> None:
    ctx.save_for_backward(*(value for group in inputs for value in group), output)


def _backward_fields(ctx, grad) -> tuple:
    xs, ys, px, py = (list(ctx.saved_tensors[i:i + 4]) for i in range(0, 16, 4))
    dx, dy, dpx, dpy = _field_adjoint(xs, ys, px, py, ctx.saved_tensors[-1], grad)
    return list(dx.unbind(0)), list(dy.unbind(0)), list(dpx.unbind(0)), list(dpy.unbind(0))


_fields.register_autograd(_backward_fields, setup_context=_save_fields)


@triton.jit
def _mix_and_correlate(
    fields, weight, result, upstream,
    sites: tl.constexpr, samples: tl.constexpr, modes: tl.constexpr,
    rows_per_tile: tl.constexpr, modes_per_tile: tl.constexpr, dot_k: tl.constexpr,
    normalize: tl.constexpr, backward: tl.constexpr,
):
    sample = tl.program_id(1)
    tile = tl.program_id(0)
    row = tile * rows_per_tile + tl.arange(0, rows_per_tile)
    mode = tl.program_id(2) * modes_per_tile + tl.arange(0, modes_per_tile)
    # Load contiguous real and imaginary tiles to preserve vectorized weight loads.
    col = tl.arange(0, modes_per_tile * 2)
    packed_col = tl.program_id(2) * modes_per_tile + col % modes_per_tile + (
        col // modes_per_tile
    ) * modes
    channels: tl.constexpr = 2 * modes
    field_size: tl.constexpr = samples * sites * channels
    base = (sample * sites + row) * channels
    k = tl.arange(0, dot_k)
    s = tl.full((rows_per_tile, 2 * modes_per_tile), 0, tl.float32)
    u = tl.full((rows_per_tile, 2 * modes_per_tile), 0, tl.float32)
    for start in range(triton.cdiv(channels, dot_k)):
        channel = start * dot_k + k
        addr = base[:, None] + channel[None, :]
        mask = (row[:, None] < sites) & (channel[None, :] < channels)
        s_in = tl.load(fields + addr, mask, 0)
        u_in = tl.load(fields + field_size + addr, mask, 0)
        w = tl.load(
            weight + channel[:, None] * channels + packed_col[None, :],
            (channel[:, None] < channels) & (packed_col[None, :] < channels),
            0,
        )
        s = tl.dot(s_in, w, s, input_precision="tf32x3")
        u = tl.dot(u_in, w, u, input_precision="tf32x3")

    direct = base[:, None] + packed_col[None, :]
    active = (row[:, None] < sites) & (packed_col[None, :] < channels)
    s += tl.load(fields + direct, active, 0)
    u += tl.load(fields + field_size + direct, active, 0)
    sr, si = tl.split(tl.reshape(s, (rows_per_tile, 2, modes_per_tile)).permute(0, 2, 1))
    ur, ui = tl.split(tl.reshape(u, (rows_per_tile, 2, modes_per_tile)).permute(0, 2, 1))
    if backward:
        re = 2.0 * tl.load(upstream + sample * modes + mode) / sites
        im = 2.0 * tl.load(upstream + (samples + sample) * modes + mode) / sites
        out_r = base[:, None] + mode[None, :]
        valid = row[:, None] < sites
        tl.store(result + out_r, re * ur - im * ui, valid)
        tl.store(result + out_r + modes, re * ui + im * ur, valid)
        tl.store(result + out_r + field_size, re * (sr - ur) + im * si, valid)
        tl.store(result + out_r + field_size + modes, re * (si - ui) - im * sr, valid)
    else:
        power_r, power_i = ur * ur, ui * ui
        re = 2.0 * (sr * ur + si * ui) - power_r - power_i
        im = 2.0 * (si * ur - sr * ui)
        offset = (sample * triton.cdiv(sites, rows_per_tile) + tile) * modes + mode
        plane: tl.constexpr = samples * triton.cdiv(sites, rows_per_tile) * modes
        tl.store(result + offset, tl.sum(re, axis=0))
        tl.store(result + plane + offset, tl.sum(im, axis=0))
        if normalize:
            tl.store(result + 2 * plane + offset, tl.sum(power_r + power_i, axis=0))


@triton.jit
def _input_adjoint(grad, weight, output, rows: tl.constexpr, channels: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.program_id(1) * 32 + tl.arange(0, 32)
    k = tl.arange(0, 32)
    result = tl.full((32, 32), 0, tl.float32)
    for start in range(triton.cdiv(channels, 32)):
        channel = start * 32 + k
        dz = tl.load(grad + row[:, None] * channels + channel[None, :], row[:, None] < rows, 0)
        wt = tl.load(weight + col[None, :] * channels + channel[:, None])
        result = tl.dot(dz, wt, result, input_precision="tf32x3")
    offset = row[:, None] * channels + col[None, :]
    result += tl.load(grad + offset, row[:, None] < rows, 0)
    tl.store(output + offset, result, row[:, None] < rows)


@triton.jit
def _weight_adjoint(
    fields, grad, partials, rows: tl.constexpr, channels: tl.constexpr,
    rows_per_partition: tl.constexpr,
):
    partition = tl.program_id(2)
    src = tl.program_id(0) * 32 + tl.arange(0, 32)
    dst = tl.program_id(1) * 32 + tl.arange(0, 32)
    k = tl.arange(0, 32)
    result = tl.full((32, 32), 0, tl.float32)
    for start in range(rows_per_partition // 32):
        row = partition * rows_per_partition + start * 32 + k
        xt = tl.load(fields + row[None, :] * channels + src[:, None], row[None, :] < rows, 0)
        dz = tl.load(grad + row[:, None] * channels + dst[None, :], row[:, None] < rows, 0)
        result = tl.dot(xt, dz, result, input_precision="tf32x3")
    tl.store(partials + (partition * channels + src[:, None]) * channels + dst[None, :], result)


def _mix_geometry(channels: int) -> tuple[int, int, int, int]:
    return 32, 32 if channels % 64 == 0 else 16, 32, 4


def _launch_mix(
    fields: Tensor, weight: Tensor, output: Tensor, upstream: Tensor, *, normalize: bool,
    backward: bool,
) -> None:
    _, samples, sites, channels = fields.shape
    block_rows, block_modes, block_k, warps = _mix_geometry(channels)
    grid = (triton.cdiv(sites, block_rows), samples, channels // (2 * block_modes))
    wrap_triton(_mix_and_correlate)[grid](
        fields, weight, output, upstream, sites, samples, channels // 2,
        block_rows, block_modes, block_k, normalize, backward,
        num_warps=warps, enable_fp_fusion=False,
    )


@triton_op("alphabet::terminal_coherent_g_stats", mutates_args=())
def _statistics(fields: Tensor, weight: Tensor, normalize: bool) -> Tensor:
    _, samples, sites, channels = fields.shape
    block_rows = _mix_geometry(channels)[0]
    output = fields.new_empty(
        (3 if normalize else 2, samples, triton.cdiv(sites, block_rows), channels // 2),
    )
    _launch_mix(fields, weight, output, output, normalize=normalize, backward=False)
    return output.sum(dim=2) / sites


@triton_op("alphabet::terminal_coherent_g_adjoint", mutates_args=())
def _adjoint(fields: Tensor, weight: Tensor, upstream: Tensor) -> tuple[Tensor, Tensor]:
    _, samples, sites, channels = fields.shape
    grad = torch.empty_like(fields)
    _launch_mix(fields, weight, grad, upstream.contiguous(), normalize=False, backward=True)
    rows = 2 * samples * sites
    dx = torch.empty_like(fields)
    wrap_triton(_input_adjoint)[(triton.cdiv(rows, 32), channels // 32)](
        grad, weight, dx, rows, channels, num_warps=4,
    )
    # Reduce independent K partitions in a fixed order for the shared mixing weights.
    partitions = triton.cdiv(rows, 256)
    partials = weight.new_empty((partitions, channels, channels))
    wrap_triton(_weight_adjoint)[(channels // 32, channels // 32, partitions)](
        fields, grad, partials, rows, channels, 256, num_warps=4,
    )
    return dx, partials.sum(dim=0)


def _save(ctx, inputs, output) -> None:  # noqa: ARG001
    fields, weight, _ = inputs
    ctx.save_for_backward(fields, weight)


def _backward(ctx, grad) -> tuple:
    return (*_adjoint(*ctx.saved_tensors, grad), None)


_statistics.register_autograd(_backward, setup_context=_save)


def _positive_states(
    pole: PoleTensors, states: StateQuad,
) -> tuple[tuple[Tensor, Tensor], tuple[Tensor, Tensor]]:
    """Run both positive second-axis scans in one batch and pack S and u."""
    decay_r, decay_i, gain_r, gain_i = (param.float().reshape(-1).contiguous() for param in pole)
    real = torch.stack(states[::2]).flatten(0, 1).float()
    imag = torch.stack(states[1::2]).flatten(0, 1).float()
    ur, ui = gain_r * real - gain_i * imag, gain_r * imag + gain_i * real
    if real.is_cuda:
        sr, si = _vertical_scan(ur, ui, decay_r, decay_i, False)
    else:
        weights = _causal_weights(torch.complex(decay_r, decay_i), ur.shape[1])
        value = torch.einsum("tjm,bjwm->btwm", weights, torch.complex(ur, ui))
        sr, si = value.real, value.imag
    return (sr, si), (ur, ui)


def _pack_reference(
    pole_x: PoleTensors, pole_y: PoleTensors, horizontal: StateQuad, vertical: StateQuad,
) -> Tensor:
    x_state, x_write = _positive_states(pole_y, horizontal)
    y_state, y_write = _positive_states(pole_x, vertical)
    state = torch.cat((torch.cat(x_state, -1).flatten(1, 2),
                       torch.cat(y_state, -1).flatten(1, 2)), dim=0)
    write = torch.cat((torch.cat(x_write, -1).flatten(1, 2),
                       torch.cat(y_write, -1).flatten(1, 2)), dim=0)
    return torch.stack((state, write))


def _reference_statistics(fields: Tensor, weight: Tensor, normalize: bool) -> Tensor:
    (sr, si), (ur, ui) = (value.chunk(2, dim=-1) for value in (fields + fields @ weight).unbind(0))
    re = (2 * (sr * ur + si * ui) - ur.square() - ui.square()).mean(dim=1)
    im = (2 * (si * ur - sr * ui)).mean(dim=1)
    if normalize:
        return torch.stack((re, im, (ur.square() + ui.square()).mean(dim=1)))
    return torch.stack((re, im))


def complex_correlation_descriptor(
    pole_x: PoleTensors,
    pole_y: PoleTensors,
    drive: Tensor,
    *,
    mixing: SourcePair,
    normalize: bool = False,
    scan: Scan = _scan,
) -> Tensor:
    """Return all real directions followed by all imaginary directions in FP32.

    Reuse the first-axis scan dispatcher supplied by the model. The second-axis
    scan operates on FP32 writes, as in the archived Coherent G implementation.
    """
    batch, height, width, channels = drive.shape
    modes = channels // 2
    a, b = mixing
    if channels % 2 or a.shape != (modes, modes) or b.shape != a.shape:
        raise ValueError("Coherent G needs one square mixing matrix per complex component")
    with torch.autocast(device_type=drive.device.type, enabled=False):
        horizontal = scan(pole_x, drive.chunk(2, dim=-1))
        vertical = scan(pole_y, drive.transpose(1, 2).contiguous().chunk(2, dim=-1))
        a, b = a.float(), b.float()
        weight = torch.cat((torch.cat((a, -b), dim=1), torch.cat((b, a), dim=1)), dim=0)
        fast = (
            drive.is_cuda and drive.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and min(batch, height, width, modes) > 0 and max(height, width) <= 128
            and 4 * batch <= 65_535 and 8 * batch * height * width * channels < 2**31
            and 8 * batch * height * width <= 65_535 * 256
            and 16 <= modes <= 128 and modes % 16 == 0
            and all(p.stride() == horizontal[0].stride() for p in horizontal)
            and all(p.stride() == vertical[0].stride() for p in vertical)
        )
        if fast:
            px = [value.float().reshape(-1).contiguous() for value in pole_x]
            py = [value.float().reshape(-1).contiguous() for value in pole_y]
            fields = _fields(list(horizontal), list(vertical), px, py)
            stats = _statistics(fields, weight, normalize)
        else:
            stats = _reference_statistics(_pack_reference(pole_x, pole_y, horizontal, vertical),
                                          weight, normalize)
        output = stats[:2]
        if normalize:
            output = output / stats[2].detach().clamp_min(1e-6)
        return output.reshape(2, 4, batch, modes).permute(2, 0, 1, 3).flatten(1)


def _forward(model: nn.Module, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    state = model.forward_features(inputs)
    terminal = model.backbone.terminal
    drive = terminal.pole_input_projection(state)
    px, py = terminal.pole_coefficients((*drive.shape[:-1], terminal.modes))
    descriptor = complex_correlation_descriptor(
        px, py, drive, mixing=(model.delta_re, model.delta_im),
        normalize=model.normalize, scan=model._terminal_coherent_g_scan,
    )
    with torch.autocast(device_type=descriptor.device.type, enabled=False):
        return model.classifier(descriptor, terminal_only=True)


def install_terminal_coherent_g_fast_(model: nn.Module, *, scan: Scan = _scan) -> nn.Module:
    """Install the readout on a compatible archive model with existing ΔW parameters."""
    if not model.non_redundant_four_directions:
        raise ValueError("Fast Coherent G requires four nonredundant terminal directions")
    if not hasattr(model, "delta_re") or not hasattr(model, "delta_im"):
        raise ValueError("The model must already have its Coherent G parameters")
    model._terminal_coherent_g_scan = scan
    model.forward = MethodType(_forward, model)
    return model
