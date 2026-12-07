"""Inference-only BF16 horizontal/vertical scan with a private paired handoff."""

from __future__ import annotations

# The scan custom-op ABI uses positional flags and the internal full-batch planner.
# ruff: noqa: FBT001, FBT002, SLF001
import torch
from torch import Tensor

from . import general_cuda_scans as scans


def l2_chunk_size(
    shape: tuple[int, ...], itemsize: int, coarse: bool, capacity: int, sms: int
) -> int:
    """Require an L2-resident tile with at least one independent line per SM."""
    batch, height, width, modes = shape
    step = 1 + int(coarse)
    oh, ow = height // step, width // step
    live_bytes = modes * itemsize * (6 * height * width + 2 * oh * ow)
    chunk = min(batch, capacity // live_bytes)
    return chunk if chunk < batch and chunk * min(height, ow) >= sms else 0


def eligible_chunk(real: Tensor, coarse: bool) -> int:
    if (
        not real.is_cuda
        or real.dtype != torch.bfloat16
        or not scans._shape_supported(tuple(real.shape))
        or torch.cuda.get_device_capability(real.device)[0] < 8
        or scans._scan_mode("ALPHABET_SCAN_FP32_PATH", scans.FP32_PATH_MODES) != "fp32"
    ):
        return 0
    return l2_chunk_size(
        tuple(real.shape),
        real.element_size(),
        coarse,
        scans._l2_size(real.get_device()),
        torch.cuda.get_device_properties(real.device).multi_processor_count,
    )


@torch.library.custom_op("alphabet::paired_hv_inference", mutates_args=())
def paired_hv_inference(
    horizontal_poles: list[Tensor],
    real: Tensor,
    imag: Tensor,
    vertical_poles: list[Tensor],
    auxiliary: list[Tensor],
    path: list[Tensor],
    coarse: bool,
    epsilon: float,
    precise: bool = True,
) -> tuple[Tensor, Tensor]:
    """Emit separate PathMLP outputs using the launch plans for the unchunked batch."""
    shape = tuple(real.shape)
    chunk = eligible_chunk(real, coarse)
    if not chunk:
        raise ValueError("ineligible L2 packed BF16 inference schedule")
    batch, height, width, modes = shape
    step = 1 + int(coarse)
    out_height, out_width = height // step, width // step
    h_plan = scans._plan_launch(
        real,
        shape,
        backward=False,
        vertical=False,
        coarse=False,
        hidden=0,
        precise=False,
        aligned=scans._vec2_aligned(real, imag),
        **scans._horizontal_layout(real, imag),
    )
    # Planning reads shape, dtype, and device. The expanded view allocates no storage.
    layout = real.unsqueeze(0).expand(4, *shape)
    if not scans._vertical_inputs_ok(layout, auxiliary, path, coarse=coarse):
        raise ValueError("invalid paired vertical operands")
    v_plan = scans._plan_launch(
        layout,
        shape,
        backward=False,
        vertical=True,
        coarse=coarse,
        hidden=path[0].shape[1],
        precise=precise,
    )
    if h_plan is None or v_plan is None:
        raise RuntimeError("ineligible paired inference launch")

    output_shape = (batch, out_height, out_width, modes)
    outputs = real.new_empty(output_shape), real.new_empty(output_shape)
    for start in range(0, batch, chunk):
        stop = min(batch, start + chunk)
        count = stop - start
        states, _ = scans._hscan(
            horizontal_poles,
            real[start:stop],
            imag[start:stop],
            pair_storage=True,
            inference_plan=h_plan._replace(workers=min(count * height, h_plan.workers)),
        )
        result = scans._vscan(
            vertical_poles,
            states,
            auxiliary,
            path,
            coarse,
            epsilon,
            precise,
            pair_storage=True,
            inference_plan=v_plan._replace(workers=min(count * out_width, v_plan.workers)),
        )
        for destination, source in zip(outputs, result, strict=True):
            destination[start:stop].copy_(source)
    return outputs


@paired_hv_inference.register_fake
def _fake_paired_hv(
    horizontal_poles: list[Tensor],
    real: Tensor,
    imag: Tensor,
    vertical_poles: list[Tensor],
    auxiliary: list[Tensor],
    path: list[Tensor],
    coarse: bool,
    epsilon: float,
    precise: bool = True,
) -> tuple[Tensor, Tensor]:
    del horizontal_poles, imag, vertical_poles, auxiliary, path, epsilon, precise
    batch, height, width, modes = real.shape
    step = 1 + int(coarse)
    shape = (batch, height // step, width // step, modes)
    return real.new_empty(shape), real.new_empty(shape)
