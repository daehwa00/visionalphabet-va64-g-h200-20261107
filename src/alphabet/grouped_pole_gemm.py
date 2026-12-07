"""BF16 64-wide pole GEMM with FP32 residual and a caller-selected output layout."""
import torch
import triton
import triton.language as tl
from torch.library import custom_op, triton_op, wrap_triton
from .scan_tuning import selected


@triton.jit
def _pole_residual_kernel(x, weight, out, rows: tl.constexpr, xs0: tl.constexpr,
                          xs1: tl.constexpr, xs2: tl.constexpr, ws0: tl.constexpr,
                          ws1: tl.constexpr, ws2: tl.constexpr, os0: tl.constexpr,
                          os1: tl.constexpr, os2: tl.constexpr, tile: tl.constexpr):
    row = tl.program_id(0) * tile + tl.arange(0, tile)
    group = tl.program_id(1)
    mode = tl.arange(0, 64)
    if (3 * xs0 + (rows + tile - 1) * xs1 + 63 * xs2 >= 2**31
            or 3 * os0 + (rows + tile - 1) * os1 + 63 * os2 >= 2**31):
        row = row.to(tl.int64)
        group = group.to(tl.int64)
        mode = mode.to(tl.int64)
    field = tl.load(x + group * xs0 + row[:, None] * xs1 + mode[None, :] * xs2,
                    row[:, None] < rows, 0)
    matrix = tl.load(weight + group * ws0 + mode[:, None] * ws1 + mode[None, :] * ws2)
    mixed = tl.dot(field.to(tl.bfloat16), matrix, out_dtype=tl.float32) + field.to(tl.float32)
    tl.store(out + group * os0 + row[:, None] * os1 + mode[None, :] * os2,
             mixed, row[:, None] < rows)


@triton_op("alphabet::grouped_pole_residual", mutates_args=())
def grouped_pole_residual(x: torch.Tensor, weight: torch.Tensor, mode_major: bool, keep_fp32: bool = False) -> torch.Tensor:
    groups, rows, width = x.shape
    if mode_major:
        result = x.new_empty((groups, width, rows), dtype=torch.bfloat16).transpose(1, 2)
    else:
        result = x.new_empty(x.shape, dtype=torch.float32 if keep_fp32 else torch.bfloat16)
    key = f"pole_rows/{x.dtype}/{result.dtype}/{int(x.stride(1)==1)}"
    tile = 128 if selected(key, rows, width, mode_major, x.device) else 64
    wrap_triton(_pole_residual_kernel)[(triton.cdiv(rows, tile), groups)](
        x, weight, result, rows, *x.stride(), *weight.stride(), *result.stride(),
        tile, num_warps=4,
    )
    return result


@custom_op("alphabet::hopper_grouped_pole_residual", mutates_args=(), device_types="cuda")
def hopper_grouped_pole_residual(x: torch.Tensor, weight: torch.Tensor, mode_major: bool,
                                 keep_fp32: bool = False) -> torch.Tensor:
    # The grouped Lindblad adjoint consumes a fixed mode-major physical layout.
    # Launch with runtime strides at the native operator boundary.
    return grouped_pole_residual(x, weight, mode_major, keep_fp32)


@hopper_grouped_pole_residual.register_fake
def _fake_hopper_grouped_pole_residual(x, weight, mode_major, keep_fp32=False):
    groups, rows, width = x.shape
    if mode_major:
        return x.new_empty((groups, width, rows), dtype=torch.bfloat16).transpose(1, 2)
    return x.new_empty(x.shape, dtype=torch.float32 if keep_fp32 else torch.bfloat16)
