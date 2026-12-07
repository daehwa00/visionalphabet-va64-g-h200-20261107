"""Fuse a packed residual sum with channel RMS normalization and its adjoint."""
import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton


@triton.jit
def _residual_rms_f(left, right, weight, residual, normalized, inverse, rows,
                    width: tl.constexpr, eps: tl.constexpr, R: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    col = tl.arange(0, C)
    offset = row[:, None] * width + col[None, :]
    active = (row[:, None] < rows) & (col[None, :] < width)
    a = tl.load(left + offset, active, 0).to(tl.float32)
    b = tl.load(right + offset, active, 0).to(tl.float32)
    z = (a + b).to(residual.dtype.element_ty).to(tl.float32)
    weight_value = tl.load(weight + col, col < width, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(z * z, 1) / width + eps)
    tl.store(residual + offset, z, active)
    tl.store(normalized + offset, z * inv[:, None] * weight_value[None, :], active)
    tl.store(inverse + row, inv, row < rows)


@triton.jit
def _residual_rms_b(z, weight, inv, dy, skip, dx, partial, rows, width: tl.constexpr,
                    R: tl.constexpr, C: tl.constexpr, has_skip: tl.constexpr):
    pid = tl.program_id(0)
    col = tl.arange(0, C)
    scale = tl.load(weight + col, col < width, 0).to(tl.float32)
    accum = tl.full((R, C), 0, tl.float32)
    for start in range(pid.to(tl.int64) * R, rows, tl.num_programs(0) * R):
        row = start + tl.arange(0, R)
        offset = row[:, None] * width + col[None, :]
        active = (row[:, None] < rows) & (col[None, :] < width)
        inverse = tl.load(inv + row, row < rows, 0)
        normalized = tl.load(z + offset, active, 0).to(tl.float32) * inverse[:, None]
        g = tl.load(dy + offset, active, 0).to(tl.float32)
        gw = g * scale[None, :]
        proj = tl.sum(gw * normalized, 1)
        delta = ((gw - (normalized / width) * proj[:, None]) * inverse[:, None]).to(z.dtype.element_ty)
        if has_skip:
            delta = delta.to(tl.float32) + tl.load(skip + offset, active, 0).to(tl.float32)
        tl.store(dx + offset, delta, active)
        accum += g * normalized
    tl.store(partial + pid * width + col, tl.sum(accum, 0), col < width)


@triton_op("alphabet::residual_channel_norm", mutates_args=())
def residual_norm(left: torch.Tensor, right: torch.Tensor, weight: torch.Tensor, eps: float
                  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = left.shape[-1]
    rows = left.numel() // width
    z = torch.empty_like(left, dtype=weight.dtype)
    y = torch.empty_like(z)
    inv = z.new_empty(z.shape[:-1], dtype=torch.float32)
    cols = triton.next_power_of_2(width)
    tile = max(1, min(8, 1024 // cols))
    wrap_triton(_residual_rms_f)[(triton.cdiv(rows,tile),)](
        left, right, weight, z, y, inv, rows, width, eps, tile, cols, enable_fp_fusion=False)
    return z, y, inv


@torch.compiler.assume_constant_result
def _sm_count(device):
    return torch.cuda.get_device_properties(device).multi_processor_count


@triton_op("alphabet::residual_channel_norm_backward", mutates_args=())
def _residual_backward(z: torch.Tensor, w: torch.Tensor, inv: torch.Tensor,
                       dy: torch.Tensor, skip: torch.Tensor, has_skip: bool
                       ) -> tuple[torch.Tensor, torch.Tensor]:
    width = z.shape[-1]
    rows = z.numel() // width
    cols = triton.next_power_of_2(width)
    tile = max(1, min(16, 1024 // cols))
    ctas = min(triton.cdiv(rows,tile), 8 * _sm_count(z.device))
    dx = torch.empty_like(z)
    partial = z.new_empty((ctas,width),dtype=torch.float32)
    wrap_triton(_residual_rms_b)[(ctas,)](z,w,inv,dy,skip,dx,partial,rows,width,tile,cols,has_skip,enable_fp_fusion=False)
    return dx, partial.sum(0).to(w.dtype)


def _save(ctx, inputs, output):
    left,right,weight,eps = inputs
    z,_,inv = output
    ctx.mark_non_differentiable(inv)
    ctx.set_materialize_grads(False)
    ctx.saved_eps = eps
    ctx.input_dtypes = (left.dtype,right.dtype)
    ctx.save_for_backward(z,weight,inv)


def _backward(ctx, skip, dy, unused):
    z,w,inv = ctx.saved_tensors
    if dy is None:
        dx,dw = skip,None
    elif torch.is_grad_enabled():
        val=z.float()
        norm=val*torch.rsqrt(val.square().mean(-1,keepdim=True)+ctx.saved_eps)
        g=dy.float()*w.float()
        dx=((g-norm*(g*norm).mean(-1,keepdim=True))*torch.rsqrt(val.square().mean(-1,keepdim=True)+ctx.saved_eps)).to(z.dtype)
        dx=dx if skip is None else dx+skip
        dw=(dy.float()*norm).reshape(-1,w.numel()).sum(0).to(w.dtype)
    else:
        dx,dw=_residual_backward(z,w,inv,dy.contiguous(),z if skip is None else skip.contiguous(),skip is not None)
    dl,dr=ctx.input_dtypes
    return (dx.to(dl) if dx is not None else None, dx.to(dr) if dx is not None else None, dw, None)


residual_norm.register_autograd(_backward,setup_context=_save)
