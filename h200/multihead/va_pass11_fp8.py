"""Opt-in native FP8 GEMMs for the two SwiGLU projections."""

from __future__ import annotations
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from alphabet.memory_backbone import SwiGLU
from alphabet.tiled_swiglu_rmsnorm import packed_swiglu_vec2d


import ctypes
from functools import cache
from alphabet.cuda_nvrtc import _CudaModule, _ensure_context
from alphabet.fused_stem_ops import _compile_source


_TRANSPOSE_SOURCE = r"""
// All matrices are already padded to multiples of 16 for scaled GEMM.
// Separate the four byte lanes by rows, then read contiguous groups of rows.
extern "C" __global__ void packed_transpose(
    const unsigned *src, unsigned *dst, int m, int n) {
    __shared__ unsigned tile[128][33];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int col = blockIdx.x * 32 + lane;
    int base = blockIdx.y * 128;
    #pragma unroll
    for (int r = warp; r < 128; r += 8) {
        unsigned v = 0;
        if (base + r < m && col < n / 4)
            v = src[(base + r) * (n / 4) + col];
        tile[(r % 4) * 32 + r / 4][lane] = v;
    }
    __syncthreads();
    int row = base / 4 + lane;
    #pragma unroll
    for (int c = warp; c < 32; c += 8) {
        int out = blockIdx.x * 128 + c * 4;
        if (row < m / 4 && out < n) {
            unsigned a = tile[lane][c], b = tile[32 + lane][c];
            unsigned d = tile[64 + lane][c], e = tile[96 + lane][c];
            unsigned ab0 = __byte_perm(a,b,0x5140), ab1 = __byte_perm(a,b,0x7362);
            unsigned de0 = __byte_perm(d,e,0x5140), de1 = __byte_perm(d,e,0x7362);
            dst[(out + 0) * (m / 4) + row] = __byte_perm(ab0,de0,0x5410);
            dst[(out + 1) * (m / 4) + row] = __byte_perm(ab0,de0,0x7632);
            dst[(out + 2) * (m / 4) + row] = __byte_perm(ab1,de1,0x5410);
            dst[(out + 3) * (m / 4) + row] = __byte_perm(ab1,de1,0x7632);
        }
    }
}
"""


@cache
def _module(device):
    image = _compile_source(torch.cuda.get_device_capability(device), _TRANSPOSE_SOURCE)
    module = _CudaModule(image, device)
    module.load_function("packed_transpose", 0)
    return module


@torch.library.custom_op("alphabet_pass11::fp8_transpose", mutates_args=(), device_types="cuda")
def _transpose(x: Tensor) -> Tensor:
    m, n = x.shape
    assert x.element_size() == 1 and m % 16 == n % 16 == 0
    x = x.contiguous()
    result = x.new_empty((n, m))
    device = x.get_device()
    with torch.cuda.device(device):
        module = _module(device)
        _ensure_context(module.driver, device)
        args = [ctypes.c_void_p(x.data_ptr()), ctypes.c_void_p(result.data_ptr()),
                ctypes.c_int(m), ctypes.c_int(n)]
        module.launch("packed_transpose", ((n + 127) // 128, (m + 127) // 128, 1),
                      (256, 1, 1), 0, torch.cuda.current_stream(device).cuda_stream, args)
    return result


@_transpose.register_fake
def _fake_transpose(x):
    return x.new_empty((x.shape[1], x.shape[0]))


def _pack(matrix: Tensor, dtype: torch.dtype):
    limit = torch.finfo(dtype).max
    scale = matrix.detach().abs().amax().float().clamp_min(1e-12) / limit
    rounded = (matrix.float() / scale).clamp(-limit, limit).to(dtype)
    return F.pad(rounded, (0, -matrix.shape[1] % 16, 0, -matrix.shape[0] % 16)), scale.reshape(1)


@torch.library.custom_op("alphabet_pass11::native_scaled_mm", mutates_args=(), device_types="cuda")
def _native_mm(a: Tensor, b: Tensor, scale_a: Tensor, scale_b: Tensor, result_fp32: bool) -> Tensor:
    dtype = torch.float32 if result_fp32 else torch.bfloat16
    return torch._scaled_mm(a, b, scale_a, scale_b, out_dtype=dtype, use_fast_accum=False)


@_native_mm.register_fake
def _fake_mm(a, b, scale_a, scale_b, result_fp32):
    return a.new_empty(
        (a.shape[0], b.shape[1]), dtype=torch.float32 if result_fp32 else torch.bfloat16
    )


def _mm(a, b, scale_a, scale_b, dtype):
    return _native_mm(a, b, scale_a, scale_b, dtype == torch.float32)


class _Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        rows = x.reshape(-1, x.shape[-1])
        a, sa = _pack(rows, torch.float8_e4m3fn)
        w, sw = _pack(weight, torch.float8_e4m3fn)
        y = _mm(a, w.T, sa, sw, torch.bfloat16)
        ctx.save_for_backward(a, w, sa, sw)
        ctx.input_shape = x.shape
        ctx.weight_shape = weight.shape
        ctx.input_dtype = x.dtype
        return y[: rows.shape[0], : weight.shape[0]].reshape(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad):
        a, w, sa, sw = ctx.saved_tensors
        dy = grad.reshape(-1, grad.shape[-1])
        d, sd = _pack(dy, torch.float8_e5m2)
        dx = _mm(d, w.T.contiguous().T, sd, sw, torch.bfloat16)
        dw = _mm(_transpose(d), _transpose(a).T, sd, sa, torch.float32)
        n, k = ctx.weight_shape
        return dx[: dy.shape[0], :k].reshape(ctx.input_shape).to(ctx.input_dtype), dw[:n, :k]


class NativeFP8SwiGLU(SwiGLU):
    def _update(self, x: Tensor, normalized: Tensor) -> Tensor:
        if (
            not x.is_cuda
            or not torch.is_autocast_enabled("cuda")
            or torch.get_autocast_dtype("cuda") != torch.bfloat16
        ):
            return super()._update(x, normalized)
        joint = _Projection.apply(normalized, self.value_gate.weight).contiguous()
        activated = packed_swiglu_vec2d(joint)
        return x + _Projection.apply(activated, self.output.weight)


def enable_fp8_backbone(model: nn.Module) -> nn.Module:
    device = next(model.parameters()).device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (8, 9):
        raise ValueError("Native FP8 backbone requires sm_89 or later")
    blocks = [module for module in model.backbone.modules() if type(module) is SwiGLU]
    if len(blocks) != 14:
        raise ValueError(f"Expected 14 SwiGLU blocks, got {len(blocks)}")
    for block in blocks:
        block.__class__ = NativeFP8SwiGLU
    return model
