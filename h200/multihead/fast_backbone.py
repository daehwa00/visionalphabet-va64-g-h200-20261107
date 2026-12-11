"""Opt-in native FP8 projections with BF16 straight-through training adjoints."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from alphabet.memory_backbone import SwiGLU

FP8_GEMM_CALLS = 0


def _quantize(x: Tensor) -> tuple[Tensor, Tensor]:
    # Per-tensor scaling is supported by both Ada and Hopper.
    inverse_scale = (x.detach().abs().amax().float() / 448.0).clamp_min(1e-12)
    scaled = x.float() / inverse_scale
    return scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn), inverse_scale


@torch.library.custom_op("alphabet_fast_backbone::fp8_gemm", mutates_args=(), device_types="cuda")
def _fp8_gemm(x: Tensor, weight: Tensor) -> Tensor:
    global FP8_GEMM_CALLS
    FP8_GEMM_CALLS += 1
    rows = x.reshape(-1, x.shape[-1])
    m, k = rows.shape
    n = weight.shape[0]
    pad_k, pad_n = (-k) % 16, (-n) % 16
    if pad_k:
        rows = F.pad(rows, (0, pad_k))
    if pad_k or pad_n:
        weight = F.pad(weight, (0, pad_k, 0, pad_n))
    left, scale_left = _quantize(rows.contiguous())
    right, scale_right = _quantize(weight.contiguous())
    result = torch._scaled_mm(
        left, right.T, scale_left, scale_right,
        out_dtype=torch.bfloat16, use_fast_accum=False,
    )
    return result[:, :n].contiguous().view(*x.shape[:-1], n)


@_fp8_gemm.register_fake
def _fp8_gemm_fake(x, weight):
    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.bfloat16)


def _save_inputs(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _bf16_adjoint(ctx, upstream):
    x, weight = ctx.saved_tensors
    dy = upstream.reshape(-1, weight.shape[0]).to(torch.bfloat16)
    x_flat = x.reshape(-1, x.shape[-1]).to(torch.bfloat16)
    dx = (dy @ weight.to(torch.bfloat16)).view_as(x).to(x.dtype) if ctx.needs_input_grad[0] else None
    dw = (dy.T @ x_flat).to(weight.dtype) if ctx.needs_input_grad[1] else None
    return dx, dw


_fp8_gemm.register_autograd(_bf16_adjoint, setup_context=_save_inputs)


def _project(x, weight, bias):
    if not (x.is_cuda and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
            and x.numel() > 0):
        return F.linear(x, weight, bias)
    result = _fp8_gemm(x.to(torch.bfloat16), weight.to(torch.bfloat16))
    if bias is not None:
        result = result + bias.to(result.dtype)
    return result


class NativeFP8Linear(nn.Linear):
    uses_native_fp8 = True

    def forward(self, x):
        return _project(x, self.weight, self.bias)


class NativeFP8PointwiseConv(nn.Conv2d):
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        return _project(x, self.weight[:, :, 0, 0], self.bias).permute(0, 3, 1, 2)


def enable_native_fp8(model, device):
    """Keep scan-specific projections, unitary transforms and the head in BF16."""
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("The FP8 benchmark requires sm_90")
    attention_projections = {"qkv", "drive_projection", "out_proj", "input_projection"}
    for name, layer in model.backbone.named_modules():
        parts = name.split(".")
        leaf = parts[-1]
        allowed = leaf in attention_projections or "write_adapter" in parts
        parent = model.backbone.get_submodule(".".join(parts[:-1])) if name else None
        if type(layer) is nn.Linear and min(layer.in_features, layer.out_features) >= 64:
            if allowed or isinstance(parent, SwiGLU):
                layer.__class__ = NativeFP8Linear
        elif (type(layer) is nn.Conv2d and allowed and layer.kernel_size == (1, 1)
              and layer.stride == (1, 1) and layer.dilation == (1, 1)
              and layer.padding == (0, 0) and layer.groups == 1
              and min(layer.in_channels, layer.out_channels) >= 64):
            layer.__class__ = NativeFP8PointwiseConv
    converted = sum(isinstance(layer, (NativeFP8Linear, NativeFP8PointwiseConv))
                    for layer in model.backbone.modules())
    if not converted:
        raise RuntimeError("No backbone projections were converted to FP8")
    return converted
