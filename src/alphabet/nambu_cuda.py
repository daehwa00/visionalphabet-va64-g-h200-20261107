"""CUDA dispatch for the early and late fused readouts."""
import ctypes
from functools import cache
from pathlib import Path

import torch
from torch import Tensor
from torch.library import custom_op

from alphabet.cuda_nvrtc import _CudaModule, _ensure_context
from alphabet.fused_stem_ops import _compile_source

TYPES = {torch.float32: "fp32", torch.bfloat16: "bf16"}
SOURCE = Path(__file__).with_name("nambu_su11_rms.cu")


def ptx(capability):
    return _compile_source(capability, SOURCE.read_text())


@cache
def module(device):
    return _CudaModule(ptx(torch.cuda.get_device_capability(device)), device)


def launch(name, source, blocks, weights, args):
    device = source.get_device()
    with torch.cuda.device(device):
        loaded = module(device)
        _ensure_context(loaded.driver, device)
        if name not in loaded.functions:
            loaded.load_function(name, 0)
        real = ctypes.c_double if weights.dtype == torch.float64 else ctypes.c_float
        operands = [ctypes.c_void_p(v.data_ptr()) if isinstance(v, Tensor)
                    else real(v) if isinstance(v, float) else ctypes.c_int(v) for v in args]
        loaded.launch(name, (blocks, 1, 1), (128, 1, 1), 0,
                      torch.cuda.current_stream(device).cuda_stream, operands)


def fake_forward(source, weights, modes, eps, grouped):
    shape = source.shape[1:-2] if grouped else source.shape[:-2]
    return source.new_empty((*shape, 2*modes), dtype=weights.dtype)


def fused_forward(source, weights, modes, eps, grouped):
    result = fake_forward(source, weights, modes, eps, grouped)
    pixels = result.numel() // (2*modes)
    per_cta = 128 // modes
    launch(f"nambu_forward_{modes}_{TYPES[source.dtype]}", source,
           (pixels + per_cta - 1)//per_cta, weights,
           (source, weights, pixels, grouped, eps, result))
    return result


@custom_op("alphabet::early_nambu_su11_rms_cuda", mutates_args=(), device_types="cuda")
def early(source: Tensor, weights: Tensor, modes: int, eps: float, grouped: bool) -> Tensor:
    return fused_forward(source, weights, modes, eps, grouped)


@custom_op("alphabet::late_nambu_su11_rms_cuda", mutates_args=(), device_types="cuda")
def late(source: Tensor, weights: Tensor, modes: int, eps: float, grouped: bool) -> Tensor:
    return fused_forward(source, weights, modes, eps, grouped)


@custom_op("alphabet::nambu_su11_rms_cuda_backward", mutates_args=(), device_types="cuda")
def backward(source: Tensor, weights: Tensor, dy: Tensor, modes: int,
             eps: float, grouped: bool) -> tuple[Tensor, Tensor]:
    dx, dw = fake_backward(source, weights, dy, modes, eps, grouped)
    pixels = dy.numel() // (2*modes)
    per_cta = 128 // modes
    stride = 16*per_cta
    blocks = (pixels + stride - 1)//stride
    tiles = blocks*per_cta
    pieces = weights.new_empty((tiles, weights.numel()))
    launch(f"nambu_backward_{modes}_{TYPES[source.dtype]}", source, blocks, weights,
           (source, weights, dy.contiguous(), pixels, grouped, eps, dx, pieces))
    launch(f"nambu_reduce_{TYPES[weights.dtype]}", source, weights.numel()//32, weights,
           (pieces, tiles, weights.numel(), dw))
    return dx, dw


@backward.register_fake
def fake_backward(source, weights, dy, modes, eps, grouped):
    return source.new_empty(source.shape), weights.new_empty(weights.shape)


def save(ctx, inputs, output):
    source, weights, ctx.modes, ctx.eps, ctx.grouped = inputs
    ctx.save_for_backward(source, weights)


def differentiate(ctx, dy):
    dx, dw = backward(*ctx.saved_tensors, dy, ctx.modes, ctx.eps, ctx.grouped)
    return dx, dw, None, None, None


for op in (early, late):
    op.register_fake(fake_forward)
    op.register_autograd(differentiate, setup_context=save)
