from pathlib import Path
from functools import cache
import ctypes as ct

import torch

from .cuda_nvrtc import _CudaModule, _ensure_context
from .fused_stem_ops import _compile_source


@cache
def _module(device):
    source = Path(__file__).with_suffix(".cu").read_text()
    module = _CudaModule(_compile_source(torch.cuda.get_device_capability(device), source), device)
    module.load_function("channel_cayley_forward", 0)
    module.load_function("channel_cayley_backward", 0)
    return module


@torch.library.custom_op("alphabet::channel_cayley", mutates_args=(), device_types="cuda")
def residual(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    real, imag = _fake(raw)
    _launch(raw, "channel_cayley_forward", (raw,), (real, imag))
    return real, imag


@residual.register_fake
def _fake(raw):
    shape = (raw.shape[0], 4, 4)
    return raw.new_empty(shape), raw.new_empty(shape)


def _setup(ctx, inputs, output):
    ctx.save_for_backward(*output)


def _launch(reference, name, inputs, outputs):
    count = reference.shape[0]
    if count:
        packed = [x.contiguous() for x in inputs]
        device = reference.get_device()
        with torch.cuda.device(device):
            module = _module(device)
            _ensure_context(module.driver, device)
            args = [ct.c_void_p(x.data_ptr()) for x in (*packed, *outputs)]
            module.launch(name, ((count+3)//4, 1, 1), (128, 1, 1), 0,
                          torch.cuda.current_stream(device).cuda_stream, [*args, ct.c_int(count)])


@torch.library.custom_op("alphabet::channel_cayley_gradient", mutates_args=(), device_types="cuda")
def _gradient(real: torch.Tensor, imag: torch.Tensor, gr: torch.Tensor, gi: torch.Tensor) -> torch.Tensor:
    result = _fake_gradient(real, imag, gr, gi)
    _launch(real, "channel_cayley_backward", (real, imag, gr, gi), (result,))
    return result


@_gradient.register_fake
def _fake_gradient(real, imag, gr, gi):
    return real.new_empty((real.shape[0], 16))


def _backward(ctx, gr, gi):
    return _gradient(*ctx.saved_tensors, gr, gi)


residual.register_autograd(_backward, setup_context=_setup)
