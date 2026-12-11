"""Work-efficient affine prefix composition and its reverse-mode adjoint."""

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch import Tensor

_library = torch.library.Library("alphabet_lm", "DEF")
_library.define("scan(Tensor matrix, Tensor drive) -> Tensor")
_library.define("adjoint(Tensor matrix, Tensor states, Tensor gradient) -> (Tensor, Tensor)")


@torch.library.register_fake("alphabet_lm::scan")
def _scan_fake(matrix, drive):
    return torch.empty_like(drive)


@torch.library.register_fake("alphabet_lm::adjoint")
def _adjoint_fake(matrix, states, gradient):
    return torch.empty_like(matrix), torch.empty_like(states)


def _save(ctx, inputs, output):
    matrix, _ = inputs
    ctx.save_for_backward(matrix, output)


def _backward(ctx, gradient):
    matrix, states = ctx.saved_tensors
    return torch.ops.alphabet_lm.adjoint(matrix, states, gradient.contiguous())


torch.library.register_autograd("alphabet_lm::scan", _backward, setup_context=_save)


_library.define("evolution(Tensor u, Tensor delta, Tensor poles, Tensor feedback, float eta) -> Tensor")
_library.define(
    "evolution_backward(Tensor u, Tensor delta, Tensor poles, Tensor feedback,"
    " Tensor states, Tensor gradient, float eta) -> (Tensor, Tensor, Tensor, Tensor)"
)
_library.define("readout(Tensor states, Tensor channel, Tensor local, Tensor obs, float eps) -> Tensor")
_library.define(
    "readout_backward(Tensor states, Tensor channel, Tensor local, Tensor obs,"
    " Tensor gradient, float eps) -> (Tensor, Tensor, Tensor, Tensor)"
)


@torch.library.register_fake("alphabet_lm::evolution")
def _evolution_fake(u, delta, poles, feedback, eta):
    return u.new_empty((*u.shape[:3], poles.shape[1], *u.shape[3:]))


@torch.library.register_fake("alphabet_lm::evolution_backward")
def _evolution_backward_fake(u, delta, poles, feedback, states, gradient, eta):
    return tuple(x.new_empty(x.shape) for x in (u, delta, poles, feedback))


@torch.library.register_fake("alphabet_lm::readout")
def _readout_fake(states, channel, local, obs, eps):
    return states.new_empty((*states.shape[:2], 2 * states.shape[2] * states.shape[4]))


@torch.library.register_fake("alphabet_lm::readout_backward")
def _readout_backward_fake(states, channel, local, obs, gradient, eps):
    return tuple(x.new_empty(x.shape) for x in (states, channel, local, obs))


def _save_evolution(ctx, inputs, output):
    u, delta, poles, feedback, ctx.eta = inputs
    ctx.save_for_backward(u, delta, poles, feedback, output)


def _backward_evolution(ctx, gradient):
    return (*torch.ops.alphabet_lm.evolution_backward(
        *ctx.saved_tensors, gradient.contiguous(), ctx.eta,
    ), None)


def _save_readout(ctx, inputs, output):
    states, channel, local, obs, ctx.eps = inputs
    ctx.save_for_backward(states, channel, local, obs)


def _backward_readout(ctx, gradient):
    return (*torch.ops.alphabet_lm.readout_backward(
        *ctx.saved_tensors, gradient.contiguous(), ctx.eps,
    ), None)


torch.library.register_autograd("alphabet_lm::evolution", _backward_evolution, setup_context=_save_evolution)
torch.library.register_autograd("alphabet_lm::readout", _backward_readout, setup_context=_save_readout)


@lru_cache(maxsize=1)
def load_cuda_scan():
    """Build the selected GPU target before compilation or CUDA Graph capture."""
    from torch.utils.cpp_extension import load

    src = Path(__file__).parent
    flags = ["-O3", "-Xptxas=-v"]
    # Pod builds select one target. Offline compiler audits can keep both.
    target = os.environ.get("ALPHABET_LM_CUDA_ARCH")
    if target is not None and target not in ("89", "90"):
        raise ValueError("Unsupported CUDA build target")
    for sm in ((target,) if target else (89, 90)):
        flags.extend(["-gencode", f"arch=compute_{sm},code=sm_{sm}"])
    return load(
        name="alphabet_lm_cuda_opt",
        sources=[str(src / name) for name in ("alphabet_lm_binding.cpp", "alphabet_lm_scan.cu", "alphabet_lm_readout.cu")],
        extra_cuda_cflags=flags,
        is_python_module=False,
        verbose=os.environ.get("ALPHABET_LM_VERBOSE_BUILD") == "1",
    )


def sequential_scan(matrix: Tensor, drive: Tensor) -> Tensor:
    """Independent recurrence with time on axis 1 and arbitrary lane dimensions."""
    if drive.shape[1] == 0:
        return drive.clone()
    state = torch.zeros_like(drive[:, 0])
    states = []
    for m_t, b_t in zip(matrix.unbind(1), drive.unbind(1)):
        state = (m_t @ state.unsqueeze(-1)).squeeze(-1) + b_t
        states.append(state)
    return torch.stack(states, dim=1)


def affine_scan(matrix: Tensor, drive: Tensor) -> Tensor:
    if not drive.is_cuda:
        return sequential_scan(matrix, drive)
    if not torch.compiler.is_compiling():
        load_cuda_scan()
    lanes = drive.shape[2:-1].numel()
    matrix = matrix.reshape(*matrix.shape[:2], lanes, 4).contiguous()
    packed = drive.reshape(*drive.shape[:2], lanes, 2).contiguous()
    return torch.ops.alphabet_lm.scan(matrix, packed).reshape_as(drive)
