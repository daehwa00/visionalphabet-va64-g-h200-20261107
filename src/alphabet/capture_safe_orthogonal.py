"""CUDA-Graph-safe replacement for PyTorch's matrix-exp orthogonal map.

PyTorch's orthogonal parametrization uses ``torch.matrix_exp``.  That is a
good general-purpose implementation, but its CUDA implementation is not a
stable capture boundary for a whole VisionAlphabet training step.  This
module keeps PyTorch's dynamic-trivialization representation exactly as-is
and replaces only the exponential evaluation with a fixed computation graph.
"""

from __future__ import annotations

import math
import os
from typing import Final

import torch
from torch import Tensor, nn

DEFAULT_TAYLOR_DEGREE: Final = 14
DEFAULT_SCALING_STEPS: Final = 2
_PADE13: Final = (
    64764752532480000, 32382376266240000, 7771770303897600, 1187353796428800,
    129060195264000, 10559470521600, 670442572800, 33522128640, 1323241920, 40840800,
    960960, 16380, 182, 1,
)


@torch.library.custom_op("alphabet::ortho_mm", mutates_args=())
def _ortho_mm(left: Tensor, right: Tensor) -> Tensor:
    # Keep the polynomial opaque to Inductor's GEMM template epilogue fusion.
    with torch.amp.autocast(device_type=left.device.type, enabled=False):
        # The stem and its block adjoint use small, dense FP64 squares.
        # Keep both the polynomial and its accumulation in double precision.
        n = left.shape[0]
        if (left.is_cuda and left.dtype == right.dtype == torch.float64
                and left.shape == right.shape == (n, n) and 0 < n <= 256 and n % 16 == 0
                and left.is_contiguous() and right.is_contiguous() and left.device == right.device):
            from .small_square import square_product
            return square_product(left, right)
        return torch.mm(left, right)


@_ortho_mm.register_fake
def _ortho_mm_fake(left: Tensor, right: Tensor) -> Tensor:
    return left.new_empty((left.shape[0], right.shape[1]))


def _save_ortho_mm_inputs(ctx, inputs, output) -> None:  # noqa: ANN001, ARG001
    ctx.save_for_backward(*inputs)


def _backward_ortho_mm(ctx, gradient: Tensor) -> tuple[Tensor, Tensor]:  # noqa: ANN001
    left, right = ctx.saved_tensors
    with torch.amp.autocast(device_type=left.device.type, enabled=False):
        return _ortho_mm(gradient, right.mT), _ortho_mm(left.mT, gradient)


_ortho_mm.register_autograd(_backward_ortho_mm, setup_context=_save_ortho_mm_inputs)


def fixed_taylor_matrix_exp(
    matrix: Tensor,
    *,
    taylor_degree: int = DEFAULT_TAYLOR_DEGREE,
    scaling_steps: int = DEFAULT_SCALING_STEPS,
    compute_dtype: torch.dtype | None = None,
) -> Tensor:
    """Approximate ``exp(matrix)`` with a fixed capture-safe FP32 graph.

    The default degree-14 polynomial uses Paterson-Stockmeyer blocks.
    Other degrees retain the configurable Horner evaluation.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        message = f"expected one square matrix, got shape={tuple(matrix.shape)}"
        raise ValueError(message)
    if not matrix.is_floating_point():
        message = f"expected floating-point matrix, got dtype={matrix.dtype}"
        raise TypeError(message)
    if taylor_degree < 1:
        message = f"taylor_degree must be positive, got {taylor_degree}"
        raise ValueError(message)
    if scaling_steps < 0:
        message = f"scaling_steps must be non-negative, got {scaling_steps}"
        raise ValueError(message)
    if compute_dtype not in (None, torch.float32, torch.float64):
        message = f"compute_dtype must be float32 or float64, got {compute_dtype}"
        raise ValueError(message)

    if compute_dtype is None and matrix.dtype in (torch.float16, torch.bfloat16):
        compute_dtype = torch.float32
    with torch.amp.autocast(device_type=matrix.device.type, enabled=False):
        active = matrix if compute_dtype is None else matrix.to(dtype=compute_dtype)
        identity = torch.eye(active.shape[0], dtype=active.dtype, device=active.device)
        scaled = active * (2.0**-scaling_steps)
        if taylor_degree == DEFAULT_TAYLOR_DEGREE:
            return _paterson_stockmeyer_14(scaled, identity, scaling_steps).to(matrix.dtype)
        result = identity
        for denominator in range(taylor_degree, 0, -1):
            result = identity + _ortho_mm(scaled, result) / denominator
        for _ in range(scaling_steps):
            result = _ortho_mm(result, result)
        return result.to(dtype=matrix.dtype)


def _paterson_stockmeyer_14(scaled: Tensor, identity: Tensor, scaling_steps: int) -> Tensor:
    squared = _ortho_mm(scaled, scaled)
    cubed = _ortho_mm(squared, scaled)
    fourth = _ortho_mm(squared, squared)
    powers = (identity, scaled, squared, cubed)

    def block(start: int, count: int) -> Tensor:
        value = powers[0] / math.factorial(start)
        for i in range(1, count):
            value = value + powers[i] / math.factorial(start + i)
        return value

    result = block(12, 3)
    for start in (8, 4):
        result = _ortho_mm(result, fourth) + block(start, 4)
    residual = _ortho_mm(result, fourth) + (scaled + squared / 2 + cubed / 6)
    # Square I + R while keeping unit diagonal entries out of the matmuls.
    for _ in range(scaling_steps):
        residual = 2 * residual + _ortho_mm(residual, residual)
    return identity + residual


def fixed_pade_matrix_exp(matrix: Tensor, *, scaling_steps: int = 3) -> Tensor:
    """Evaluate Higham's Padé [13/13] in double precision with fixed scaling.

    The caller selects scaling so the scaled matrix has 1-norm at most 5.37.
    This is a numerical alternative to ATen's adaptive Taylor implementation.
    """
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Padé matrix exponential requires a square 2D input")
    if not (matrix.is_floating_point() or matrix.is_complex()) or scaling_steps < 0:
        raise ValueError("Padé requires floating-point or complex input and nonnegative scaling")
    with torch.amp.autocast(device_type=matrix.device.type, enabled=False):
        dtype = torch.complex128 if matrix.is_complex() else torch.float64
        a = matrix.to(dtype) * (2.0**-scaling_steps)
        identity = torch.eye(a.shape[0], dtype=dtype, device=a.device)
        a2 = a @ a
        a4 = a2 @ a2
        a6 = a4 @ a2
        b = _PADE13
        u = a @ (
            a6 @ (b[13] * a6 + b[11] * a4 + b[9] * a2)
            + b[7] * a6 + b[5] * a4 + b[3] * a2 + b[1] * identity
        )
        v = (
            a6 @ (b[12] * a6 + b[10] * a4 + b[8] * a2)
            + b[6] * a6 + b[4] * a4 + b[2] * a2 + b[0] * identity
        )
        result = torch.linalg.solve_ex(v - u, v + u, check_errors=False).result
        for _ in range(scaling_steps):
            result = result @ result
        return result.to(matrix.dtype)


class CaptureSafeMatrixExpOrthogonal(nn.Module):
    """Drop-in forward map for PyTorch matrix-exp dynamic trivialization."""

    base: Tensor

    def __init__(
        self,
        shape: torch.Size | tuple[int, ...],
        base: Tensor,
        *,
        taylor_degree: int = DEFAULT_TAYLOR_DEGREE,
        scaling_steps: int = DEFAULT_SCALING_STEPS,
        compute_dtype: torch.dtype | None = None,
        pade: bool = False,
    ) -> None:
        super().__init__()
        if len(shape) != 2:
            message = f"expected a matrix shape, got {tuple(shape)}"
            raise ValueError(message)
        if taylor_degree < 1:
            message = f"taylor_degree must be positive, got {taylor_degree}"
            raise ValueError(message)
        if scaling_steps < 0:
            message = f"scaling_steps must be non-negative, got {scaling_steps}"
            raise ValueError(message)

        rows, columns = int(shape[-2]), int(shape[-1])
        expected_base_shape = (max(rows, columns), max(rows, columns))
        if tuple(base.shape) != expected_base_shape:
            message = (
                f"expected dynamic-trivialization base shape {expected_base_shape}, "
                f"got {tuple(base.shape)}"
            )
            raise ValueError(message)
        self.shape = torch.Size((rows, columns))
        self.taylor_degree = taylor_degree
        self.scaling_steps = scaling_steps
        self.compute_dtype = compute_dtype
        self.pade = pade
        self.register_buffer("base", base)
        self.base = base

    def forward(self, coordinates: Tensor) -> Tensor:
        rows, columns = coordinates.shape[-2:]
        transposed = rows < columns
        working = coordinates.mT if transposed else coordinates
        rows, columns = working.shape[-2:]

        lower = working.tril()
        if rows != columns:
            padding = lower.new_zeros((rows, rows - columns))
            lower = torch.cat((lower, padding), dim=-1)
        skew = lower - lower.mH
        if self.pade:
            orthogonal = fixed_pade_matrix_exp(skew, scaling_steps=self.scaling_steps)
        else:
            orthogonal = fixed_taylor_matrix_exp(
                skew,
                taylor_degree=self.taylor_degree,
                scaling_steps=self.scaling_steps,
                compute_dtype=self.compute_dtype,
            )
        if rows != columns:
            orthogonal = orthogonal[:, :columns]
        orthogonal = torch.matmul(self.base, orthogonal)
        return orthogonal.mT if transposed else orthogonal


def replace_matrix_exp_orthogonal_(
    module: nn.Module,
    name: str = "weight",
    *,
    taylor_degree: int = DEFAULT_TAYLOR_DEGREE,
    scaling_steps: int = DEFAULT_SCALING_STEPS,
    compute_dtype: torch.dtype | None = None,
    pade: bool = False,
) -> bool:
    """Replace one existing PyTorch matrix-exp parametrization in place.

    The containing ``ParametrizationList`` and its ``original`` parameter are
    retained.  The existing ``base`` tensor is registered on the replacement,
    preserving parameter identity, optimizer references, parameter count, and
    state-dict keys in both directions.
    """
    parametrizations = getattr(module, "parametrizations", None)
    if parametrizations is None or name not in parametrizations:
        return False
    parametrization_list = parametrizations[name]
    replacements: list[tuple[int, nn.Module]] = []
    for index, candidate in enumerate(parametrization_list):
        orthogonal_map = getattr(candidate, "orthogonal_map", None)
        if getattr(orthogonal_map, "name", None) != "matrix_exp":
            continue
        base = candidate._buffers.get("base")  # noqa: SLF001
        shape = getattr(candidate, "shape", None)
        if not isinstance(base, Tensor) or shape is None:
            message = "matrix-exp orthogonal parametrization must use dynamic trivialization"
            raise ValueError(message)
        replacement = CaptureSafeMatrixExpOrthogonal(
            shape,
            base,
            taylor_degree=taylor_degree,
            scaling_steps=scaling_steps,
            compute_dtype=compute_dtype,
            pade=pade,
        )
        replacement.train(candidate.training)
        replacements.append((index, replacement))

    for index, replacement in replacements:
        parametrization_list[index] = replacement
    return bool(replacements)


def prepare_capture_safe_orthogonal_(
    model: nn.Module,
    *,
    taylor_degree: int = DEFAULT_TAYLOR_DEGREE,
    scaling_steps: int = DEFAULT_SCALING_STEPS,
    compute_dtype: torch.dtype | None = None,
    auto: bool = True,
    respect_env: bool = True,
    pade: bool = False,
) -> tuple[str, ...]:
    """Replace every existing matrix-exp orthogonal parametrization in ``model``.

    Returns the qualified tensor paths that were changed.  Calling the
    function again is idempotent and returns an empty tuple.

    With ``respect_env``, the environment can force preparation on or off.
    In auto mode, callers opt in via ``auto``, which defaults to True.
    The polynomial uses ordinary PyTorch operations on CUDA and CPU and
    derives its matrix dimensions from each original parametrization.
    """
    policy = os.environ.get("ALPHABET_CAPTURE_SAFE_ORTHOGONAL", "auto") if respect_env else "on"
    if policy not in {"auto", "on", "off"}:
        raise ValueError(f"invalid ALPHABET_CAPTURE_SAFE_ORTHOGONAL: {policy!r}")
    if policy == "off" or (policy == "auto" and not auto):
        return ()

    replaced: list[str] = []
    for module_path, module in tuple(model.named_modules()):
        parametrizations = getattr(module, "parametrizations", None)
        if parametrizations is None:
            continue
        replaced.extend(
            f"{module_path}.{name}" if module_path else name
            for name in tuple(parametrizations.keys())
            if replace_matrix_exp_orthogonal_(
                module,
                name,
                taylor_degree=taylor_degree,
                scaling_steps=scaling_steps,
                compute_dtype=compute_dtype,
                pade=pade,
            )
        )
    return tuple(replaced)


__all__ = [
    "DEFAULT_SCALING_STEPS",
    "DEFAULT_TAYLOR_DEGREE",
    "CaptureSafeMatrixExpOrthogonal",
    "fixed_pade_matrix_exp",
    "fixed_taylor_matrix_exp",
    "prepare_capture_safe_orthogonal_",
    "replace_matrix_exp_orthogonal_",
]
