"""Opt-in real-valued execution of the fixed Method A Soft-Ball readout."""

from __future__ import annotations

import math
from collections.abc import Callable
from types import MethodType

import torch
from torch import Tensor, nn
from torch.nn import functional as F

Scan = Callable[[list[Tensor], Tensor, Tensor, str], Tensor]


class _Magnitude(torch.autograd.Function):
    """Real hypot with the complex-absolute convention at the origin."""

    @staticmethod
    def forward(real: Tensor, imag: Tensor) -> Tensor:
        return torch.hypot(real, imag)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs, output)

    @staticmethod
    def backward(ctx, grad):
        real, imag, norm = ctx.saved_tensors
        safe = torch.where(norm == 0, 1.0, norm)
        return grad * (real / safe), grad * (imag / safe)


def normalize(drive: Tensor) -> Tensor:
    """Return two normalized complex coordinates per pole, in split planes."""
    real, imag = (p.unflatten(-1, (32, 2)) for p in drive.float().chunk(2, -1))
    scale = torch.rsqrt(_Magnitude.apply(real, imag).square().sum(-1, keepdim=True) + 1.0)
    return torch.cat(((real * scale).flatten(-2), (imag * scale).flatten(-2)), -1)


def entries(normalized: Tensor) -> tuple[Tensor, Tensor]:
    ar, br = normalized[..., :64].unflatten(-1, (32, 2)).unbind(-1)
    ai, bi = normalized[..., 64:].unflatten(-1, (32, 2)).unbind(-1)
    cross_r, cross_i = ar * br + ai * bi, ai * br - ar * bi
    zero = torch.zeros_like(ar)
    real = torch.stack((ar, br, ar, _Magnitude.apply(ar, ai).square(), cross_r, br,
                        cross_r, _Magnitude.apply(br, bi).square()), -1)
    imag = torch.stack((-ai, -bi, ai, zero, cross_i, bi, -cross_i, zero), -1)
    return (real * 0.5).flatten(-2), (imag * 0.5).flatten(-2)


def _grouped_paths(
    normalized: Tensor, states: Tensor, dtype: torch.dtype, promote_sum: bool = False,
) -> Tensor:
    """Build mode-major MLP inputs directly from [v, complex, h, B,H,W,256]."""
    batch, height, width, _ = normalized.shape
    r, i = states.unbind(1)

    def matrix(x: Tensor) -> Tensor:
        x = x.reshape(2, 2, batch, height, width, 32, 8)
        x = x.flatten(0, 1).movedim(0, 3)
        return torch.cat((torch.zeros_like(x[..., :1]), x), -1).unflatten(-1, (3, 3))

    vr, vi = (t.unflatten(-1, (32, 2)) for t in normalized.chunk(2, -1))
    vr = torch.cat((torch.ones_like(vr[..., :1]), vr), -1) / math.sqrt(2)
    vi = torch.cat((torch.zeros_like(vi[..., :1]), vi), -1) / math.sqrt(2)
    def round_to_drive(value: Tensor) -> Tensor:
        return value.to(dtype).float()

    norm = round_to_drive((vr.square() + vi.square()).sum(-1, keepdim=True)).unsqueeze(-3)
    vr, vi = (round_to_drive(p).unsqueeze(-3) for p in (vr, vi))
    rr, ii = round_to_drive(matrix(r)), round_to_drive(matrix(i))
    x, y = vr.unsqueeze(-2), vi.unsqueeze(-2)
    # Each Cartesian multiply, add/subtract and reduction in the original
    # BF16 contraction writes a BF16 result. Express those rounding points
    # explicitly so the compiler can remove the intermediate allocations.
    rprod = round_to_drive(round_to_drive(rr * x) - round_to_drive(ii * y))
    iprod = round_to_drive(round_to_drive(rr * y) + round_to_drive(ii * x))
    rsum, isum = rprod.sum(-1), iprod.sum(-1)
    if not promote_sum:
        rsum, isum = round_to_drive(rsum), round_to_drive(isum)
    gr = 2 * rsum - round_to_drive(norm * vr)
    gi = 2 * isum - round_to_drive(norm * vi)
    gr = torch.cat((gr, rr[..., 1, 2, None]), -1).flatten(-2)
    gi = torch.cat((gi, ii[..., 1, 2, None]), -1).flatten(-2)
    cartesian = torch.stack((gr, gi), -1).movedim(-2, 0).transpose(-2, -1).flatten(-2)
    return cartesian.reshape(128, batch * height * width, 8).to(dtype)


def _readout(normalized, cartesian, dtype, input_weight, input_bias, output_weight, output_bias,
             projection_weight):
    if cartesian.is_cuda and dtype == torch.float32 and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        cartesian = cartesian.to(dtype)
    hidden = F.silu(torch.bmm(cartesian, input_weight.to(dtype).transpose(1, 2))
                    + input_bias.to(dtype).unsqueeze(1))
    output = torch.bmm(hidden, output_weight.to(dtype).transpose(1, 2))
    output = output + output_bias.to(dtype).unsqueeze(1)
    collapsed = output.permute(1, 2, 0).reshape(*normalized.shape[:-1], 256)
    return F.linear(collapsed.to(dtype), projection_weight)


def _prepare(drive):
    query = normalize(drive)
    return query, *entries(query)


def _generic_states(scan: Scan, axes, real, imag):
    px, py = [[p.repeat_interleave(2, -1) for p in axis] for axis in axes]
    b, h, w, m = real.shape
    mode = "cuda" if real.is_cuda else "reference"
    horizontal = scan(px, real.contiguous(), imag.contiguous(), mode)

    def vertical(x):
        return x.transpose(2, 3).reshape(2 * b, w, h, m).contiguous()

    states = scan(py, vertical(horizontal[::2]), vertical(horizontal[1::2]), mode)
    return states.reshape(2, 2, 2, b, w, h, m).transpose(4, 5)


def _contract_paths(query: Tensor, states: Tensor, dtype: torch.dtype, promote_sum: bool,
                    compiled: bool) -> Tensor:
    if compiled and query.is_cuda:
        from .softball_ref3x3_readout import contract

        return contract(query, states, dtype, promote_sum,
                        outer_compiled=torch.compiler.is_compiling())
    return _grouped_paths(query, states, dtype, promote_sum)


def _forward_packed(block: nn.Module, source: Tensor) -> Tensor:
    scan, variant, compiled = block._softball_execution
    drive = block.reader(source)
    b, h, w, _ = drive.shape
    axes = block.pole_scan.pole_coefficients((b, h, w, 256))
    promote_sum = drive.is_cuda and torch.is_autocast_enabled("cuda")
    supported = drive.is_cuda and h in (7, 14) and w in (7, 14)
    if variant == "flash_mlp" and supported:
        from .softball_ref3x3_flash import flash_mlp

        wi, bi, wo, bo = block.path_collapse.packed_parameters()
        if wi.shape[1] in (8, 16):
            dtype = torch.get_autocast_dtype("cuda") if promote_sum else drive.dtype
            poles = tuple(p[..., ::4] for axis in axes for p in axis[:2])
            exact, threads = block._softball_mlp_config
            collapsed = flash_mlp(drive, *poles, *(p.to(dtype) for p in (wi, bi, wo, bo)),
                                  exact, promote_sum, threads[0 if h == 7 else 1])
            memory = F.linear(collapsed, block.memory_projection.weight)
            return block.post_fusion.forward_residual_packed(source, memory)
        variant = "flash"
    if variant == "flash" and supported:
        from .softball_ref3x3_flash import flash_readout

        query = normalize(drive)
        xr, xi, yr, yi = (p[..., ::4] for axis in axes for p in axis[:2])
        cartesian = flash_readout(query, xr, xi, yr, yi, drive.dtype, promote_sum)
    elif variant == "fused" and supported:
        from .softball_ref3x3_scan import fused_states, horizontal_states

        query = normalize(drive)
        compact_axes = tuple(tuple(p[..., ::4] for p in axis[:2]) for axis in axes)
        if compiled and not torch.is_grad_enabled():
            from .softball_ref3x3_readout import vertical_readout

            horizontal = horizontal_states(query, compact_axes[0])
            cartesian = vertical_readout(horizontal, query, *compact_axes[1], drive.dtype,
                                         promote_sum)
        else:
            states = fused_states(query, compact_axes)
            cartesian = _contract_paths(query, states, drive.dtype, promote_sum, compiled)
    else:
        query, real, imag = _prepare(drive)
        states = _generic_states(scan, axes, real, imag)
        cartesian = _contract_paths(query, states, drive.dtype, promote_sum, compiled)
    memory = _readout(
        query, cartesian, drive.dtype, *block.path_collapse.packed_parameters(),
        block.memory_projection.weight,
    )
    return block.post_fusion.forward_residual_packed(source, memory)


def install_softball_fast_(
    model: nn.Module,
    *,
    block_type: type[nn.Module],
    scan: Scan | None = None,
    variant: str = "fused",
    compiled: bool = True,
    exact_rounding: bool = True,
    mlp_threads: tuple[int, int] = (128, 512),
) -> nn.Module:
    """Install on the six existing reference MatrixBlocks without changing state keys.

    Pass the checkpoint builder's MatrixBlock type. Legacy lnet snapshots can
    pass their own general horizontal scan operator. The opt-in `flash`
    variant recomputes its CUDA scan states in SRAM during backward.
    `flash_mlp` also fuses normalization and the PathMLP. It keeps the
    checkpoint rounding boundaries by default. Set `exact_rounding=False`
    for FP32 drive powers and contraction. `mlp_threads` selects the CTA
    size for the 7- and 14-row tiles, respectively.
    """
    if variant not in {"real", "fused", "flash", "flash_mlp"}:
        raise ValueError(f"Unknown Soft-Ball execution variant {variant!r}")
    if len(mlp_threads) != 2 or any(t not in (64, 128, 256, 512) for t in mlp_threads):
        raise ValueError("Expected two Flash-2D CTA sizes in {64, 128, 256, 512}")
    if not exact_rounding and variant != "flash_mlp":
        raise ValueError("FP32 register mode requires variant='flash_mlp'")
    if scan is None:
        from .general_cuda_scans import horizontal_forward

        scan = horizontal_forward
    blocks = [block for block in model.modules() if isinstance(block, block_type)]
    if len(blocks) != 6 or any(block.pole_modes != 128 or block.pole_scan.modes != 32
                              for block in blocks):
        raise ValueError("Expected six fixed Method A blocks with 32 shared poles")
    def invoke_scan(pole, real, imag, mode):
        return scan(pole, real, imag, mode)

    for block in blocks:
        block._softball_execution = (invoke_scan, variant, compiled)
        block._softball_mlp_config = (exact_rounding, mlp_threads)
        block._forward_packed = MethodType(_forward_packed, block)
    return model


def _frozen_descriptor(scan: Scan, axis_x, axis_y, drive: Tensor, mixing: Tensor,
                       normalize_output: bool) -> Tensor:
    """Evaluate the NR4 terminal with the original FP32 Coherent G products."""
    horizontal = scan(list(axis_x), *drive.chunk(2, -1), "cuda")
    vertical = scan(list(axis_y), *drive.transpose(1, 2).contiguous().chunk(2, -1), "cuda")
    re, im = [], []
    for axis, h in ((axis_y, horizontal), (axis_x, vertical)):
        gain_r, gain_i = (p.float().reshape(1, 1, 1, -1) for p in axis[2:])
        for direction in (0, 2):
            xr, xi = h[direction].float(), h[direction + 1].float()
            sr, si = scan(list(axis), xr, xi, "vertical_positive").unbind(0)
            ur, ui = gain_r * xr - gain_i * xi, gain_r * xi + gain_i * xr
            with torch.autocast(device_type=drive.device.type, enabled=False):
                dsr, dsi = (torch.cat((sr, si), -1).float() @ mixing).chunk(2, -1)
                dur, dui = (torch.cat((ur, ui), -1).float() @ mixing).chunk(2, -1)
                sr, si, ur, ui = sr + dsr, si + dsi, ur + dur, ui + dui
            r = (2 * (sr * ur + si * ui) - ur.square() - ui.square()).mean((1, 2))
            i = (2 * (si * ur - sr * ui)).mean((1, 2))
            if normalize_output:
                power = (ur.square() + ui.square()).mean((1, 2)).clamp_min(1e-6)
                r, i = r / power, i / power
            re.append(r)
            im.append(i)
    return torch.cat((*re, *im), -1)


class FrozenCoherentG(nn.Module):
    """Private inference snapshot of the legacy NR4 flagship builder.

    The legacy CUDA scan must implement the vertical_positive mode. Construct
    after moving and loading the source model. Use the owned snapshot for
    inference, and construct a new snapshot after changing source weights.
    """

    def __init__(self, model: nn.Module, *, scan: Scan) -> None:
        super().__init__()
        from copy import deepcopy

        if model.training or not model.non_redundant_four_directions:
            raise ValueError("Expected an eval-mode NR4 Coherent G model")
        self.model = deepcopy(model).requires_grad_(False)
        self.scan = scan
        a, b = self.model.delta_re, self.model.delta_im
        block = torch.cat((torch.cat((a, -b), 1), torch.cat((b, a), 1)), 0)
        self.register_buffer("mixing", block, persistent=False)
        self.eval()

    def forward(self, inputs: Tensor):
        if self.training:
            raise ValueError("FrozenCoherentG is an inference snapshot")
        terminal = self.model.backbone.terminal
        drive = terminal.pole_input_projection(self.model.forward_features(inputs))
        px, py = terminal.pole_coefficients((*drive.shape[:-1], terminal.modes))
        descriptor = _frozen_descriptor(self.scan, px, py, drive, self.mixing,
                                        self.model.normalize)
        with torch.autocast(device_type=descriptor.device.type, enabled=False):
            return self.model.classifier(descriptor.float(), terminal_only=True)
