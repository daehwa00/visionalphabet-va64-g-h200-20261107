"""Closed-form Lindblad dynamics and the PyTorch Soft-Ball observable reference."""

from __future__ import annotations

from types import MethodType

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .anchored_fullrank_observable import (
    SCAN_TO_PAULI,
    AnchoredFullRankObservableCollapse,
    softnorm,
)
from .softball_ref3x3_fast import _grouped_paths, entries, normalize


def _rates(sigma, eta_raw, dephase_raw, jump_raw):
    eta = 0.5 * sigma[..., None] * F.softplus(eta_raw - 4)
    kappa = (
        torch.zeros_like(sigma) if jump_raw is None else (0.5 * sigma * F.softplus(jump_raw - 4))
    )
    # Multiply after squaring differences, with a finite derivative at sigma=0.
    d = torch.zeros_like(eta) if dephase_raw is None else dephase_raw
    return *eta.unbind(-1), kappa, *d.unbind(-1)


def _diagonal_transfer(a, b, kappa):
    """Scaled cosh/sinhc form, including the smooth equal-rate limit."""
    center, delta = a + b + kappa, a - b
    squared = delta.square() + kappa.square()
    small = squared < 1e-6
    radius = torch.where(small, 1.0, squared).sqrt()
    ratio = delta / radius
    light = (kappa / radius).square() / (2 * (1 + ratio.abs()))
    w11 = torch.where(ratio > 0.5, light, 0.5 * (1 - ratio))
    w22 = torch.where(ratio < -0.5, light, 0.5 * (1 + ratio))
    slow, fast = (-center + radius).exp(), (-center - radius).exp()
    cosh = 1 + squared * (0.5 + squared / 24)
    sinhc = 1 + squared * (1 / 6 + squared / 120)
    decay = (-center).exp()
    return (
        torch.where(small, decay * (cosh - delta * sinhc), w11 * slow + w22 * fast),
        torch.where(small, decay * (cosh + delta * sinhc), w22 * slow + w11 * fast),
        torch.where(
            small, decay * kappa * sinhc, -0.5 * (kappa / radius) * slow * torch.expm1(-2 * radius)
        ),
    )


def axis_coefficients(
    base_real: Tensor,
    base_imag: Tensor,
    sigma: Tensor,
    theta: Tensor,
    eta_raw: Tensor,
    dephase_raw: Tensor | None = None,
    jump_raw: Tensor | None = None,
    *,
    decouple_carrier: bool = False,
) -> Tensor:
    """Return [..., 9, 2] Cartesian transfers, with the 11↔22 edge last."""
    a, b, k, d1, d2 = _rates(sigma, eta_raw, dephase_raw, jump_raw)
    t1, t2 = theta.unbind(-1)
    z = torch.zeros_like(sigma)
    phase = torch.stack((-t1, -t2, t1, z, t1 - t2, t2, t2 - t1, z, z), -1)
    r01 = a + 0.5 * (k + sigma * d1.square())
    r02 = b + 0.5 * (k + sigma * d2.square())
    r12 = a + b + k + 0.5 * sigma * (d1 - d2).square()
    x, y, w = (-r01).exp(), (-r02).exp(), (-r12).exp()
    m11, m22, m12 = (
        ((-2 * a).exp(), (-2 * b).exp(), z) if jump_raw is None else (_diagonal_transfer(a, b, k))
    )
    if (jump_raw is None and not decouple_carrier and sigma.is_cuda and sigma.ndim==1
            and 0<sigma.numel()<2**26 and theta.shape==(sigma.numel(),2) and theta.is_contiguous()
            and all(v.dtype==torch.float32 and v.device==sigma.device for v in
                    (base_real,base_imag,theta,x,y,w,m11,m22))
            and all(v.shape==sigma.shape and v.stride(0)*v.numel()<2**31 for v in (base_real,base_imag))
            and all(v.shape==sigma.shape and v.is_contiguous() for v in (x,y,w,m11,m22))):
        from .axis_transfer import rotate
        return rotate(base_real,base_imag,theta,x,y,w,m11,m22)
    gain = torch.stack((x, y, x, m11, w, y, w, m22, m12), -1)
    c, s = phase.cos(), phase.sin()
    re, im = base_real[..., None], base_imag[..., None]
    if decouple_carrier:
        density = torch.tensor((False, False, False, True, True, False, True, True, True),
                               device=sigma.device)
        re = torch.where(density, (-sigma).exp()[..., None], re)
        im = torch.where(density, 0.0, im)
    return torch.stack((gain * (re * c - im * s), gain * (re * s + im * c)), -1)


def dense_generator(sigma, theta, eta_raw, dephase_raw=None, jump_raw=None):
    """Construct the rotating-frame 9×9 generator directly from operators."""
    eye = torch.eye(3, device=sigma.device, dtype=sigma.dtype)
    basis = torch.eye(9, device=sigma.device, dtype=sigma.dtype).reshape(9, 3, 3)
    zeros = torch.zeros_like(sigma)
    eta = 0.5 * sigma[..., None] * F.softplus(eta_raw - 4)
    damping = torch.diag_embed(torch.cat((zeros[..., None], eta), -1))[..., None, :, :]
    h = torch.diag_embed(torch.cat((zeros[..., None], theta), -1))[..., None, :, :]
    real = -sigma[..., None, None, None] * basis - damping @ basis - basis @ damping
    imag = h @ basis - basis @ h
    if dephase_raw is not None:
        d = torch.cat((zeros[..., None], sigma.sqrt()[..., None] * dephase_raw), -1)
        op = torch.diag_embed(d)[..., None, :, :]
        square = op @ op
        real = real + op @ basis @ op - 0.5 * (square @ basis + basis @ square)
    if jump_raw is not None:
        k = (0.5 * sigma * F.softplus(jump_raw - 4))[..., None, None, None]
        for target, source in ((1, 2), (2, 1)):
            op = eye[target, :, None] * eye[source, None, :]
            projector = op.T @ op
            real = real + k * (op @ basis @ op.T - 0.5 * (projector @ basis + basis @ projector))
    return torch.complex(real, imag).flatten(-2).transpose(-1, -2)


def dense_transfer(sigma, omega, theta, eta_raw, dephase_raw=None, jump_raw=None):
    """Restore the scan carrier after exponentiating the physical generator."""
    generator = dense_generator(sigma, theta, eta_raw, dephase_raw, jump_raw)
    carrier = torch.complex(omega.cos(), omega.sin())
    return torch.linalg.matrix_exp(generator) * carrier[..., None, None]


def _sweep(inputs, coefficients, dim, reverse, jump):
    cr, ci = coefficients.unbind(-1)
    if reverse:
        ci = -ci
    real, imag = inputs
    out_r, out_i = [], []
    sr, si = torch.zeros_like(real.select(dim, 0)), torch.zeros_like(imag.select(dim, 0))
    if jump:
        other = (0, 1, 2, 7, 4, 5, 6, 3)
        mask = cr.new_tensor((0, 0, 0, 1, 0, 0, 0, 1))
        ar, ai = cr[:, 8:] * mask, ci[:, 8:] * mask
    for ur, ui in zip(
        real.unbind(dim)[:: (-1 if reverse else 1)],
        imag.unbind(dim)[:: (-1 if reverse else 1)],
        strict=True,
    ):
        nr, ni = sr * cr[:, :8] - si * ci[:, :8] + ur, si * cr[:, :8] + sr * ci[:, :8] + ui
        if jump:
            nr = nr + sr[..., other] * ar - si[..., other] * ai
            ni = ni + si[..., other] * ar + sr[..., other] * ai
        sr, si = nr, ni
        out_r.append(sr)
        out_i.append(si)
    order = slice(None, None, -1 if reverse else 1)
    return torch.stack(out_r[order], dim), torch.stack(out_i[order], dim)


def reference_readout(drive, x, y, *, jump=False, promote=True):
    """[B,H,W,4,256], with Pauli-ordered paths and split Cartesian planes."""
    query = normalize(drive)
    inputs = tuple(x.unflatten(-1, (32, 8)) for x in entries(query))
    horizontal = [_sweep(inputs, x, 2, reverse, jump) for reverse in (False, True)]
    rows = []
    for reverse in False, True:
        states = [_sweep(h, y, 1, reverse, jump) for h in horizontal]
        rows.append(
            torch.stack([torch.stack([h[i].flatten(-2) for h in states]) for i in range(2)])
        )
    mode_major = _grouped_paths(query, torch.stack(rows), drive.dtype, promote)
    return (
        mode_major.unflatten(-1, (2, 4))[..., list(SCAN_TO_PAULI)]
        .permute(1, 3, 2, 0)
        .flatten(-2)
        .reshape(*drive.shape[:-1], 4, 256)
    )


class _PoleMixerGemm(torch.autograd.Function):
    """Partition the FP32 weight gradient over pixels to expose parallel work."""

    @staticmethod
    def forward(ctx, values, weight, rows_per_partial):
        ctx.save_for_backward(values, weight)
        ctx.rows_per_partial = rows_per_partial
        return torch.bmm(values, weight)

    @staticmethod
    def backward(ctx, upstream):
        values, weight = ctx.saved_tensors
        groups, rows, width = values.shape
        block = ctx.rows_per_partial
        source_blocks = values.reshape(-1, block, width)
        grad_blocks = upstream.reshape(-1, block, width)
        partials = torch.bmm(source_blocks.transpose(-1, -2), grad_blocks)
        dweight = partials.reshape(groups, rows // block, width, width).sum(1)
        return torch.bmm(upstream, weight.transpose(-1, -2)), dweight, None


def _tensor_core_bmm(values, weight):
    return torch.bmm(values, weight, out_dtype=torch.float32)


def _tensor_core_grad(values, weight, upstream, out_grad, rows_per_partial):
    groups, rows, width = values.shape
    block = rows_per_partial or rows
    source = values.reshape(-1, block, width).transpose(-1, -2)
    grad = out_grad.reshape(-1, block, width)
    partials = _tensor_core_bmm(source, grad)
    dweight = partials.reshape(groups, rows // block, width, width).sum(1)
    if upstream.dtype == torch.bfloat16:
        # The grouped scan consumes a BF16 adjoint. Keep the GEMM accumulator
        # in FP32 and write its K=64 result directly in the scan storage dtype.
        dx = upstream + torch.bmm(out_grad, weight.transpose(-1, -2))
    else:
        dx = upstream + _tensor_core_bmm(out_grad, weight.transpose(-1, -2))
    return dx, dweight


class _TensorCorePoleMixer(torch.autograd.Function):
    """BF16 operands and FP32 accumulation for all three adjoint GEMMs."""

    @staticmethod
    def forward(ctx, values, weight, rows_per_partial):
        source, rounded = values.bfloat16(), weight.bfloat16()
        ctx.save_for_backward(source, rounded)
        ctx.value_dtype = values.dtype
        ctx.rows_per_partial = rows_per_partial
        return _tensor_core_bmm(source, rounded) + values.float()

    @staticmethod
    def backward(ctx, upstream):
        values, weight = ctx.saved_tensors
        dx, dweight = _tensor_core_grad(
            values, weight, upstream, upstream.bfloat16(), ctx.rows_per_partial
        )
        return dx.to(ctx.value_dtype), dweight, None


class _TensorCoreGroupedCollapse(torch.autograd.Function):
    """The observable adds the readout residual as it loads mixer fields."""

    @staticmethod
    def forward(ctx, paths, weight, ar, ai, re, im, rows_per_partial):
        from .softball_lindblad_unified_flash import flash_residual_collapse

        source, rounded = paths.reshape(4, -1, 64).bfloat16(), weight.bfloat16()
        fields = _tensor_core_bmm(source, rounded).reshape_as(paths)
        ctx.save_for_backward(paths, source, rounded, fields, ar, ai, re, im)
        ctx.rows_per_partial = rows_per_partial
        return flash_residual_collapse(fields, paths, ar, ai, re, im)

    @staticmethod
    def backward(ctx, upstream):
        from .anchored_fullrank_observable_fast import _reduce
        from .softball_lindblad_unified_flash import flash_residual_backward

        paths, values, weight, fields, ar, ai, re, im = ctx.saved_tensors
        partials, rounded = flash_residual_backward(fields, paths, ar, ai, re, im, upstream)
        grad = rounded.reshape_as(values)
        dx, dweight = _tensor_core_grad(
            values,
            weight,
            grad,
            grad,
            ctx.rows_per_partial,
        )
        return dx.reshape_as(paths).to(paths.dtype), dweight, *_reduce(partials), None


class UnifiedObservable(AnchoredFullRankObservableCollapse):
    """Use one zero-initialized complex pole mixer per readout channel."""

    def __init__(self, order, backend, *, adjoint_precision="ieee", fused_norm=True):
        if adjoint_precision not in {"ieee", "bf16"}:
            raise ValueError("adjoint_precision must be ieee or bf16")
        self.adjoint_precision = adjoint_precision
        self.fused_norm = fused_norm
        super().__init__(128, order=order, backend=backend)
        if order != "direct_epilogue":
            self.delta_re = nn.Parameter(torch.zeros(4, 32, 32))
            self.delta_im = nn.Parameter(torch.zeros_like(self.delta_re))

    def _adjoint_with_blocks(self, values, rows_per_partial):
        grouped = values.reshape(-1, 2, 32, 4).permute(3, 0, 1, 2).flatten(-2).contiguous()
        mixed = self._mix_grouped(grouped, rows_per_partial)
        return mixed.reshape(4, -1, 2, 32).permute(1, 2, 3, 0).reshape_as(values)

    def _mixer_weight(self):
        r, i = self.delta_re.float().transpose(-1, -2), self.delta_im.float().transpose(-1, -2)
        weight = torch.cat((torch.cat((r, i), -1), torch.cat((-i, r), -1)), -2)
        return weight.transpose(-1, -2)

    def _mix_grouped(self, grouped, rows_per_partial):
        weight = self._mixer_weight()
        if self.adjoint_precision == "bf16" and grouped.is_cuda:
            return _TensorCorePoleMixer.apply(grouped, weight, rows_per_partial)
        grouped = grouped.float()
        if rows_per_partial:
            product = _PoleMixerGemm.apply(grouped, weight, rows_per_partial)
        else:
            product = torch.bmm(grouped, weight)
        return grouped + product

    def _mixer_tile(self, rows, device):
        if self.backend == "cuda" and device.type == "cuda" and rows >= 2048 and rows % 128 == 0:
            return 256 if rows % 256 == 0 else 128
        return 0

    def _adjoint(self, values):
        return self._adjoint_with_blocks(
            values, self._mixer_tile(values.numel() // 256, values.device)
        )

    def collapse_grouped(self, paths):
        from .anchored_fullrank_observable import observable_components

        with torch.autocast(paths.device.type, enabled=False):
            grouped = paths.reshape(4, -1, 64)
            tile = self._mixer_tile(grouped.shape[1], paths.device)
            parameters = self.observable_parameters()
            if not torch.are_deterministic_algorithms_enabled() and paths.numel() < 2**31:
                return _TensorCoreGroupedCollapse.apply(
                    paths, self._mixer_weight(), *(p.float() for p in parameters), tile
                )
            mixed = self._mix_grouped(grouped, tile)
            states = (
                mixed.reshape(4, -1, 2, 32).permute(1, 2, 3, 0).reshape(*paths.shape[1:-1], 256)
            )
            lr, li, qr, qi = observable_components(states, *parameters)
            nr, ni = softnorm(qr, qi)
            return torch.cat((lr + nr, li + ni), -1)

    def finish_direct(self, linear, quadratic):
        with torch.autocast(linear.device.type, enabled=False):
            nr, ni = softnorm(*quadratic.chunk(2, -1))
            result = linear + torch.cat((nr, ni), -1)
            return self._adjoint(result) if self.order == "post_adjoint" else result


def block_coefficients(scan, shape, *, decouple_carrier=False):
    axes = scan.pole_coefficients(shape)
    damping = scan._damping_fields()
    return tuple(
        axis_coefficients(
            axis[0].reshape(-1)[::4].float(),
            axis[1].reshape(-1)[::4].float(),
            sigma.reshape(-1).float(),
            getattr(scan, f"theta_{suffix}").float(),
            getattr(scan, f"eta_raw_{suffix}").float(),
            *(
                p.float() if p is not None else None
                for p in (
                    getattr(scan, f"dephase_raw_{suffix}", None),
                    getattr(scan, f"jump_raw_{suffix}", None),
                )
            ),
            decouple_carrier=decouple_carrier,
        )
        for axis, sigma, suffix in zip(axes, damping, ("h", "v"), strict=True)
    )


def _forward_packed(block, source):
    from .softball_lindblad_unified_flash import (
        flash_components,
        flash_grouped_readout,
        flash_normalized_components,
        flash_readout,
    )

    drive = block.reader(source)
    axes = block_coefficients(block.pole_scan, (*drive.shape[:-1], 256))
    jump = hasattr(block.pole_scan, "jump_raw_h")
    promote = torch.is_autocast_enabled("cuda")
    collapse = block.path_collapse
    # The adjoint assigns up to sixteen eight-lane groups to independent scan lines.
    supported = drive.is_cuda and all(0 < side <= 16 for side in drive.shape[1:3])
    if not supported or collapse.backend == "reference":
        states = reference_readout(drive, *axes, jump=jump, promote=promote)
        collapsed = torch.cat(collapse(states), -1)
    elif collapse.order == "pre_adjoint":
        if collapse.adjoint_precision == "bf16" and collapse.backend == "cuda":
            grouped = flash_grouped_readout(drive, *axes, jump, promote)
            collapsed = collapse.collapse_grouped(grouped)
        else:
            states = flash_readout(drive, *axes, jump, promote)
            collapsed = torch.cat(collapse(states), -1)
    else:
        ar, ai, re, im = (p.float() for p in collapse.observable_parameters())
        if collapse.fused_norm:
            post = collapse.order == "post_adjoint"
            collapsed, _ = flash_normalized_components(
                drive, *axes, ar, ai, re, im, jump, promote, torch.float32 if post else drive.dtype
            )
            if post:
                with torch.autocast("cuda", enabled=False):
                    collapsed = collapse._adjoint(collapsed)
        else:
            linear, quadratic = flash_components(drive, *axes, ar, ai, re, im, jump, promote)
            collapsed = collapse.finish_direct(linear, quadratic)
    memory = block.memory_projection(collapsed.to(drive.dtype))
    return block.post_fusion.forward_residual_packed(source, memory)


def install_unified_lindblad_(
    model,
    *,
    block_type,
    dephasing=False,
    jump=False,
    order="direct_epilogue",
    backend="cuda",
    adjoint_precision="ieee",
    fused_norm=True,
    observable_type=UnifiedObservable,
):
    """Replace the observable in the live Soft-Ball MatrixBlocks."""
    blocks = [block for block in model.modules() if isinstance(block, block_type)]
    if not blocks or any(b.pole_modes != 128 or b.pole_scan.modes != 32 for b in blocks):
        raise ValueError("Expected 32-pole Soft-Ball 3×3 blocks")
    for block in blocks:
        scan = block.pole_scan
        param = next(block.path_collapse.parameters())
        for axis in ("h", "v"):
            for name in ("theta", "eta_raw"):
                key = f"{name}_{axis}"
                if not hasattr(scan, key):
                    setattr(scan, key, nn.Parameter(param.new_zeros(32, 2)))
            phase_key = f"dephase_raw_{axis}"
            if dephasing:
                if not hasattr(scan, phase_key):
                    initial = param.new_tensor((0.05, -0.05)).repeat(32, 1)
                    setattr(scan, phase_key, nn.Parameter(initial))
            elif hasattr(scan, phase_key):
                delattr(scan, phase_key)
            jump_key, archived_key = f"jump_raw_{axis}", f"kappa_raw_{axis}"
            if jump and not hasattr(scan, jump_key):
                initial = getattr(scan, archived_key, None)
                setattr(
                    scan,
                    jump_key,
                    initial if initial is not None else nn.Parameter(param.new_zeros(32)),
                )
            if not jump and hasattr(scan, jump_key):
                delattr(scan, jump_key)
            if hasattr(scan, archived_key):
                delattr(scan, archived_key)
        block.path_collapse = (
            observable_type(
                order, backend, adjoint_precision=adjoint_precision, fused_norm=fused_norm
            )
            .to(param)
            .train(block.training)
        )
        block._forward_packed = MethodType(_forward_packed, block)
    return model
