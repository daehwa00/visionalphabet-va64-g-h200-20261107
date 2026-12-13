"""Native VA-Lite linear controls and serial readouts."""

from math import acos, log, pi
from types import MethodType
import torch
from torch import nn
from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from alphabet.product_scan_contracts import DEFAULT_EPSILON
from alphabet.product_scan_reference import static_variance_tables_reference
from alphabet.softball_lindblad_unified import block_coefficients
from va_v10_serial import fused_early as serial_early_collapse
from va_v10_normalized_serial import late_raw as serial_late_raw


class Controls(nn.Module):
    def __init__(self, heads, resolution):
        super().__init__()
        theta = acos(2 ** (-1 / resolution))
        self.b_raw = nn.Parameter(
            torch.full((heads,), log(2 * theta / (pi - 2 * theta)))
        )
        self.d_raw = nn.Parameter(torch.full((heads,), log(theta / (pi - theta))))
        self.phi = nn.Parameter(torch.arange(heads, dtype=torch.float32) * (pi / heads))

    def forward(self, drive, poles, lanes):
        return torch.stack(
            (
                pi * self.b_raw.sigmoid(),
                pi * self.d_raw.sigmoid(),
                self.phi,
                torch.full_like(self.phi, 0.1),
            ),
            -1,
        ).repeat_interleave(lanes, dim=0)


def _pair(real, imag):
    return torch.stack((real.reshape(-1).float(), imag.reshape(-1).float()), -1)


def _mul(a, b):
    ar, ai = a.unbind(-1)
    br, bi = b.unbind(-1)
    return torch.stack((ar * br - ai * bi, ar * bi + ai * br), -1)


def _zoh(z):
    # The pinned pole is exp(lambda*delta), with delta=1.
    real, imag = z.unbind(-1)
    lr = 0.5 * torch.log(real.square() + imag.square())
    li = torch.atan2(imag, real)
    den = lr.square() + li.square()
    small = den < 1e-6
    safe = torch.where(small, torch.ones_like(den), den)
    quotient = torch.stack(
        (((real - 1) * lr + imag * li) / safe, (imag * lr - (real - 1) * li) / safe), -1
    )
    l = torch.stack((lr, li), -1)
    polynomial = (
        torch.stack((torch.ones_like(lr), torch.zeros_like(lr)), -1)
        + l / 2
        + _mul(l, l) / 6
        + _mul(_mul(l, l), l) / 24
    )
    return torch.where(small[..., None], polynomial, quotient)


def _axis_poles(x, y, gx, gy):
    conj = x.new_tensor((1, -1))
    return torch.stack(
        tuple(
            torch.stack((x * sx, y * sy, gx * sx, gy * sy), 1)
            for sx, sy in ((1, 1), (conj, 1), (1, conj), (conj, conj))
        ),
        1,
    )


def _early_inverse(drive, px, py, coarse, normalize_gain):
    n = drive.shape[1]
    vx, vy = static_variance_tables_reference(px, py, n, n)
    variance = []
    for q in range(4):
        dir_x, dir_y = q & 1, q >> 1
        x, y = vx[dir_x], vy[dir_y]
        if normalize_gain == "global":
            x, y = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
        elif coarse:
            x, y = x[1 - dir_x :: 2], y[1 - dir_y :: 2]
        variance.append(y[:, None] * x[None])
    inverse = torch.rsqrt(torch.stack(variance, -1).clamp_min(DEFAULT_EPSILON))
    return inverse


def _early_weights(collapse, coarse):

    order = list(range(4)) if coarse else list(SCAN_TO_PAULI)
    ar, ai, re, im = collapse.observable_parameters()
    anchor = torch.stack((ar[order], ai[order]), -1).transpose(0, 1)
    anti = torch.stack(
        (collapse.conj_anchor_re[order], collapse.conj_anchor_im[order]), -1
    ).transpose(0, 1)
    vacuum = torch.stack((collapse.vacuum_re, collapse.vacuum_im), -1)
    matrix = torch.stack((re[:, order][:, :, order], im[:, order][:, :, order]), -1)
    return torch.cat(
        (anchor.flatten(1), anti.flatten(1), vacuum, matrix.flatten(1)), -1
    )


def _packed_scan(*args, **kwargs):
    return _early_scan(*args, packed=True, **kwargs)


def _early_scan(
    block,
    collapse,
    px,
    py,
    drive,
    *,
    coarse=False,
    gain_normalization,
    memory_policy,
    packed=False,
):
    controller = block.v8_controls
    poles = _axis_poles(_pair(*px[:2]), _pair(*py[:2]), _pair(*px[2:]), _pair(*py[2:]))
    inverse = _early_inverse(drive, px, py, coarse, gain_normalization)
    extent = drive.shape[1] // 2 if coarse else drive.shape[1]
    inverse = inverse.expand(extent, extent, -1, -1)

    output = serial_early_collapse(
        drive,
        poles,
        controller(poles, poles, 4),
        inverse,
        _early_weights(collapse, coarse),
        coarse,
        paired=True,
    )
    return output if packed else output.chunk(2, -1)


def _transition_descriptor(*args):
    raise RuntimeError("VA uses only the terminal descriptor")


def _read_write(source, reader, writer):
    from alphabet.dual_input import ReaderInput
    from alphabet.va_v103_polar import polar_write
    from architecture import Polar, WriteGate

    norm = reader.input_norm
    if (
        source.is_cuda
        and source.dtype == torch.bfloat16
        and source.is_contiguous()
        and source.shape[-1] <= 256
        and source.numel() < 2**31
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
        and norm is not None
        and (type(writer) is WriteGate or type(writer) is Polar)
    ):
        x, y, z = ReaderInput.apply(source, norm.weight.to(source.dtype), norm.epsilon)
        drive = reader.from_normalized(y)
        if type(writer) is WriteGate:
            if (
                drive.is_contiguous()
                and drive.numel() < 2**31
                and writer.modes in (1, 2, 4, 8)
            ):
                from alphabet.write_gain import head_gain

                context = writer.dwconv(z.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                return x, head_gain(drive, writer.projection(context).contiguous())
            return x, writer.apply_gain(drive, writer.gain_normalized(z))
        if drive.shape[-1] == 128 and drive.is_contiguous():
            return x, polar_write(drive, writer.from_normalized(z).contiguous())
        return x, writer(x, drive)
    return source, writer(source, reader(source))


def _late_forward(block, source):
    source, drive = _read_write(source, block.reader, block.write_adapter)
    axes = block_coefficients(block.pole_scan, (*drive.shape[:-1], 256))
    controller = block.v8_controls
    promote = torch.is_autocast_enabled("cuda")
    collapse = block.path_collapse
    if (
        drive.is_cuda
        and all(axis.is_contiguous() and axis.dtype == torch.float32 for axis in axes)
        and axes[0].shape == axes[1].shape
        and axes[0].ndim == 3
        and axes[0].shape[-1] == 2
        and axes[0].shape[1] >= 8
    ):
        from alphabet.axes_packed import pack_axes

        poles = pack_axes(*axes, 8)
    else:
        x, y = (axis[:, :8].reshape(-1, 2) for axis in axes)
        poles = _axis_poles(x, y, _zoh(x), _zoh(y))

    observed = serial_late_raw(
        drive, poles, controller(drive, poles, 8), promote, paired=True
    )
    collapsed = collapse.collapse_grouped(observed)
    memory = block.memory_projection(collapsed.to(drive.dtype))
    return block.post_fusion.forward_residual_packed(source, memory)


def install(model):
    import alphabet.complex_scan_stage as scan_stage
    import v3_even42
    from architecture import adapted, early_blocks, late_blocks

    # Dynamo guards the generated forward through the original module name.
    scan_stage._v8_early_scan = v3_even42._v8_early_scan = _early_scan
    v3_even42._v8_packed = _packed_scan
    scan_stage._v10_read_write = v3_even42._v10_read_write = _read_write
    scan_stage._v8_descriptor = _transition_descriptor
    extents = {"S1": 56, "stage1": 56, "S2": 28, "stage2": 28, "stage3": 14}
    for tag, block, transition, heads in early_blocks(model):
        block.v8_controls = Controls(heads, extents[tag.split(".")[0]])
        old = "collapse.scan(" if transition else "block.path_collapse.scan("
        module = "self, collapse" if transition else "block, block.path_collapse"
        # Adapt the pinned forward directly, because its generated wrapper has no
        # physical source file containing the inserted Polar call.
        original = (
            scan_stage.ComplexScanStage._forward_packed
            if transition
            else v3_even42._early_forward
        )
        read = (
            "drive = self.pole_input_projection(source)"
            if transition
            else "drive = block.reader(source)"
        )
        write = "self" if transition else "block"
        layer = "self.pole_input_projection" if transition else "block.reader"
        edits = [
            (
                read,
                f"source,drive = _v10_read_write(source,{layer},{write}.write_adapter)",
            )
        ]
        if transition:
            edits.extend(
                (
                    (
                        'if getattr(collapse, "fuse_scan", False) and not emit_descriptor:',
                        'if getattr(collapse, "fuse_scan", False):',
                    ),
                    (
                        "memory = torch.cat((real, imag), -1)\n        descriptor = pole_x[0].new_empty((0,))",
                        "memory = torch.cat((real, imag), -1)\n        "
                        "descriptor = _v8_descriptor(self, pole_x, pole_y, drive) if emit_descriptor "
                        "else pole_x[0].new_empty((0,))",
                    ),
                )
            )
        if not transition:
            edits.extend(
                (
                    (
                        "fields = _v8_early_scan(block, block.path_collapse, ",
                        "fields = _v8_packed(block, block.path_collapse, ",
                    ),
                    (
                        "memory = torch.cat(fields, -1)",
                        "memory = fields if isinstance(fields, torch.Tensor) else torch.cat(fields, -1)",
                    ),
                )
            )
        forward = adapted(original, old, f"_v8_early_scan({module}, ", *edits)
        forward.__globals__["_v10_read_write"] = _read_write
        forward.__globals__["_v8_packed"] = _packed_scan
        forward.__globals__["_v8_early_scan"] = _early_scan
        forward.__globals__["_v8_descriptor"] = _transition_descriptor
        block._forward_packed = MethodType(forward, block)
    for tag, block in late_blocks(model):
        block.v8_controls = Controls(32, 7 if tag.startswith("S4.") else 14)
        block._forward_packed = MethodType(_late_forward, block)
    from alphabet.memory_backbone import SwiGLU

    for layer in model.modules():
        if isinstance(layer, SwiGLU):
            layer.use_fused_residual = True
    model.bf16_stem_input = True
    return model
