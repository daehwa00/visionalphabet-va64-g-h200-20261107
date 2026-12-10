"""Bind the scalar wavefront to every pinned Nano scan coordinate."""

from math import log, expm1
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI, pack_pauli_directions
from alphabet.product_scan_contracts import DEFAULT_EPSILON
from alphabet.product_scan_reference import static_variance_tables_reference
from alphabet.softball_lindblad_unified import block_coefficients, reference_readout
from alphabet.softball_ref3x3_fast import _grouped_paths, entries, normalize

from v8_wavefront import wavefront
from v8_fused import early_fused, late_fused
from v8_axial import AXIAL_VARIANTS, axis_poles, early as axial_early, late as axial_late, reference_states

VARIANTS = ("V8.0-Static", "V8.1-BornWrite", "V8.2-Feedback")


class Controls(nn.Module):
    def __init__(self, heads, mode, axial=False):
        super().__init__()
        self.mode = mode
        self.axial = axial
        self.b_max, self.d_max = 0.5, 0.25
        if mode:
            self.b_raw = nn.Parameter(torch.zeros(heads))
            if mode == 2:
                self.d_raw = nn.Parameter(torch.zeros(heads))
            self.phi = nn.Parameter(torch.zeros(heads))
            self.tau_raw = nn.Parameter(torch.full((heads,), log(expm1(0.75))))

    def forward(self, drive, poles, lanes):
        if self.mode == 0:
            return drive.new_zeros((poles.shape[0], 4))
        b = self.b_max * self.b_raw.tanh()
        d = self.d_max * self.d_raw.tanh() if self.mode == 2 else torch.zeros_like(b)
        tau = 0.25 + F.softplus(self.tau_raw)
        return torch.stack((b, d, self.phi, tau), -1).repeat_interleave(lanes, dim=0)


def _pair(real, imag):
    return torch.stack((real.reshape(-1).float(), imag.reshape(-1).float()), -1)


def _mul(a, b):
    ar, ai = a.unbind(-1)
    br, bi = b.unbind(-1)
    return torch.stack((ar * br - ai * bi, ar * bi + ai * br), -1)


def _quadrants(x, y, gx, gy):
    conjugate = x.new_tensor((1, -1))
    return torch.stack(tuple(torch.stack((x * sx, y * sy, _mul(gx * sx, gy * sy)), 1)
                             for sx, sy in ((1, 1), (conjugate, 1), (1, conjugate),
                                            (conjugate, conjugate))), 1)


def _cpu_wavefront(drive, poles, controls, mode, crop, observe=None):
    u = torch.view_as_complex(drive.contiguous())
    alpha = torch.view_as_complex(poles.contiguous())
    b, d, phi, tau = controls.unbind(-1)
    n = u.shape[1]
    axis = torch.arange(n, device=u.device)
    zero = torch.zeros_like(u[:, 0])
    output = []
    for q in range(4):
        dims = tuple(dim for bit, dim in ((1, 2), (2, 1)) if q & bit)
        source = u.flip(dims)
        ax, ay, w = alpha[:, q].unbind(-1)
        rows = []
        prev, corner = zero, zero
        for k in range(2 * n - 1):
            col = k - axis
            live = (col >= 0) & (col < n)
            prev_top = torch.cat((zero[:, :1], prev[:, :-1]), 1)
            past_top = torch.cat((zero[:, :1], corner[:, :-1]), 1)
            p = ax * prev + ay * prev_top - ax * ay * past_top
            excitation = source[:, axis, col.clamp(0, n - 1)]
            if mode:
                m = p / (tau.square() + p.abs().square()).sqrt()
                v = torch.polar(torch.ones_like(phi), phi) * excitation / (1 + excitation.abs().square()).sqrt()
                overlap = (m * v.conj()).real
                write = excitation * (1 + b * overlap)
                if mode == 2:
                    write = write + d * overlap * tau * m
            else:
                write = excitation
            if observe is not None:
                memory = m if mode else torch.zeros_like(excitation)
                observe(q, live, memory, write - excitation)
            state = torch.where(live[None, :, None], p + w * write, zero)
            rows.append(state)
            corner, prev = prev, state
        plane = torch.stack(rows, 1)[:, axis[:, None] + axis[None, :], axis[:, None]]
        if crop:
            plane = plane[:, 1::2, 1::2]
        output.append(plane.flip(dims))
    return torch.view_as_real(torch.stack(output, -1))


def _run(u, poles, controls, mode, crop):
    if u.is_cuda:
        return wavefront(u, poles, controls, mode, crop, compressed=u.shape[1] >= 28)
    return _cpu_wavefront(u, poles, controls, mode, crop)


def _match_cpu(pinned, active, static):
    return pinned + (active - static)


def _early_states(drive, px, py, controller, coarse, normalize_gain, mode):
    u = torch.stack(drive.float().chunk(2, -1), -1)
    pack = axis_poles if controller.axial else _quadrants
    poles = pack(_pair(*px[:2]), _pair(*py[:2]), _pair(*px[2:]), _pair(*py[2:]))
    run = reference_states if controller.axial else _run
    states = run(u, poles, controller(u, poles, 4), mode, coarse)
    return states, _early_inverse(drive, px, py, coarse, normalize_gain)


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
            x, y = x[1 - dir_x::2], y[1 - dir_y::2]
        variance.append(y[:, None] * x[None])
    inverse = torch.rsqrt(torch.stack(variance, -1).clamp_min(DEFAULT_EPSILON))
    return inverse


def _early_fields(drive, px, py, controller, coarse, normalize_gain, mode):
    states, inverse = _early_states(drive, px, py, controller, coarse, normalize_gain, mode)
    real, imag = (states * inverse[..., None]).transpose(-3, -2).unbind(-1)
    real, imag = real.to(drive.dtype), imag.to(drive.dtype)
    return torch.cat((real, imag), -1) if coarse else pack_pauli_directions(real, imag)


def _early_weights(collapse, coarse):
    from alphabet.nambu_readout import coefficients

    order = list(range(4)) if coarse else list(SCAN_TO_PAULI)
    ar, ai, re, im = collapse.observable_parameters()
    c, sr, si = coefficients(collapse.bogoliubov_re, collapse.bogoliubov_im)
    anchor = torch.stack((ar[order], ai[order]), -1).transpose(0, 1)
    anti = torch.stack((collapse.conj_anchor_re[order], collapse.conj_anchor_im[order]), -1).transpose(0, 1)
    vacuum = torch.stack((collapse.vacuum_re, collapse.vacuum_im), -1)
    squeeze = torch.stack((sr[order], si[order]), -1).transpose(0, 1)
    matrix = torch.stack((re[:, order][:, :, order], im[:, order][:, :, order]), -1)
    return torch.cat((anchor.flatten(1), anti.flatten(1), vacuum, squeeze.flatten(1),
                      matrix.flatten(1), c[order].T), -1)


def _early_scan(block, collapse, px, py, drive, *, coarse=False, gain_normalization, memory_policy):
    controller = block.v8_controls
    def pinned():
        return collapse.scan(px, py, drive, coarse=coarse, gain_normalization=gain_normalization,
                             memory_policy=memory_policy)
    def candidate(mode):
        fields = _early_fields(drive, px, py, controller, coarse, gain_normalization, mode)
        result = collapse(fields)
        return result if coarse else result.to(drive.dtype)
    if drive.is_cuda:
        u = torch.stack(drive.float().chunk(2, -1), -1)
        pack = axis_poles if controller.axial else _quadrants
        poles = pack(_pair(*px[:2]), _pair(*py[:2]), _pair(*px[2:]), _pair(*py[2:]))
        inverse = _early_inverse(drive, px, py, coarse, gain_normalization)
        weights = _early_weights(collapse, coarse)
        run = axial_early if controller.axial else early_fused
        result = run(u, poles, controller(u, poles, 4), weights, inverse,
                             controller.mode, coarse, drive.dtype == torch.bfloat16)
        return (result if coarse else result.to(drive.dtype)).chunk(2, -1)
    if not controller.mode:
        return pinned()
    if not torch.is_grad_enabled() and not torch.count_nonzero(controller.b_raw):
        if controller.mode == 1 or not torch.count_nonzero(controller.d_raw):
            return pinned()
    return _match_cpu(torch.cat(pinned(), -1), candidate(controller.mode), candidate(0)).chunk(2, -1)


def _transition_descriptor(block, px, py, drive):
    from alphabet.product_scan_pipeline import run_product_scan_pipeline_packed

    controller = block.v8_controls
    gain = block.product_gain_normalization

    def wavefront_descriptor(mode):
        states, inverse = _early_states(drive, px, py, controller, False, gain, mode)
        energy = states.to(drive.dtype).float().square().sum(-1) * inverse.square()
        return torch.log1p(energy.mean((1, 2))).transpose(-1, -2).flatten(1)

    if drive.is_cuda:
        if controller.axial:
            u = torch.stack(drive.float().chunk(2, -1), -1)
            poles = axis_poles(_pair(*px[:2]), _pair(*py[:2]), _pair(*px[2:]), _pair(*py[2:]))
            inverse = _early_inverse(drive, px, py, False, gain)
            energy = axial_early(u, poles, controller(u, poles, 4), u.new_empty(0), inverse,
                                 controller.mode, False, drive.dtype == torch.bfloat16, False, True)
            return torch.log1p(energy).transpose(-1, -2).flatten(1)
        return wavefront_descriptor(controller.mode)
    _, pinned = run_product_scan_pipeline_packed(
        px, py, drive, epilogue="coarse", gain_normalization=gain,
        memory_policy=block.scan_memory_policy, emit_descriptor=True,
    )
    if controller.mode == 0:
        return pinned
    return _match_cpu(pinned, wavefront_descriptor(controller.mode), wavefront_descriptor(0))


def _late_fields(drive, axes, controller, mode, promote):
    query = normalize(drive)
    u = torch.stack(entries(query), -1)
    x, y = (axis[:, :8].reshape(-1, 2) for axis in axes)
    ones = torch.stack((torch.ones_like(x[:, 0]), torch.zeros_like(x[:, 0])), -1)
    pack = axis_poles if controller.axial else _quadrants
    poles = pack(x, y, ones, ones)
    run = reference_states if controller.axial else _run
    states = run(u, poles, controller(u, poles, 8), mode, False)
    # Convert physical (vertical, horizontal) slots to the archived readout ABI.
    plane = states.unflatten(-2, (2, 2)).permute(4, 6, 5, 0, 1, 2, 3)
    grouped = _grouped_paths(query, plane, drive.dtype, promote)
    return grouped.unflatten(-1, (2, 4))[..., list(SCAN_TO_PAULI)].permute(1, 3, 2, 0).flatten(-2).reshape(
        *drive.shape[:-1], 4, 256
    )


def _late_forward(block, source):
    drive = block.write_adapter(source, block.reader(source))
    axes = block_coefficients(block.pole_scan, (*drive.shape[:-1], 256))
    controller = block.v8_controls
    promote = torch.is_autocast_enabled("cuda")
    collapse = block.path_collapse
    def candidate(mode):
        return _late_fields(drive, axes, controller, mode, promote)
    if drive.is_cuda:
        query = torch.stack(normalize(drive).chunk(2, -1), -1).unflatten(-2, (32, 2))
        x, y = (axis[:, :8].reshape(-1, 2) for axis in axes)
        ones = torch.stack((torch.ones_like(x[:, 0]), torch.zeros_like(x[:, 0])), -1)
        pack = axis_poles if controller.axial else _quadrants
        poles = pack(x, y, ones, ones)
        run = axial_late if controller.axial else late_fused
        observed = run(query, poles, controller(query, poles, 8),
                              controller.mode, drive.dtype == torch.bfloat16, promote)
        collapsed = collapse.collapse_grouped(observed)
    else:
        states = reference_readout(drive, *axes, promote=promote)
        active = controller.mode and (torch.is_grad_enabled() or torch.count_nonzero(controller.b_raw)
                                      or (controller.mode == 2 and torch.count_nonzero(controller.d_raw)))
        if active:
            states = _match_cpu(states, candidate(controller.mode), candidate(0))
        collapsed = torch.cat(collapse(states), -1)
    memory = block.memory_projection(collapsed.to(drive.dtype))
    return block.post_fusion.forward_residual_packed(source, memory)


def install(model, variant):
    import alphabet.complex_scan_stage as scan_stage
    import v3_even42
    from architecture import adapted, early_blocks, late_blocks

    # Dynamo guards the generated forward through the original module name.
    scan_stage._v8_early_scan = v3_even42._v8_early_scan = _early_scan
    scan_stage._v8_descriptor = _transition_descriptor
    axial = variant in AXIAL_VARIANTS
    mode = (2 if variant == AXIAL_VARIANTS[1] else 0) if axial else VARIANTS.index(variant)
    for _, block, transition, heads in early_blocks(model):
        block.v8_controls = Controls(heads, mode, axial)
        old = "collapse.scan(" if transition else "block.path_collapse.scan("
        module = "self, collapse" if transition else "block, block.path_collapse"
        # Adapt the pinned forward directly, because its generated wrapper has no
        # physical source file containing the inserted Polar call.
        original = scan_stage.ComplexScanStage._forward_packed if transition else v3_even42._early_forward
        read = ("drive = self.pole_input_projection(source)" if transition else "drive = block.reader(source)")
        write = "self" if transition else "block"
        edits = [(read, f"{read}\n    drive = {write}.write_adapter(source, drive)")]
        if transition:
            edits.extend((
                ('if getattr(collapse, "fuse_scan", False) and not emit_descriptor:',
                 'if getattr(collapse, "fuse_scan", False):'),
                ("memory = torch.cat((real, imag), -1)\n        descriptor = pole_x[0].new_empty((0,))",
                 "memory = torch.cat((real, imag), -1)\n        "
                 "descriptor = _v8_descriptor(self, pole_x, pole_y, drive) if emit_descriptor "
                 "else pole_x[0].new_empty((0,))"),
            ))
        forward = adapted(original, old, f"_v8_early_scan({module}, ", *edits)
        forward.__globals__["_v8_early_scan"] = _early_scan
        forward.__globals__["_v8_descriptor"] = _transition_descriptor
        block._forward_packed = MethodType(forward, block)
    for _, block in late_blocks(model):
        block.v8_controls = Controls(32, mode, axial)
        block._forward_packed = MethodType(_late_forward, block)
    model.suite_variant = variant
    return model
