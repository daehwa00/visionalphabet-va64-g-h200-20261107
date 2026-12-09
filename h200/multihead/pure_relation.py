"""Two-coordinate relation writes and the inherited directional scan layout."""

import torch
from torch import nn

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from alphabet.packed_execution import weighted_s2d_packed
from alphabet.product_scan_pipeline import product_scan_anchored_packed, run_product_scan_pipeline_packed
from alphabet.softball_lindblad_unified import axis_coefficients, block_coefficients

DENSITY = (3, 4, 6, 7)
AMPLITUDE = (0, 1, 2, 5)
DIRECTIONS = ((False, False), (True, False), (False, True), (True, True))


def split_query(drive):
    re, im = (part.unflatten(-1, (-1, 2)) for part in drive.float().chunk(2, -1))
    scale = torch.rsqrt(1 + (re.square() + im.square()).sum(-1, keepdim=True))
    return re * scale, im * scale


def relation(query):
    (a, b), (c, d) = (part.unbind(-1) for part in query)
    cross = a * b + c * d
    phase = c * b - a * d
    zero = torch.zeros_like(phase)
    return (torch.stack((a.square() + c.square(), cross, cross, b.square() + d.square()), -1),
            torch.stack((zero, phase, -phase, zero), -1))


def relation_axes(scan, shape, *, early, carrier_free=False):
    if not early:
        axes = block_coefficients(scan, shape, decouple_carrier=carrier_free)
        return tuple(axis[:, [*DENSITY, 8]] for axis in axes)
    result = []
    for suffix, damping, phase in zip(("h", "v"), scan._damping_fields(), scan._effective_phases(), strict=True):
        sigma = damping.flatten().unflatten(-1, (-1, 2)).mean(-1)
        omega = phase.float().unflatten(-1, (-1, 2)).mean(-1)
        if carrier_free:
            omega = torch.zeros_like(omega)
        theta = getattr(scan, f"pair_delta_theta_{suffix}")
        half = .5 * theta
        decay = (-sigma).exp()
        eta = getattr(scan, f"pair_eta_raw_{suffix}")
        relative = getattr(scan, f"pair_dephase_raw_{suffix}")
        dephase = torch.stack((relative, torch.zeros_like(relative)), -1)
        axis = axis_coefficients(decay * omega.cos(), decay * omega.sin(), sigma,
                                 torch.stack((half, -half), -1), eta, dephase)
        result.append(axis[:, [*DENSITY, 8]])
    return tuple(result)


def sweep(inputs, coefficients, dim, reverse, *, jump):
    ar, ai = coefficients[..., :4, :].unbind(-1)
    br, bi = coefficients[..., 4:5, :].unbind(-1)
    if reverse:
        ai, bi = -ai, -bi
    re, im = inputs
    sr, si = torch.zeros_like(re.select(dim, 0)), torch.zeros_like(im.select(dim, 0))
    order = slice(None, None, -1 if reverse else 1)
    rows_r, rows_i = [], []
    for ur, ui in zip(re.unbind(dim)[order], im.unbind(dim)[order], strict=True):
        nr, ni = sr * ar - si * ai + ur, sr * ai + si * ar + ui
        if jump:
            mask = ar.new_tensor((1, 0, 0, 1))
            other_r, other_i = sr.flip(-1), si.flip(-1)
            nr = nr + mask * (br * other_r - bi * other_i)
            ni = ni + mask * (br * other_i + bi * other_r)
        sr, si = nr, ni
        rows_r.append(sr)
        rows_i.append(si)
    return torch.stack(rows_r[order], dim), torch.stack(rows_i[order], dim)


def directional_endpoints(field, coarse):
    if coarse:
        return torch.stack(tuple(field[:, int(not y)::2, int(not x)::2]
                                 for x, y in DIRECTIONS), 3)
    return field.unsqueeze(3)


def reference_states(inputs, axes, *, jump=False, coarse=False, pauli=True):
    horizontal = [sweep(inputs, axes[0], 2, x, jump=jump) for x in (False, True)]
    vertical = [sweep(horizontal[int(x)], axes[1], 1, y, jump=jump) for x, y in DIRECTIONS]
    if coarse:
        vertical = [tuple(t[:, int(not y)::2, int(not x)::2] for t in state)
                    for state, (x, y) in zip(vertical, DIRECTIONS, strict=True)]
    if pauli:
        vertical = [vertical[i] for i in SCAN_TO_PAULI]
    return tuple(torch.stack(planes, 3) for planes in zip(*vertical, strict=True)), horizontal


def product_axes(axes):
    result = []
    for axis in axes:
        ar, ai = (p.flatten().view(1, 1, 1, -1) for p in axis[:, :4].unbind(-1))
        result.append((ar, ai, torch.ones_like(ar), torch.zeros_like(ai)))
    return tuple(result)


def fast_states(inputs, axes, *, coarse=False, memory_policy="retain", emit_descriptor=False,
                storage_dtype=torch.float32):
    drive = torch.cat(tuple(p.flatten(-2) for p in inputs), -1).to(storage_dtype)
    poles = product_axes(axes)
    # The scan normalizes by a clamped tap variance. For contractions, each
    # axis variance is <= its length. A power-of-two floor makes that scale
    # uniform and exactly reversible in both forward and backward.
    floor = 4096.0  # The largest feature grid is 56 x 56.
    options = dict(gain_normalization="pointwise", memory_policy=memory_policy,
                   epsilon=floor, ordered_pole_gradients=True)
    if coarse:
        packed, descriptor = run_product_scan_pipeline_packed(
            *poles, drive, epilogue="coarse", emit_descriptor=emit_descriptor, **options,
        )
    else:
        packed, _ = product_scan_anchored_packed(*poles, drive, native=False, **options)
        descriptor = drive.new_empty((0,))
    return tuple((p * floor**.5).unflatten(-1, (-1, 4)) for p in packed.chunk(2, -1)), descriptor


def relation_paths(query, inputs, states, *, coarse=False, late=False):
    vr, vi = (directional_endpoints(p, coarse) for p in query)
    qr, qi = (directional_endpoints(p, coarse) for p in inputs)
    sr, si = states
    rr = (2 * sr - qr).unflatten(-1, (2, 2))
    ii = (2 * si - qi).unflatten(-1, (2, 2))
    vr, vi = vr.unsqueeze(-2), vi.unsqueeze(-2)
    real = (rr * vr - ii * vi).sum(-1)
    imag = (rr * vi + ii * vr).sum(-1)
    if late:
        def lanes(values, g):
            # Preserve the inherited anchor, two covariant modes, coherence slot order.
            trace = values[..., :1] + values[..., 3:4]
            return torch.cat((trace, g, values[..., 1:2]), -1)
        real, imag = lanes(sr, real), lanes(si, imag)
    return torch.cat((real.flatten(-2), imag.flatten(-2)), -1)


def scan_relation(scan, drive, *, early, coarse=False, emit_descriptor=False):
    # Native kernels index packed directional output with signed 32-bit offsets.
    # Chunk the large-grid benchmark without changing any spatial recurrence.
    if drive.is_cuda and early and drive.shape[0] > 512:
        rows = [scan_relation(scan, part.contiguous(), early=early, coarse=coarse,
                              emit_descriptor=emit_descriptor) for part in drive.split(512)]
        return tuple(torch.cat(parts) for parts in zip(*rows, strict=True))
    query = split_query(drive)
    inputs = relation(query)
    axes = relation_axes(scan, drive.shape, early=early)
    if not early and hasattr(scan, "jump_raw_h"):
        states, _ = reference_states(inputs, axes, jump=True)
        descriptor = drive.new_empty((0,))
    else:
        storage = drive.dtype if early and drive.is_cuda else torch.float32
        states, descriptor = fast_states(inputs, axes, coarse=coarse, memory_policy=scan.scan_memory_policy,
                                         emit_descriptor=emit_descriptor, storage_dtype=storage)
    return relation_paths(query, inputs, states, coarse=coarse, late=not early), descriptor


def late_pure_forward(block, source):
    drive = block.write_adapter(source, block.reader(source))
    fields, _ = scan_relation(block.pole_scan, drive, early=False)
    collapse = block.path_collapse
    if drive.is_cuda:
        grouped = fields.unflatten(-1, (2, 32, 4)).movedim(-1, 0).flatten(-2).contiguous()
        collapsed = collapse.collapse_grouped(grouped.to(drive.dtype))
    else:
        collapsed = torch.cat(collapse(fields), -1)
    memory = block.memory_projection(collapsed.to(drive.dtype))
    return block.post_fusion.forward_residual_packed(source, memory)


def early_pure_forward(block, source):
    drive = block.write_adapter(source, block.reader(source))
    fields, _ = scan_relation(block.pole_scan, drive, early=True)
    memory = block.path_collapse(fields.to(drive.dtype)).to(drive.dtype)
    if block.memory_projection is not None:
        memory = block.memory_projection.forward_packed(memory)
    return block.post_fusion.forward_residual_packed(source, memory)


def transition_pure_forward(block, source, *, emit_descriptor):
    drive = block.write_adapter(source, block.pole_input_projection(source))
    fields, descriptor = scan_relation(block, drive, early=True, coarse=True, emit_descriptor=emit_descriptor)
    memory = block.quadrant_path_mode_combiner(fields.to(drive.dtype))
    transition = block.augmented
    carry = weighted_s2d_packed(source, transition.carry_weight)
    state = transition(memory, carry_real=carry, memory_planar=False)
    return state, descriptor


def add_half_pole_parameters(scan):
    heads = scan.modes // 2
    exemplar = scan.phase_x
    for suffix in ("h", "v"):
        setattr(scan, f"pair_delta_theta_{suffix}", nn.Parameter(exemplar.new_zeros(heads)))
        setattr(scan, f"pair_eta_raw_{suffix}", nn.Parameter(exemplar.new_zeros(heads, 2)))
        setattr(scan, f"pair_dephase_raw_{suffix}", nn.Parameter(exemplar.new_full((heads,), 1e-3)))
