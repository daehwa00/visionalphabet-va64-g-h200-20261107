"""Directional Lorentz scans for the all-stage and memory-aware suite."""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from alphabet.packed_execution import weighted_s2d_packed
from lorentz import (collapse_lanes, generators, late_lanes, packed_early, source_entries, states, zoh)
from pure_relation import DIRECTIONS
from transport import add, conj, congruence, lorentz, matrix_product, mul, pair, pauli, sweep, unitary
from v60_scalar_cuda import scalar_affine


class Controller(nn.Module):
    def __init__(self, heads, kind):
        super().__init__()
        self.kind = kind
        outputs, inputs = {"memory": (3, 6), "horizontal": (2, 4),
                           "diagonal": (4, 4), "input": (4, 4)}[kind]
        self.weight = nn.Parameter(torch.zeros(heads, outputs, inputs))
        self.bias = nn.Parameter(torch.zeros(heads, outputs))
        if kind == "diagonal":
            self.axis = nn.Parameter(torch.zeros(heads, 3))

    def forward(self, features):
        with torch.autocast(features.device.type, enabled=False):
            return (features.unsqueeze(-2) * self.weight).sum(-1) + self.bias


def adjoint(matrix):
    return tuple(conj(matrix[i]) for i in (0, 2, 1, 3))


def bounded_source(positive, direction):
    r = direction * torch.rsqrt(1 + direction.square().sum(-1, keepdim=True))
    a = positive * torch.rsqrt(1 + positive.square())
    return torch.cat((a.unsqueeze(-1), r), -1), r


def controls(raw, decay):
    boost, rotation, *torque = raw.unbind(-1)
    cap = (math.log(.995) - decay[..., :2].amax(-1)).clamp(0., 1.5)
    return cap * boost.tanh(), math.pi * (rotation / math.pi).tanh(), tuple(
        math.pi * (value / math.pi).tanh() for value in torque)


def exponential(real, imag):
    """Trace-zero exponential with an even series across the complex origin."""
    w_real = (real.square() - imag.square()).sum(-1)
    w_imag = 2 * (real * imag).sum(-1)
    small = w_real.square() + w_imag.square() < 1e-10
    # Compute the well-conditioned component first on each half-plane.
    re, im = torch.where(small, 1., w_real), torch.where(small, 0., w_imag)
    radius = torch.sqrt(re.square() + im.square())
    positive = re >= 0
    component = (.5 * (radius + torch.where(positive, re, -re))).sqrt()
    x = torch.where(positive, component, .5 * im / component)
    y = torch.where(positive, .5 * im / component, component)
    cosine = (x.cosh() * y.cos(), x.sinh() * y.sin())
    numerator = (x.sinh() * y.cos(), x.cosh() * y.sin())
    norm = x.square() + y.square()
    sinc = tuple(value / norm for value in mul(numerator, (x, -y)))
    squared = mul((w_real, w_imag), (w_real, w_imag))
    cosine_series = 1 + w_real / 2 + squared[0] / 24, w_imag / 2 + squared[1] / 24
    sinc_series = 1 + w_real / 6 + squared[0] / 120, w_imag / 6 + squared[1] / 120
    cosine = tuple(torch.where(small, a, b) for a, b in zip(cosine_series, cosine, strict=True))
    sinc = tuple(torch.where(small, a, b) for a, b in zip(sinc_series, sinc, strict=True))
    generator = tuple(add(a, (-b[1], b[0])) for a, b in zip(pauli(real), pauli(imag), strict=True))
    result = [mul(sinc, value) for value in generator]
    for i in (0, 3):
        result[i] = add(result[i], cosine)
    return tuple(result)


def input_frame(raw, decay, direction):
    xi, rotation, _ = controls(raw, decay)
    return exponential(.5 * xi.unsqueeze(-1) * direction, -.5 * rotation.unsqueeze(-1) * direction)


def memory_frame(controller, fields, features, direction, decay):
    real, imag = fields
    r11, r12, r21, r22 = real.unbind(-1)
    _, i12, i21, _ = imag.unbind(-1)
    vector = torch.stack((r12 + r21, i21 - i12, r11 - r22), -1)
    r_s = vector * torch.rsqrt(1 + vector.square().sum(-1, keepdim=True))
    trace = r11 + r22
    energy = trace * torch.rsqrt(1 + trace.square())
    alignment = (direction * r_s).sum(-1)
    torque = torch.cross(direction, r_s, dim=-1)
    raw = controller(torch.cat((features, alignment.unsqueeze(-1), energy.unsqueeze(-1)), -1))
    xi, rotation, (spin,) = controls(raw, decay)
    real_generator = .5 * xi.unsqueeze(-1) * direction
    imag_generator = -.5 * (rotation.unsqueeze(-1) * direction + spin.unsqueeze(-1) * torque)
    return exponential(real_generator, imag_generator), (alignment, torque, xi * direction.norm(dim=-1))


def horizontal_frame(controller, features, direction, decay):
    # Retain the inherited horizontal controller's feature order and parameterization.
    raw = controller(torch.cat((direction, features[..., :1]), -1))
    return lorentz(raw, direction, decay[..., :2].amax(-1) * .5, reverse=False)


def in_scan_order(fields):
    return tuple(value[..., [0, 2, 3, 1]] for value in fields)


def in_read_order(fields):
    return tuple(value[..., [0, 3, 1, 2]] for value in fields)


def rotate_fields(fields, frame):
    entries = tuple(zip(*(value.unbind(-1) for value in fields), strict=True))
    return tuple(torch.stack(p, -1) for p in zip(*congruence(entries, frame, 2), strict=True))


def scan_coefficients(axes):
    factors = tuple(in_scan_order(zoh(decay, phase)) for decay, phase, _, _ in axes)
    return tuple(row[:2] for row in factors), tuple(row[2:] for row in factors)


def directional(horizontal, vertical, *, coarse, early):
    h = tuple(horizontal(reverse) for reverse in (False, True))
    v = [vertical(h[int(x)], x, y) for x, y in DIRECTIONS]
    if coarse:
        v = [tuple(t[:, int(not y)::2, int(not x)::2] for t in state)
             for state, (x, y) in zip(v, DIRECTIONS, strict=True)]
    if not early:
        v = [v[i] for i in SCAN_TO_PAULI]
    return tuple(torch.stack(plane, 3) for plane in zip(*v, strict=True))


def scalar_prefix(a, u, dim):
    """Work-efficient inclusive prefix of independent complex affine maps."""
    count = u[0].size(dim)
    if count == 1:
        return u
    count_even = count - count % 2
    low = slice(0, count_even, 2)
    high = slice(1, count_even, 2)
    def take(fields, interval):
        return tuple(value.movedim(dim, 0)[interval].movedim(0, dim) for value in fields)
    left, right = take(a, low), take(a, high)
    paired = add(mul(right, take(u, low)), take(u, high))
    odd = scalar_prefix(mul(right, left), paired, dim)
    previous = take(odd, slice(0, (count - 1) // 2))
    tail = slice(2, count, 2)
    even_tail = add(mul(take(a, tail), previous), take(u, tail))
    even = tuple(torch.cat((head, rest), dim) for head, rest in zip(take(u, slice(0, 1)), even_tail, strict=True))
    result = []
    for e, o in zip(even, odd, strict=True):
        paired_values = torch.stack((e.narrow(dim, 0, o.size(dim)), o), dim + 1).flatten(dim, dim + 1)
        result.append(torch.cat((paired_values, e.narrow(dim, o.size(dim), count % 2)), dim))
    return tuple(result)


def diagonal_sweep(inputs, pole, weights, raw, decay, dim, reverse):
    xi, rotation, _ = controls(raw, decay)
    if reverse:
        rotation = -rotation
        pole, weights = conj(pole), conj(weights)
    cosine, sine = rotation.cos(), rotation.sin()
    exp = xi.exp()
    zero = torch.zeros_like(exp)
    factors = (torch.stack((exp, cosine, cosine, (-xi).exp()), -1),
               torch.stack((zero, -sine, sine, zero), -1))
    coefficients = mul(pole, factors)
    weighted = mul(weights, inputs)
    if inputs[0].is_cuda:
        return scalar_affine(*(value.contiguous() for value in (*coefficients, *weighted)), dim, reverse)
    order = slice(None, None, -1 if reverse else 1)
    state = tuple(torch.zeros_like(value.select(dim, 0)) for value in weighted)
    rows = []
    for a, b, r, i in zip(*(value.unbind(dim)[order] for value in (*coefficients, *weighted)), strict=True):
        state = add(mul((a, b), state), (r, i))
        rows.append(state)
    return tuple(torch.stack(plane, dim) for plane in zip(*rows[order], strict=True))


def static_sweep(inputs, pole, weights, dim, reverse):
    """Independent stationary reference in real and imaginary coordinates."""
    ar, ai = pole
    br, bi = weights
    if reverse:
        ai, bi = -ai, -bi
    real, imag = inputs
    ur, ui = br * real - bi * imag, br * imag + bi * real
    order = slice(None, None, -1 if reverse else 1)
    r, i = torch.zeros_like(ur.select(dim, 0)), torch.zeros_like(ui.select(dim, 0))
    real_rows, imag_rows = [], []
    for u, v in zip(ur.unbind(dim)[order], ui.unbind(dim)[order], strict=True):
        r, i = (ar * r - ai * i) + u, (ar * i + ai * r) + v
        real_rows.append(r)
        imag_rows.append(i)
    return torch.stack(real_rows[order], dim), torch.stack(imag_rows[order], dim)


def affine_congruence_prefix(carrier, factor, source, dim):
    """Compose site-local affine congruences as an inclusive parallel prefix."""
    count = source[0][0].size(dim)
    step = 1
    while step < count:
        def split(value):
            return value.narrow(dim, 0, step), value.narrow(dim, step, count - step), value.narrow(dim, 0, count - step)
        cp, cr, cl = zip(*(split(value) for value in carrier), strict=True)
        fp, fr, fl = zip(*(tuple(zip(*(split(p) for p in value), strict=True)) for value in factor), strict=True)
        sp, sr, sl = zip(*(tuple(zip(*(split(p) for p in value), strict=True)) for value in source), strict=True)
        composed_source = tuple(add(value, mul(cr, transported))
                                for value, transported in zip(sr, congruence(sl, fr, 2), strict=True))
        source = tuple(tuple(torch.cat((head, tail), dim) for head, tail in zip(pair_head, pair_tail, strict=True))
                       for pair_head, pair_tail in zip(sp, composed_source, strict=True))
        product = matrix_product(fr, fl, 2)
        factor = tuple(tuple(torch.cat((head, tail), dim) for head, tail in zip(pair_head, pair_tail, strict=True))
                       for pair_head, pair_tail in zip(fp, product, strict=True))
        carrier = tuple(torch.cat((head, tail), dim) for head, tail in zip(cp, mul(cr, cl), strict=True))
        step *= 2
    return tuple(torch.stack(plane, -1) for plane in zip(*source, strict=True))


def vertical_memory_sweep(source, weights, frame, axis, reverse):
    decay, frequency, delta, _ = axis
    half = .5 * delta
    sign = -1 if reverse else 1
    angles = torch.stack((sign * half, -sign * half), -1)
    magnitudes = (.5 * decay[..., :2]).exp()
    diagonal = tuple(zip(*(value.unbind(-1) for value in (magnitudes * angles.cos(), magnitudes * angles.sin())),
                         strict=True))
    carrier_phase = sign * frequency[..., 0]
    carrier = (carrier_phase.cos().expand_as(frame[0][0]), carrier_phase.sin().expand_as(frame[0][0]))
    if reverse:
        frame = adjoint(frame)
        weights = conj(weights)
    transfer = tuple(mul(value, diagonal[i % 2]) for i, value in enumerate(frame))
    inputs = tuple(zip(*(value.unbind(-1) for value in mul(weights, source)), strict=True))
    if reverse:
        carrier = tuple(value.flip((1,)) for value in carrier)
        transfer = tuple(tuple(value.flip((1,)) for value in lane) for lane in transfer)
        inputs = tuple(tuple(value.flip((1,)) for value in lane) for lane in inputs)
    fields = affine_congruence_prefix(carrier, transfer, inputs, 1)
    return tuple(value.flip((1,)) for value in fields) if reverse else fields


def allstage_fields(controller, centered, positive, direction, axes, *, coarse=False, early=False):
    inputs = in_scan_order(centered)
    poles, weights = scan_coefficients(axes)
    features, direction = bounded_source(positive, direction)
    if controller is None:
        def run(source, axis, dim, reverse):
            return static_sweep(source, poles[axis], weights[axis], dim, reverse)
    elif controller.kind == "diagonal":
        h, v = controller(features).unflatten(-1, (2, 2)).unbind(-2)
        basis = unitary(.5 * controller.axis, global_phase=False, reverse=False)
        inputs = rotate_fields(inputs, adjoint(basis))

        def run(source, axis, dim, reverse):
            return diagonal_sweep(source, poles[axis], weights[axis], (h, v)[axis], axes[axis][0], dim, reverse)
    else:
        raw = controller(features).unflatten(-1, (2, 2)).unbind(-2)
        frames = tuple(input_frame(coords, axis[0], direction) for coords, axis in zip(raw, axes, strict=True))

        def run(source, axis, dim, reverse):
            frame = adjoint(frames[axis]) if reverse else frames[axis]
            return sweep(source, poles[axis], frame, dim, reverse, weights=weights[axis])

    fields = directional(lambda x: run(inputs, 0, 2, x), lambda source, _, y: run(source, 1, 1, y),
                         coarse=coarse, early=early)
    if controller is not None and controller.kind == "diagonal":
        fields = rotate_fields(fields, basis)
    return in_read_order(fields)


def memory_paths(block, centered, axes, positive, direction):
    features, direction_unit = bounded_source(positive, direction)
    frame = horizontal_frame(block.transport, features, direction_unit, axes[0][0])
    inputs = in_scan_order(centered)
    poles, weights = scan_coefficients(axes)

    def horizontal(reverse):
        return sweep(inputs, poles[0], adjoint(frame) if reverse else frame, 2, reverse, weights=weights[0])

    def vertical(source, _x, reverse):
        frame, _ = memory_frame(block.memory_transport, source, features, direction_unit, axes[1][0])
        return vertical_memory_sweep(source, weights[1], frame, axes[1], reverse)

    transported = directional(horizontal, vertical, coarse=False, early=False)
    return transported, inputs, poles, frame, weights


def memory_fields(block, centered, baseline, axes, positive, direction):
    transported, inputs, poles, frame, weights = memory_paths(block, centered, axes, positive, direction)
    identity = tuple(pair(torch.ones_like(value[0]) if i in (0, 3) else torch.zeros_like(value[0]))
                     for i, value in enumerate(frame))
    reference = directional(lambda reverse: sweep(inputs, poles[0], identity, 2, reverse, weights=weights[0]),
                            lambda source, _, rev: vertical_memory_sweep(source, weights[1], identity, axes[1], rev),
                            coarse=False, early=False)
    return tuple(a + (b - c) for a, b, c in zip(baseline, in_read_order(transported), in_read_order(reference), strict=True))


def early_fields(block, scan, drive, gain, coarse):
    # Limit the live working set at full ImageNet benchmark batch sizes.
    if drive.is_cuda and drive.size(0) > 128:
        return torch.cat([checkpoint(early_fields, block, scan, d, g, coarse, use_reentrant=False)
                          for d, g in zip(drive.split(128), gain.split(128), strict=True)])
    centered, (positive, _, _, direction), _ = source_entries(drive, gain, None)
    axes = generators(scan, early=True, full_carrier=True)
    fields = allstage_fields(getattr(block, "v60_transport", None), centered, positive, direction, axes,
                             early=True, coarse=coarse)
    return packed_early(fields).to(drive.dtype)


def early_forward(block, source):
    drive = block.reader(source)
    fields = early_fields(block, block.pole_scan, drive, block.write_adapter(source), False)
    memory = block.path_collapse(fields).to(drive.dtype)
    if block.memory_projection is not None:
        memory = block.memory_projection.forward_packed(memory)
    return block.post_fusion.forward_residual_packed(source, memory)


def transition_forward(block, source, *, emit_descriptor):
    drive = block.pole_input_projection(source)
    fields = early_fields(block, block, drive, block.write_adapter(source), True)
    memory = block.quadrant_path_mode_combiner(fields)
    transition = block.augmented
    carry = weighted_s2d_packed(source, transition.carry_weight)
    return transition(memory, carry_real=carry, memory_planar=False), drive.new_empty(0)


def late_forward(block, source):
    drive = block.reader(source)
    gain, axis = block.write_adapter(source)
    centered, (positive, _, _, direction), query = source_entries(drive, gain, axis)
    scan = block.pole_scan
    axes = generators(scan, early=False)
    if hasattr(block, "memory_transport"):
        baseline, _ = states(centered, axes, coarse=False, early=False, scan=scan)
        fields = memory_fields(block, centered, baseline, axes, positive, direction)
    else:
        controller = getattr(block, "v60_transport", None)
        if drive.is_cuda and drive.size(0) > 128:
            chunks = zip(*(value.split(128) for value in (*centered, positive, direction)), strict=True)
            scanned = [checkpoint(allstage_fields, controller, (real, imag), a, h, axes, use_reentrant=False)
                       for real, imag, a, h in chunks]
            fields = tuple(torch.cat(plane) for plane in zip(*scanned, strict=True))
        else:
            fields = allstage_fields(controller, centered, positive, direction, axes)
    return collapse_lanes(block, source, drive, late_lanes(fields, centered, query, True))
