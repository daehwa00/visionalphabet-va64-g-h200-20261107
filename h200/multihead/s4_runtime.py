"""S4 transport integration with the inherited directional readouts."""

import torch
from torch.nn import functional as F

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from alphabet.softball_lindblad_unified import _sweep, block_coefficients
from alphabet.softball_ref3x3_fast import _grouped_paths, entries, normalize
from lorentz import collapse_lanes, permute_entries, zoh
from pure_relation import DIRECTIONS, fast_states, reference_states, split_query
from transport import identity_paths, lorentz, paths, unitary


def correct(baseline, inputs, poles, frames, weights=(None, None)):
    transported = paths(inputs, poles, frames, weights)
    reference = identity_paths(inputs, poles, frames, weights)
    return tuple(a + (b - c) for a, b, c in zip(baseline, transported, reference, strict=True))


def lorentz_frames(controller, positive, direction, axes):
    h = direction * torch.rsqrt(1 + direction.square().sum(-1, keepdim=True))
    a = positive * torch.rsqrt(1 + positive.square())
    values = controller(torch.cat((h, a.unsqueeze(-1)), -1))
    return tuple(tuple(lorentz(coords, h, decay[:, :2].amax(-1) * .5, reverse=reverse)
                       for reverse in (False, True))
                 for coords, (decay, _, _, _) in zip(values, axes, strict=True))


def lorentz_fields(controller, centered, baseline, axes, positive, direction):
    frames = lorentz_frames(controller, positive, direction, axes)
    factors = [zoh(decay, frequency) for decay, frequency, _, _ in axes]
    order = (0, 2, 3, 1)
    poles = tuple(tuple(permute_entries(value, order) for value in axis[:2]) for axis in factors)
    weights = tuple(tuple(permute_entries(value, order) for value in axis[2:]) for axis in factors)
    result = correct(tuple(permute_entries(p, order) for p in baseline),
                     tuple(permute_entries(p, order) for p in centered),
                     poles, frames, weights)
    return tuple(permute_entries(p, (0, 3, 1, 2)) for p in result)


def unitary_frames(controller, drive):
    qr, qi = split_query(drive)
    features = torch.stack((qr, qi), -1).flatten(-2)
    return tuple(tuple(unitary(coords, global_phase=controller.kind == "u2", reverse=reverse)
                       for reverse in (False, True))
                 for coords in controller(features))


def gibbs_entries(drive, beta_raw, gain, angles, *, centered=True):
    real, imag = drive.float().unflatten(-1, (2, 32, 2)).unbind(-3)
    a, c = real.unbind(-1)
    b, d = imag.unbind(-1)
    beta = F.softplus(beta_raw.float())
    radius = (b.square() + c.square() + d.square() + 1e-12).sqrt()
    scaled = beta * radius
    ratio = torch.where(radius < 1e-4, beta * (1 - scaled.square() / 3), scaled.tanh() / radius)
    x, y, z = -ratio * b, -ratio * c, -ratio * d
    sx, sy, sz = angles.sin().unbind(-1)
    cx, cy, cz = angles.cos().unbind(-1)
    y, z = cx * y - sx * z, sx * y + cx * z
    x, z = cy * x + sy * z, -sy * x + cy * z
    x, y = cz * x - sz * y, sz * x + cz * y
    half = .5 * (gain * (2 * a.sigmoid()))
    trace = half - .5 if centered else half
    rx, iy, dz = half * x, half * y, half * z
    zero = torch.zeros_like(rx)
    return torch.stack((trace + dz, rx, rx, trace - dz), -1), torch.stack((zero, -iy, iy, zero), -1)


def gibbs_lanes(fields, inputs, drive):
    real, imag = fields
    r11, r12, r21, r22 = real.unbind(-1)
    i11, i12, i21, i22 = imag.unbind(-1)
    tr, z = .5 * (r11 + r22), .5 * (r11 - r22)
    ti, zi = .5 * (i11 + i22), .5 * (i11 - i22)
    u11, ur, _, u22 = inputs[0].unsqueeze(-3).unbind(-1)
    ui = inputs[1][..., 1].unsqueeze(-2)
    qr, qi = drive.float().unflatten(-1, (2, 32, 2)).unbind(-3)
    ar, br = qr.unbind(-1)
    ai, bi = qi.unbind(-1)
    scale = (1 + ar.square() + ai.square() + br.square() + bi.square()).rsqrt()
    ar, ai, br, bi = ((p * scale).unsqueeze(-2) for p in (ar, ai, br, bi))
    d11r, d11i = 2 * (tr + z) - u11, 2 * (ti + zi)
    d22r, d22i = 2 * (tr - z) - u22, 2 * (ti - zi)
    d12r, d12i = 2 * r12 - ur, 2 * i12 - ui
    d21r, d21i = 2 * r21 - ur, 2 * i21 + ui
    g1r = (d11r * ar - d11i * ai) + (d12r * br - d12i * bi)
    g1i = (d11r * ai + d11i * ar) + (d12r * bi + d12i * br)
    g2r = (d21r * ar - d21i * ai) + (d22r * br - d22i * bi)
    g2i = (d21r * ai + d21i * ar) + (d22r * bi + d22i * br)
    return torch.stack((tr, g1r, g2r, z), -1), torch.stack((ti, g1i, g2i, zi), -1)


def gibbs_forward(block, source, drive, gain, angles):
    scan = block.pole_scan
    inputs = gibbs_entries(drive, block.beta_raw, gain, angles)
    axes = tuple(axis[:, [3, 4, 6, 7, 8]] for axis in block_coefficients(scan, (*drive.shape[:-1], 256)))
    if drive.is_cuda:
        fields, _ = fast_states(inputs, axes, memory_policy=scan.scan_memory_policy)
    else:
        fields, _ = reference_states(inputs, axes)
    if hasattr(block, "transport"):
        poles = tuple(tuple(axis[:, :4].unbind(-1)) for axis in axes)
        fields = correct(fields, inputs, poles, unitary_frames(block.transport, drive))
    return collapse_lanes(block, source, drive, gibbs_lanes(fields, inputs, drive))


def bipolar_transport_readout(block, drive, x, y, *, promote):
    query = normalize(drive)
    inputs = tuple(p.unflatten(-1, (32, 8)) for p in entries(query))
    horizontal = [_sweep(inputs, x, 2, reverse, False) for reverse in (False, True)]
    vertical = [_sweep(horizontal[int(h)], y, 1, v, False) for h, v in DIRECTIONS]
    with_anchor = lambda p: torch.cat((torch.zeros_like(p[..., :1]), p), -1)
    poles = tuple(tuple(with_anchor(p) for p in axis[:, :8].unbind(-1)) for axis in (x, y))
    ordered = tuple(torch.stack(tuple(with_anchor(vertical[i][plane]) for i in SCAN_TO_PAULI), 3)
                    for plane in (0, 1))
    fields = correct(ordered, tuple(with_anchor(p) for p in inputs), poles,
                     unitary_frames(block.transport, drive))
    return bipolar_lanes(query, fields, drive.dtype, promote)


def bipolar_lanes(query, fields, dtype, promote):
    row_order = [SCAN_TO_PAULI.index(i) for i in range(4)]
    cartesian = torch.stack(tuple(p[:, :, :, row_order, :, 1:].flatten(-2).movedim(3, 0)
                                  for p in fields), 1).unflatten(0, (2, 2)).transpose(1, 2)
    mode_major = _grouped_paths(query, cartesian, dtype, promote)
    return (mode_major.unflatten(-1, (2, 4))[..., list(SCAN_TO_PAULI)]
            .permute(1, 3, 2, 0).flatten(-2)
            .reshape(*query.shape[:-1], 4, 256))
