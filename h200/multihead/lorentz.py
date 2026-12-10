"""Lorentz-cone source and directional carrier scans."""
import torch
from torch import nn
from torch.nn import functional as F

from alphabet.packed_execution import weighted_s2d_packed
from alphabet.product_scan_pipeline import product_scan_anchored_packed, run_product_scan_pipeline_packed
from alphabet.softball_lindblad_unified import _rates
from observables import ContextEncoder

CENTER = 0.541324854612918


class LorentzWrite(ContextEncoder):
    def __init__(self, width, heads=32):
        super().__init__(width, 32, heads * 4)
        self.heads = heads

    def forward(self, source):
        p = self.encode(source).unflatten(-1, (self.heads, 4))
        return 2 * p[..., 0].sigmoid(), p[..., 1:]


def rotate(h, axis):
    angle2 = axis.square().sum(-1, keepdim=True)
    angle = angle2.clamp_min(1e-8).sqrt()
    first = torch.cross(axis, h, dim=-1)
    sinc = torch.where(angle2 < 1e-8, 1 - angle2 / 6, torch.sinc(angle / torch.pi))
    cosc = .5 * torch.sinc(angle / (2 * torch.pi)).square()
    return h + sinc * first + cosc * torch.cross(axis, first, dim=-1)


def source_entries(drive, gain, axis):
    re, im = (plane.float().unflatten(-1, (-1, 2)) for plane in drive.chunk(2, -1))
    a, c = re.unbind(-1)
    b, d = im.unbind(-1)
    positive = F.softplus(a + CENTER)
    h = torch.stack((b, c, d), -1)
    x0 = (positive.square() + h.square().sum(-1) + 1e-12).sqrt()
    rotated = h if axis is None else rotate(h, axis)
    hx, hy, hz = (rotated * (.5 * gain).unsqueeze(-1)).unbind(-1)
    midpoint = .5 * (gain * x0 - 1)
    zero = torch.zeros_like(hx)
    centered = (torch.stack((midpoint + hz, midpoint - hz, hx, hx), -1),
                torch.stack((zero, zero, -hy, hy), -1))
    return centered, (positive, h, x0, rotated), (re, im)


def generators(scan, *, early, carrier_free=False, full_carrier=False):
    result = []
    for suffix, damping, phase in zip(("h", "v"), scan._damping_fields(), scan._effective_phases(), strict=True):
        if early:
            sigma = damping.float().flatten().unflatten(-1, (-1, 2)).mean(-1)
            if hasattr(scan, "transport_min_sigma"):
                sigma = sigma.clamp_min(scan.transport_min_sigma)
            delta = getattr(scan, f"pair_delta_theta_{suffix}")
            eta = getattr(scan, f"pair_eta_raw_{suffix}")
            if full_carrier:
                dephase = None
                omega = phase.float().flatten().unflatten(-1, (-1, 2)).mean(-1)
            else:
                relative = getattr(scan, f"pair_dephase_raw_{suffix}")
                dephase = torch.stack((relative, torch.zeros_like(relative)), -1)
                omega = torch.zeros_like(sigma)
        else:
            sigma = damping.float().flatten()
            if hasattr(scan, "transport_min_sigma"):
                sigma = sigma.clamp_min(scan.transport_min_sigma)
            omega = phase.float().flatten()
            t1, t2 = getattr(scan, f"theta_{suffix}").unbind(-1)
            delta = t1 - t2
            eta = getattr(scan, f"eta_raw_{suffix}")
            dephase = getattr(scan, f"dephase_raw_{suffix}", None)
        if carrier_free:
            omega = torch.zeros_like(omega)
        eta1, eta2, _, d1, d2 = _rates(sigma, eta, dephase, None)
        gamma = .5 * sigma * (d1 - d2).square()
        cross = sigma + eta1 + eta2 + gamma
        decay = -torch.stack((sigma + 2 * eta1, sigma + 2 * eta2, cross, cross), -1)
        frequency = torch.stack((omega, omega, omega + delta, omega - delta), -1)
        result.append((decay, frequency, delta, gamma))
    return result


def zoh(decay, frequency):
    magnitude = decay.exp()
    ar, ai = magnitude * frequency.cos(), magnitude * frequency.sin()
    delta = torch.expm1(decay) - 2 * magnitude * (.5 * frequency).sin().square()
    norm = decay.square() + frequency.square()
    safe = norm.clamp_min(1e-12)
    br = torch.where(norm < 1e-12, 1 + .5 * decay, (delta * decay + ai * frequency) / safe)
    bi = torch.where(norm < 1e-12, .5 * frequency, (ai * decay - delta * frequency) / safe)
    return ar, ai, br, bi


def states(inputs, axes, *, coarse, early, scan, emit_descriptor=False):
    # Two populations are real and the coherence is complex in Early blocks.
    # The generic scan also allocates temporary imaginary population planes.
    lanes = 3 if early else 4
    real, imag = inputs
    packed = torch.cat((real[..., :lanes].flatten(-2), imag[..., :lanes].flatten(-2)), -1)
    dtype = real.dtype
    if early and real.is_cuda and torch.is_autocast_enabled("cuda") and not emit_descriptor:
        dtype = torch.bfloat16
    packed = packed.to(dtype)
    poles = [tuple(p[..., :lanes].reshape(1, 1, 1, -1) for p in zoh(decay, freq))
             for decay, freq, _, _ in axes]
    # A uniform, power-of-two normalization is inverted at the output.
    floor = 4096.
    opts = dict(gain_normalization="pointwise", memory_policy=scan.scan_memory_policy,
                epsilon=floor, ordered_pole_gradients=True)
    if coarse:
        output, descriptor = run_product_scan_pipeline_packed(
            *poles, packed, epilogue="coarse", emit_descriptor=emit_descriptor, **opts)
    else:
        output, _ = product_scan_anchored_packed(*poles, packed, native=False, **opts)
        descriptor = packed.new_empty(0)
    fields = tuple((plane.float() * 64).unflatten(-1, (-1, lanes)) for plane in output.chunk(2, -1))
    return fields, descriptor


def permute_entries(value, order, dim=-1):
    entries = value.unbind(dim)
    return torch.stack(tuple(entries[i] for i in order), dim)


def late_lanes(fields, centered, query, relational):
    real, imag = fields
    sr11, sr22, sr12, sr21 = real.unbind(-1)
    si11, si22, si12, si21 = imag.unbind(-1)
    def axes(a, b):
        return .5 * (a + b), .5 * (a - b)
    rt, rz = axes(sr11, sr22)
    it, iz = axes(si11, si22)
    if not relational:
        return torch.stack((rt, rz, sr12, sr21), -1), torch.stack((it, iz, si12, si21), -1)
    qr, qi = query
    inv = torch.rsqrt(1 + (qr.square() + qi.square()).sum(-1, keepdim=True))
    qr, qi = (value.unsqueeze(3) for value in (qr * inv, qi * inv))
    ur, ui = (value.unsqueeze(3) for value in centered)
    rr = permute_entries(2 * real - ur, (0, 2, 3, 1)).unflatten(-1, (2, 2))
    ri = permute_entries(2 * imag - ui, (0, 2, 3, 1)).unflatten(-1, (2, 2))
    gr = (rr * qr.unsqueeze(-2) - ri * qi.unsqueeze(-2)).sum(-1)
    gi = (rr * qi.unsqueeze(-2) + ri * qr.unsqueeze(-2)).sum(-1)
    return torch.cat((rt.unsqueeze(-1), gr, rz.unsqueeze(-1)), -1), torch.cat((it.unsqueeze(-1), gi, iz.unsqueeze(-1)), -1)


def packed_early(fields):
    r11, r22, r12, _ = fields[0].unbind(-1)
    i12 = fields[1].select(-1, 2)
    return torch.cat((torch.stack((r11, r12), -1).flatten(-2),
                      torch.stack((r22, i12), -1).flatten(-2)), -1)


def late_forward(block, source):
    drive = block.reader(source)
    gain, axis = block.write_adapter(source)
    scan = block.pole_scan
    if getattr(block, "gibbs_write", False):
        from s4_runtime import gibbs_forward
        return gibbs_forward(block, source, drive, gain, axis)
    centered, (positive, _, _, direction), query = source_entries(drive, gain, axis)
    axes = generators(scan, early=False)
    fields, _ = states(centered, axes, coarse=False, early=False, scan=scan)
    if hasattr(block, "transport"):
        from s4_runtime import lorentz_fields
        fields = lorentz_fields(block.transport, centered, fields, axes, positive, direction)
    lanes = late_lanes(fields, centered, query, block.relational_readout)
    return collapse_lanes(block, source, drive, lanes)


def collapse_lanes(block, source, drive, lanes):
    collapse = block.path_collapse
    if drive.is_cuda:
        fields = torch.stack(lanes, -3).movedim(-1, 0).flatten(-2).contiguous()
        collapsed = collapse.collapse_grouped(fields.to(drive.dtype))
    else:
        fields = torch.cat(tuple(p.flatten(-2) for p in lanes), -1)
        collapsed = torch.cat(collapse(fields), -1)
    memory = block.memory_projection(collapsed.to(drive.dtype))
    return block.post_fusion.forward_residual_packed(source, memory)


def early_fields(scan, drive, gain, *, coarse=False, emit_descriptor=False):
    if drive.is_cuda and drive.shape[0] > 256:
        chunks = [early_fields(scan, part, amplitude, coarse=coarse, emit_descriptor=emit_descriptor)
                  for part, amplitude in zip(drive.split(256), gain.split(256), strict=True)]
        return tuple(torch.cat(parts) for parts in zip(*chunks, strict=True))
    centered, _, _ = source_entries(drive, gain, None)
    fields, descriptor = states(centered, generators(scan, early=True), coarse=coarse,
                                early=True, scan=scan, emit_descriptor=emit_descriptor)
    return packed_early(fields).to(drive.dtype), descriptor


def early_forward(block, source):
    drive = block.reader(source)
    fields, _ = early_fields(block.pole_scan, drive, block.write_adapter(source))
    memory = block.path_collapse(fields).to(drive.dtype)
    if block.memory_projection is not None:
        memory = block.memory_projection.forward_packed(memory)
    return block.post_fusion.forward_residual_packed(source, memory)


def transition_forward(block, source, *, emit_descriptor):
    drive = block.pole_input_projection(source)
    fields, descriptor = early_fields(block, drive, block.write_adapter(source), coarse=True,
                                     emit_descriptor=emit_descriptor)
    memory = block.quadrant_path_mode_combiner(fields)
    transition = block.augmented
    carry = weighted_s2d_packed(source, transition.carry_weight)
    return transition(memory, carry_real=carry, memory_planar=False), descriptor


def add_dephase(scan):
    for suffix in ("h", "v"):
        theta = getattr(scan, f"theta_{suffix}")
        initial = torch.zeros_like(theta)
        initial[:, 0] = 1e-3
        setattr(scan, f"dephase_raw_{suffix}", nn.Parameter(initial))
