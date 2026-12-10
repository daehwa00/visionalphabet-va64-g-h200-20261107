"""Controller-free source congruence shared across all fourteen scan blocks."""

import math
from types import MethodType

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from alphabet.packed_execution import weighted_s2d_packed
from lorentz import LorentzWrite, generators, source_entries
from pure_relation import add_half_pole_parameters
from v60_transport import in_scan_order, scan_coefficients
from v63_transport import head_major
import v7_tile as native

RELREAD = "V7-All2x2-RelRead"
UNIFIED = "V7-All2x2-UnifiedRq"
VARIANTS = (RELREAD, UNIFIED)

LOG_CONTRACTION = math.log(.995)


def contraction_cap(axes):
    maximum = torch.maximum(axes[0][0].amax(-1), axes[1][0].amax(-1))
    return (LOG_CONTRACTION - maximum).clamp_min(0.)


def frame(direction, cap, mu_raw, lam):
    """Closed form of exp((cap*tanh(mu_raw) + i*lam) * H / 2)."""
    radius2 = direction.square().sum(-1)
    real, imag = .5 * cap * mu_raw.tanh(), .5 * lam
    real2, imag2 = real.square(), imag.square()
    norm2 = (real2 + imag2) * radius2
    small = norm2 < 1e-6
    radius = torch.where(small, 1., radius2).sqrt()
    x, y = real * radius, imag * radius
    ch, sh, co, si = x.cosh(), x.sinh(), y.cos(), y.sin()
    inverse = torch.where(small, 1., norm2).reciprocal()
    cr, ci = ch * co, sh * si
    sr = (sh * co * x + ch * si * y) * inverse
    si = (ch * si * x - sh * co * y) * inverse

    z2r, z2i = (real2 - imag2) * radius2, (2 * real * imag) * radius2
    z4r, z4i = z2r.square() - z2i.square(), 2 * z2r * z2i
    cr = torch.where(small, 1 + z2r / 2 + z4r / 24, cr)
    ci = torch.where(small, z2i / 2 + z4i / 24, ci)
    sr = torch.where(small, 1 + z2r / 6 + z4r / 120, sr)
    si = torch.where(small, z2i / 6 + z4i / 120, si)
    rr, ri = sr * real - si * imag, sr * imag + si * real

    hx, hy, hz = direction.unbind(-1)
    return torch.stack((
        torch.stack((cr + rr * hz, ci + ri * hz), -1),
        torch.stack((rr * hx + ri * hy, ri * hx - rr * hy), -1),
        torch.stack((rr * hx - ri * hy, ri * hx + rr * hy), -1),
        torch.stack((cr - rr * hz, ci - ri * hz), -1),
    ), -2)

def packed_axes(axes):
    poles, weights = scan_coefficients(axes)
    return torch.stack(tuple(torch.stack((torch.stack(p, -1), torch.stack(w, -1)), 1)
                             for p, w in zip(poles, weights, strict=True)), 1).contiguous()


def geometry(block, drive, raw, axes):
    gain, write_axis = 2 * raw[..., 0].float().sigmoid(), raw[..., 1:].float()
    centered, (_, _, _, rotated), query = source_entries(drive, gain, write_axis)
    direction = rotated * torch.rsqrt(1 + rotated.square().sum(-1, keepdim=True))
    matrix = head_major(frame(direction, contraction_cap(axes), block.mu_raw, block.lam))
    dtype = drive.dtype if drive.is_cuda else torch.float32
    write = head_major(torch.stack(in_scan_order(centered), -1).to(dtype))
    q = head_major(torch.stack(query, -1).to(dtype))
    return (write, q, matrix, packed_axes(axes)), direction


def scan_axes(block, coarse):
    scan = block if coarse else block.pole_scan
    return generators(scan, early=block.paired_poles, full_carrier=block.paired_poles)


def apply_law(block, drive, source, coarse):
    raw = block.write_adapter.encode(source).unflatten(-1, (block.mu_raw.numel(), 4))
    axes = scan_axes(block, coarse)
    args, _ = geometry(block, drive, raw, axes)
    paths = native.tile(*args, block.unified_query, coarse)
    # B,H,Y,X,path,lane,complex -> B,Y,X,lane,complex,H.
    collapsed = paths.mean(4).permute(0, 2, 3, 4, 5, 1).flatten(-3)
    return block.unified_projection(collapsed.to(drive.dtype))


def memory(block, drive, source, coarse):
    if drive.is_cuda and torch.is_grad_enabled():
        return checkpoint(apply_law, block, drive, source, coarse, use_reentrant=False,
                          preserve_rng_state=False)
    return apply_law(block, drive, source, coarse)


def same_resolution(block, source):
    drive = block.reader(source)
    return block.post_fusion.forward_residual_packed(source, memory(block, drive, source, False))


def transition(block, source, *, emit_descriptor):
    drive = block.pole_input_projection(source)
    injected = memory(block, drive, source, True)
    carry = weighted_s2d_packed(source, block.augmented.carry_weight)
    return block.augmented(injected, carry_real=carry, memory_planar=False), drive.new_empty(0)


def blocks(model):
    from architecture import early_blocks, late_blocks

    early = early_blocks(model)
    late = tuple(late_blocks(model))
    return (*early[:4], *((label, block, False, 32) for label, block in late[:7]),
            early[4], *((label, block, False, 32) for label, block in late[7:]))


def install(model, unified):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        for label, block, coarse, _ in blocks(model):
            reader = block.pole_input_projection if coarse else block.reader
            heads = reader.output_modes // 2
            block.write_adapter = LorentzWrite(reader.input_channels, heads)
            block.unified_query = unified
            block.mu_raw = nn.Parameter(torch.zeros(heads))
            block.lam = nn.Parameter(torch.zeros(heads))
            scan = block if coarse else block.pole_scan
            scan.transport_min_sigma = .010026
            block.paired_poles = not label.startswith(("S3.", "S4."))
            if block.paired_poles:
                add_half_pole_parameters(scan)
                del scan.pair_dephase_raw_h, scan.pair_dephase_raw_v
            if coarse:
                block.quadrant_path_mode_combiner = nn.Identity()
                width = 2 * block.augmented.input_modes
                forward = transition
            else:
                block.path_collapse = nn.Identity()
                block.memory_projection = None
                width = block.post_fusion.width
                forward = same_resolution
            block.unified_projection = nn.Linear(8 * heads, width, bias=False)
            block._forward_packed = MethodType(forward, block)
