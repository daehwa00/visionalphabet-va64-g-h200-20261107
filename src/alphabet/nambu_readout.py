"""Single Nambu equation with the archived late channel and pole mixers."""
import math

import torch
from torch import nn

from alphabet.bdg_nambu_readout import _normal, _pack, _sum_direction_terms
from .nosoftnorm import NoSoftNormReadout
from . import nambu_cuda


def coefficients(real, imag):
    """Use the radius of the complex raw parameter as beta_raw."""
    radius2 = real.square() + imag.square()
    small = radius2 == 0
    safe_radius = torch.where(small, 1., radius2).sqrt()
    beta = .7 * safe_radius.tanh()
    c = torch.where(small, 1. + .245 * radius2, beta.cosh())
    s = torch.where(small, .7 + (.7**3/6 - .7/3)*radius2, beta.sinh()/safe_radius)
    return c, real*s, imag*s


def channel_mix(source, channel, grouped):
    if grouped:
        source = source.movedim(0, -1).reshape(*source.shape[1:-2], 4, 256)
    if not channel:
        return source.chunk(2, -1)
    fields = source.reshape(-1, 2, 32, 4).permute(2, 0, 1, 3).flatten(-2)
    re, im = channel
    weight = torch.cat((torch.cat((re, -im), -1), torch.cat((im, re), -1)), -2)
    mixed = fields + torch.bmm(fields, weight)
    return mixed.unflatten(-1, (2, 4)).permute(1, 2, 0, 3).reshape(source.shape).chunk(2, -1)


def components(source, channel, obs, anti, vacuum, squeeze, eps, grouped):
    """Expose FP32 component terms for the CPU audit and fallback."""
    u, v = channel_mix(source, channel, grouped)
    c, sr, si = squeeze
    x, y = (c+sr)*u+si*v, si*u+(c-sr)*v
    ar, ai, ore, oim = obs
    br, bi = anti
    lr, li = _sum_direction_terms(u, v, ar, ai, conjugate=False)
    rr, ri = _sum_direction_terms(u, -v, br, bi, conjugate=False)
    lr, li = lr+rr, li+ri

    groups = 4 if channel else 1
    power = (x.square()+y.square()).unflatten(-1, (-1, groups)).mean((-3, -2))
    valid = power + eps > 0
    inv = torch.where(valid, torch.where(valid, power+eps, 1.).rsqrt(), 0.).unsqueeze(-2)
    qr, qi = [(q.unflatten(-1, (-1, groups))*inv).flatten(-2)
              for q in _normal(x, y, ore, oim)]
    return (u,v), (x,y), power, (lr,li), (qr,qi)


def apply(layer, source, grouped=False):
    modes = layer.vacuum_re.numel()
    if grouped:
        if modes != 128 or source.ndim < 4 or source.shape[0] != 4 or source.shape[-2:] != (4,64):
            raise ValueError("expected four channel groups of packed 32-pole fields")
    elif source.ndim < 2 or source.shape[-2:] != (4,2*modes):
        raise ValueError("expected four paths with packed real and imaginary modes")
    with torch.autocast(source.device.type, enabled=False):
        obs = layer.observable_parameters()
        anti = layer.conj_anchor_re, layer.conj_anchor_im
        vacuum = layer.vacuum_re, layer.vacuum_im
        squeeze = coefficients(layer.bogoliubov_re, layer.bogoliubov_im)
        eps = layer.channel_rms_epsilon
        channel = (layer.channel_delta_re, layer.channel_delta_im) if hasattr(layer, "channel_delta_re") else ()
        if (source.is_cuda and source.is_contiguous() and source.dtype in nambu_cuda.TYPES
                and vacuum[0].dtype == torch.float32 and modes in (32, 64, 128)
                and 0 < source.numel() < 2**31):
            if channel:
                # The archived packer places complete arrays in channel-major lane order.
                layout = _pack(channel, obs, (), (), False)
                def lanes(p):
                    return p.reshape(-1, 32, 4).transpose(-1, -2).flatten(1)
                weights = torch.cat((layout[:16], *(lanes(p) for p in (*anti,*vacuum)),
                                     layout[16:], *(lanes(p) for p in squeeze)))
                return nambu_cuda.late(source, weights, modes, eps, grouped)
            weights = torch.cat((*obs[:2], *anti, *(p[None] for p in vacuum),
                                 *(p.flatten(1).T for p in obs[2:]), *squeeze))
            return nambu_cuda.early(source, weights, modes, eps, grouped)
        _, _, _, (lr,li), (qr,qi) = components(
            source.to(vacuum[0].dtype), channel, obs, anti, vacuum, squeeze, eps, grouped)
        return torch.cat(((lr+vacuum[0])+qr, (li+vacuum[1])+qi), -1)


class EarlyBogoliubovNambuReadout(nn.Module):
    ordered_pole_gradients = True
    mode = "rms"
    channel_rms_epsilon = 1e-6
    requires_full_product_cells = False
    collapses_product_paths = True

    def __init__(self, modes, generator):
        super().__init__()
        self.vacuum_re = nn.Parameter(torch.zeros(modes))
        self.vacuum_im = nn.Parameter(torch.zeros_like(self.vacuum_re))
        self.anchor_re = nn.Parameter(torch.full((4,modes), .25))
        self.anchor_im = nn.Parameter(torch.zeros_like(self.anchor_re))
        self.conj_anchor_re = nn.Parameter(torch.zeros_like(self.anchor_re))
        self.conj_anchor_im = nn.Parameter(torch.zeros_like(self.anchor_re))
        self.bogoliubov_re = nn.Parameter(torch.zeros_like(self.anchor_re))
        self.bogoliubov_im = nn.Parameter(torch.zeros_like(self.anchor_re))
        signs = torch.randint(2,(modes,32),generator=generator)*2-1
        self.obs_dir = nn.Parameter(signs.float()/math.sqrt(32))
        self.obs_rho_raw = nn.Parameter(torch.zeros(modes,1))

    def reconstructed(self):
        scale = self.obs_rho_raw.tanh()/(self.obs_dir.norm(dim=-1,keepdim=True)+1e-6)
        re, im = (self.obs_dir * scale).reshape(-1,2,4,4).unbind(1)
        return re, im

    def observable_parameters(self):
        return self.anchor_re, self.anchor_im, *self.reconstructed()

    def scan(self, px, py, drive, *, coarse=False, gain_normalization, memory_policy):
        return self.scan_packed(px, py, drive, coarse=coarse, gain_normalization=gain_normalization,
                                memory_policy=memory_policy).chunk(2, -1)

    def scan_packed(self, px, py, drive, *, coarse=False, gain_normalization, memory_policy):
        from .early_nambu_scan import scan, supported
        from .product_scan_contracts import gain_kind
        from .product_scan_pipeline import product_scan_anchored_packed, run_product_scan_pipeline_packed

        if not supported(drive, (*px, *py), coarse=coarse):
            options = dict(gain_normalization=gain_normalization, memory_policy=memory_policy,
                           ordered_pole_gradients=True)
            if coarse:
                fields, _ = run_product_scan_pipeline_packed(
                    px, py, drive, epilogue="coarse", emit_descriptor=False, **options
                )
                return self(fields)
            fields, _ = product_scan_anchored_packed(px, py, drive, **options)
            return self(fields).to(drive.dtype)

        ar, ai, ore, oim = self.observable_parameters()
        # Coarse memory groups quadrants in a different order from full-grid scan fields.
        indices = [0, 2, 1, 3] if coarse else [0, 1, 2, 3]
        c, sr, si = coefficients(self.bogoliubov_re, self.bogoliubov_im)
        extra = torch.cat((self.conj_anchor_re[indices], self.conj_anchor_im[indices],
                           self.vacuum_re[None], self.vacuum_im[None],
                           c[indices], sr[indices], si[indices]))
        weights = [ar[indices], ai[indices], ore[:, indices][:, :, indices],
                   oim[:, indices][:, :, indices], extra]
        # The two trained linear anchors act on the original directional fields.
        # The quadratic observable alone uses the squeezed fields.
        out, _ = scan([*px, *py, drive], weights, gain_kind(gain_normalization),
                      self.channel_rms_epsilon, coarse, True, memory_policy == "retain", False)
        return out if coarse else out.to(drive.dtype)

    def forward(self, source):
        return apply(self, source.contiguous())

    def forward_packed(self, real, imag):
        return self(torch.cat((real,imag),-1)).unsqueeze(-2).to(real.dtype).chunk(2,-1)


class LateBogoliubovNambuReadout(NoSoftNormReadout):
    def extend(self):
        self.vacuum_re = nn.Parameter(self.anchor_re.new_zeros(128))
        self.vacuum_im = nn.Parameter(torch.zeros_like(self.vacuum_re))
        self.conj_anchor_re = nn.Parameter(torch.zeros_like(self.anchor_re))
        self.conj_anchor_im = nn.Parameter(torch.zeros_like(self.anchor_im))

    def from_pole_mixed(self, states, *, grouped=False):
        return apply(self, states.contiguous(), grouped)
