"""R5-CD direction–magnitude readout with an RMS-only denominator."""
import torch

from alphabet.bdg_nambu_readout import _normal, _pack, _sum_direction_terms, bogoliubov_coefficients
from torch import nn
from .bdg_nambu_readout import BdGNambuReadout
from .r7cd_nosoftnorm_cuda import readout, supports


def frobenius(real, imag):
    return (real.square() + imag.square()).sum(dim=(-2, -1), keepdim=True).sqrt()


class DirectionMagnitudeReadout(BdGNambuReadout):
    epsilon_o = 1e-6

    def __init__(self, *args, direction_rng, **kwargs):
        super().__init__(*args, use_bdg=False, bogoliubov_squeezing=True, bogoliubov_beta_max=0.7, **kwargs)
        shape = self.observable_re.shape
        del self.observable_re, self.observable_im
        real, imag = torch.randn((2, *shape), generator=direction_rng).unbind(0)
        norm = frobenius(real, imag)
        self.obs_dir_re = nn.Parameter(real / norm)
        self.obs_dir_im = nn.Parameter(imag / norm)
        self.obs_rho_raw = nn.Parameter(torch.zeros(shape[0]))

    def reconstructed(self, epsilon=None):
        if epsilon is None:
            epsilon = self.epsilon_o
        real, imag = self.obs_dir_re, self.obs_dir_im
        scale = self.obs_rho_raw.tanh()[:, None, None] / (frobenius(real, imag) + epsilon)
        return scale * real, scale * imag

    def observable_parameters(self):
        return self.anchor_re, self.anchor_im, *self.reconstructed()



def reference(source, channel, observable, squeeze, epsilon, grouped=False):
    if grouped:
        source = source.movedim(0, -1).reshape(*source.shape[1:-2], 4, 256)
    dtype = torch.float64 if source.dtype == torch.float64 else torch.float32
    fields = source.to(dtype).reshape(-1, 2, 32, 4).permute(2, 0, 1, 3).flatten(-2)
    re, im = (p.to(dtype) for p in channel)
    weight = torch.cat((torch.cat((re, -im), -1), torch.cat((im, re), -1)), -2)
    mixed = fields + torch.bmm(fields, weight)
    u, v = mixed.unflatten(-1, (2, 4)).permute(1, 2, 0, 3).reshape(source.shape).chunk(2, -1)
    c, sr, si = squeeze
    u, v = (c + sr) * u + si * v, si * u + (c - sr) * v

    power = (u.square() + v.square()).unflatten(-1, (32, 4)).mean((-3, -2))
    nonzero = power > 0
    inv = torch.where(nonzero, torch.where(nonzero, power + epsilon, 1.).rsqrt(), 0.)
    ar, ai, ore, oim = (p.to(dtype) for p in observable)
    lr, li = _sum_direction_terms(u, v, ar, ai, conjugate=False)
    qr, qi = ((q.unflatten(-1, (32, 4)) * inv.unsqueeze(-2)).flatten(-2)
              for q in _normal(u, v, ore, oim))
    return torch.cat((lr + qr, li + qi), -1)


class NoSoftNormReadout(DirectionMagnitudeReadout):
    norm_mode = "rms"
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.norm_mode = "rms"

    def from_pole_mixed(self, states, *, grouped=False):
        with torch.autocast(states.device.type, enabled=False):
            channel = self.channel_delta_re, self.channel_delta_im
            observable = self.observable_parameters()
            squeeze = bogoliubov_coefficients(self.bogoliubov_re, self.bogoliubov_im,
                                              self.bogoliubov_beta_max)
            epsilon = self.channel_rms_epsilon
            if self.backend == "cuda" and supports(states, (*channel, *observable, *squeeze)):
                return readout(states, _pack(channel, observable, (), squeeze, False), epsilon, grouped)
            return reference(states, channel, observable, squeeze, epsilon, grouped)
