"""Native 40-row polynomial observation and pole mixing."""

import torch
from torch import nn
from .softball_lindblad_unified import UnifiedObservable
from .bdg_nambu_readout_fast import readout
from .va_lite_layout import pack
from va_v12_fast_pole import FastPoleMix


def frobenius(real, imag):
    return (real.square() + imag.square()).sum(dim=(-2, -1), keepdim=True).sqrt()


class LiteReadout(UnifiedObservable):
    epsilon_o = 1e-6

    def __init__(self, *args, direction_rng, **kwargs):
        super().__init__(*args, **kwargs)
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
        scale = self.obs_rho_raw.tanh()[:, None, None] / (
            frobenius(real, imag) + epsilon
        )
        return scale * real, scale * imag

    def observable_parameters(self):
        return self.anchor_re, self.anchor_im, *self.reconstructed()

    def collapse_grouped(self, paths):
        with torch.autocast("cuda", enabled=False):
            tile = self._mixer_tile(paths.numel() // 256, paths.device)
            states = FastPoleMix.apply(paths, self._mixer_weight(), tile, False)
            params = self.observable_parameters()
            if hasattr(self, "health_probe"):
                self.health_probe(states, params)
            return readout(
                states,
                pack(*params),
                1e-6,
                False,
                True,
                "polynomial_native" if states.dtype == torch.bfloat16 else "polynomial",
            )
