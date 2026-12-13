import math
import torch
from torch import nn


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
        signs = torch.randint(2,(modes,32),generator=generator)*2-1
        self.obs_dir = nn.Parameter(signs.float()/math.sqrt(32))
        self.obs_rho_raw = nn.Parameter(torch.zeros(modes,1))

    def reconstructed(self):
        scale = self.obs_rho_raw.tanh()/(self.obs_dir.norm(dim=-1,keepdim=True)+1e-6)
        re, im = (self.obs_dir * scale).reshape(-1,2,4,4).unbind(1)
        return re, im

    def observable_parameters(self):
        return self.anchor_re, self.anchor_im, *self.reconstructed()
