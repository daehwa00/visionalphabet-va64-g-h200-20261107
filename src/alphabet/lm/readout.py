"""Token-local unitary channel mixing and coherent pole observation."""

import torch
from torch import nn

from alphabet.bdg_nambu_readout import bogoliubov_coefficients

from .scan import load_cuda_scan


class UnitaryChannelReadout(nn.Module):
    def __init__(self, heads, channels, poles, squeezing=True, epsilon=1e-6):
        super().__init__()
        self.groups = heads * channels // 4
        self.channels = heads * channels
        self.poles = poles
        self.epsilon = epsilon
        self.beta_max = 0.7
        self.channel_cayley_raw = nn.Parameter(torch.zeros(self.groups, 16))
        row, col = torch.triu_indices(4, 4, offset=1)
        basis = torch.zeros(16, 4, 4, 2)
        idx = torch.arange(6)
        basis[4 + idx, row, col, 0] = 1
        basis[4 + idx, col, row, 0] = -1
        basis[10 + idx, row, col, 1] = 1
        basis[10 + idx, col, row, 1] = 1
        diag = torch.arange(4)
        basis[diag, diag, diag, 1] = 1
        self.register_buffer("skew_basis", basis.flatten(1), persistent=False)

        shape = (poles, self.channels)
        self.anchor_re = nn.Parameter(torch.full(shape, 1 / poles))
        self.anchor_im = nn.Parameter(torch.zeros(shape))
        direction = torch.randn(2, self.channels, poles, poles)
        direction = direction / direction.square().sum(dim=(0, 2, 3), keepdim=True).sqrt()
        self.obs_dir_re = nn.Parameter(direction[0])
        self.obs_dir_im = nn.Parameter(direction[1])
        self.obs_rho_raw = nn.Parameter(torch.zeros(self.channels))
        if squeezing:
            self.bogoliubov_re = nn.Parameter(torch.zeros(shape))
            self.bogoliubov_im = nn.Parameter(torch.zeros(shape))
        else:
            self.register_parameter("bogoliubov_re", None)
            self.register_parameter("bogoliubov_im", None)

    def channel_skew(self):
        raw = self.channel_cayley_raw
        re, im = (raw @ self.skew_basis).reshape(-1, 4, 4, 2).unbind(-1)
        return torch.cat((torch.cat((re, -im), -1), torch.cat((im, re), -1)), -2)

    def channel_weights(self):
        skew = self.channel_skew()
        identity = torch.eye(8, dtype=skew.dtype, device=skew.device)
        delta, _ = torch.linalg.solve_ex(identity + skew, -2 * skew, check_errors=False)
        return delta[:, :4, :4], delta[:, 4:, :4]

    def observable_parameters(self):
        real, imag = self.obs_dir_re, self.obs_dir_im
        norm = torch.linalg.vector_norm(torch.stack((real, imag), -1), dim=(-3, -2, -1))
        denominator = norm + 1e-6 if self.poles == 4 else torch.where(norm > 0, norm, 1.0)
        scale = self.obs_rho_raw.tanh() / denominator
        return (
            self.anchor_re,
            self.anchor_im,
            scale[:, None, None] * real,
            scale[:, None, None] * imag,
        )

    def squeeze_coefficients(self):
        if self.bogoliubov_re is None:
            return 1.0, 0.0, 0.0
        return bogoliubov_coefficients(self.bogoliubov_re, self.bogoliubov_im, self.beta_max)

    def pole_major_components(self, source):
        """Return the real and imaginary parts of the linear and quadratic readout."""
        with torch.autocast(source.device.type, enabled=False):
            source = source.to(self.channel_cayley_raw.dtype)
            re, im = self.channel_weights()
            delta = torch.cat((torch.cat((re, -im), -1), torch.cat((im, re), -1)), -2)
            fields = source.reshape(-1, 2, self.groups, 4).permute(2, 0, 1, 3).flatten(-2)
            mixed = fields + torch.bmm(fields, delta)
            u, v = (
                mixed.unflatten(-1, (2, 4)).permute(1, 2, 0, 3).reshape(source.shape).chunk(2, -1)
            )

            c, sr, si = self.squeeze_coefficients()
            u, v = (c + sr) * u + si * v, si * u + (c - sr) * v
            grouped_power = (u.square() + v.square()).unflatten(-1, (self.groups, 4))
            # Four-pole mode preserves the reference reduction over poles and groups.
            dims = (-3, -2) if self.poles == 4 else (-3, -1)
            power = grouped_power.mean(dims)
            positive = power > 0
            inv = torch.where(
                positive, torch.where(positive, power + self.epsilon, 1.0).rsqrt(), 0.0
            )
            ar, ai, ore, oim = self.observable_parameters()
            # The reference stores the anchor as the conjugate of its coefficient.
            lr, li = (ar * u + ai * v).sum(-2), (ar * v - ai * u).sum(-2)
            u, v = u.transpose(-1, -2), v.transpose(-1, -2)
            transformed_re = torch.einsum("cab,...cb->...ca", ore, u) - torch.einsum(
                "cab,...cb->...ca", oim, v
            )
            transformed_im = torch.einsum("cab,...cb->...ca", ore, v) + torch.einsum(
                "cab,...cb->...ca", oim, u
            )
            qr = (u * transformed_re + v * transformed_im).sum(-1)
            qi = (u * transformed_im - v * transformed_re).sum(-1)
            inv = inv.unsqueeze(-2 if self.poles == 4 else -1)
            qr = (qr.unflatten(-1, (self.groups, 4)) * inv).flatten(-2)
            qi = (qi.unflatten(-1, (self.groups, 4)) * inv).flatten(-2)
            return lr, li, qr, qi

    def from_pole_major(self, source):
        """Read (batch, time, poles, all real channels followed by all imaginary channels)."""
        lr, li, qr, qi = self.pole_major_components(source)
        return torch.cat((lr + qr, li + qi), -1)

    def _cuda_readout(self, state):
        if not torch.compiler.is_compiling():
            load_cuda_scan()
        with torch.autocast(state.device.type, enabled=False):
            cr, ci = self.channel_weights()
            ar, ai, ore, oim = self.observable_parameters()
            c, sr, si = self.squeeze_coefficients()
            if self.bogoliubov_re is None:
                c, sr, si = torch.ones_like(ar), torch.zeros_like(ar), torch.zeros_like(ar)
            channel = torch.stack((cr, ci), -1).contiguous()
            local = torch.stack((c, sr, si, ar, ai), -1).transpose(0, 1).contiguous()
            obs = torch.stack((ore, oim), -1).contiguous()
            return torch.ops.alphabet_lm.readout(state.contiguous(), channel, local, obs, self.epsilon)

    def forward(self, state):
        if (self.poles == 8 and state.is_cuda and state.dtype == torch.float32 and state.shape[1] > 0):
            return self._cuda_readout(state)
        poles = state.transpose(-4, -3).flatten(-3, -2)
        return self.from_pole_major(torch.cat(poles.unbind(-1), dim=-1))
