"""Add residual observables at the output of the certified grouped scan."""

import torch
from alphabet.va_v103_context import normalize_for_convolution
from torch import nn
from torch.nn import functional as F


def identity_depthwise(layer):
    with torch.no_grad():
        layer.weight.zero_()
        layer.weight[:, 0, 1, 1] = 1


def zero_projection(layer):
    with torch.no_grad():
        layer.weight.zero_()
        if layer.bias is not None:
            layer.bias.zero_()


class ContextEncoder(nn.Module):
    def __init__(self, width, hidden, output):
        super().__init__()
        self.width = width
        self.dwconv = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.down = nn.Linear(width, hidden)
        self.up = nn.Linear(hidden, output)
        identity_depthwise(self.dwconv)
        zero_projection(self.up)

    def encode_native(self, source):
        normalized = normalize_for_convolution(source, self.width)
        return self.from_normalized(normalized)

    def from_normalized(self, normalized):
        context = self.dwconv(normalized.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.up(F.silu(self.down(context)))

    def encode(self, source):
        return self.encode_native(source).float()
