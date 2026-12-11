"""ALPHABET-LM v3.1 causal prefill and single-token decode."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .evolution import HALF_LIVES, LaplaceEvolution, factorized_modal_write
from .readout import UnitaryChannelReadout
from .scan import load_cuda_scan


@dataclass(frozen=True)
class AlphabetLMConfig:
    vocab_size: int = 50304
    dim: int = 768
    layers: int = 12
    heads: int = 32
    poles: int = 8
    ffn_hidden: int = 2048
    use_causal_conv: bool = True
    bogoliubov_squeezing: bool = True
    delta_min: float = 1e-4
    delta_max: float = 4.0
    theta_max: float = math.pi
    theta_bottleneck: int | None = None
    gradient_checkpointing: bool = True
    modal_rank: int | None = None

    def __post_init__(self):
        if self.heads < 1 or self.dim % (8 * self.heads):
            raise ValueError("Each head must contain a positive multiple of four complex channels")
        if not 0 < self.poles <= len(HALF_LIVES):
            raise ValueError("Expected one to eight poles")
        if not 0 < self.delta_min < 1 < self.delta_max < math.inf:
            raise ValueError("Delta bounds must be finite, positive, and straddle the initial delta of 1")
        if not math.pi / 3 < self.theta_max <= math.pi:
            raise ValueError("Expected pi/3 < theta_max <= pi")
        if self.theta_bottleneck is not None and self.theta_bottleneck < 1:
            raise ValueError("Expected a positive control bottleneck")
        if self.modal_rank is None:
            object.__setattr__(self, "modal_rank", min(64, max(16, self.dim // 12)))
        elif self.modal_rank < 1:
            raise ValueError("Expected a positive modal rank")

    @property
    def complex_channels(self):
        return self.dim // (2 * self.heads)

    @classmethod
    def iso_125m(cls, **kwargs):
        return cls(**{"ffn_hidden": 2224, **kwargs})


@dataclass
class AlphabetLMState:
    recurrent: Tensor
    conv_history: Tensor | None


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class AlphabetLMBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.norm = nn.RMSNorm(config.dim, eps=1e-6)
        if config.use_causal_conv:
            self.conv = nn.Conv1d(config.dim, config.dim, 3, groups=config.dim, bias=False)
        else:
            self.conv = None
        self.W_u = nn.Linear(config.dim, config.dim, bias=False)
        self.W_shared = nn.Linear(config.dim, 2 * config.modal_rank, bias=False)
        modal_features = config.heads * config.poles * config.complex_channels
        self.A_re = nn.Parameter(torch.zeros(modal_features, config.modal_rank))
        self.A_im = nn.Parameter(torch.zeros_like(self.A_re))
        self.evolution = LaplaceEvolution(
            config.dim, config.heads, config.poles,
            config.theta_bottleneck or max(32, config.dim // 6), config.theta_max,
            config.delta_min, config.delta_max,
        )
        self.readout = UnitaryChannelReadout(
            config.heads,
            config.complex_channels,
            config.poles,
            config.bogoliubov_squeezing,
        )
        self.W_o = nn.Linear(config.dim, config.dim, bias=False)
        self.ffn_norm = nn.RMSNorm(config.dim, eps=1e-6)
        self.ffn = SwiGLU(config.dim, config.ffn_hidden)

    def _project_evolution(self, h):
        dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
        u_base = self.W_u(h).to(dtype).unflatten(
            -1, (self.config.heads, self.config.complex_channels, 2)
        )
        r = self.W_shared(h)
        write = factorized_modal_write(u_base, r, self.A_re, self.A_im, self.config.poles)
        with torch.autocast(h.device.type, enabled=False):
            delta, theta = self.evolution.select_controls(h.to(dtype))
        return write, delta, theta

    def _build_transition(self, h):
        return self.evolution(*self._project_evolution(h))

    def _causal_context(self, x, history=None):
        h = self.norm(x)
        if self.conv is None:
            return h, None
        if history is None:
            history = h.new_zeros((h.shape[0], 2, h.shape[-1]))
        padded = torch.cat((history, h), dim=1)
        weight = self.conv.weight[:, 0]
        context = padded[:, :-2] * weight[:, 0] + padded[:, 1:-1] * weight[:, 1] + h * weight[:, 2]
        return h + context, padded[:, -2:].clone(memory_format=torch.contiguous_format)

    def _residual(self, x, states):
        x = x + self.W_o(self.readout(states))
        return x + self.ffn(self.ffn_norm(x))

    def forward(self, x, *, return_state=False):
        h, history = self._causal_context(x)
        states = self.evolution.scan(*self._project_evolution(h))
        output = self._residual(x, states)
        if return_state:
            return output, AlphabetLMState(states[:, -1].clone(), history)
        return output

    def step(self, x, cache=None):
        history = None if cache is None else cache.conv_history
        h, history = self._causal_context(x, history)
        matrix, drive = self._build_transition(h)
        if cache is not None:
            sr, si = cache.recurrent[:, None, ..., None, :].unbind(-1)
            # Keep state evolution in FP32 even under BF16 autocast.
            drive = torch.addcmul(matrix[..., 0] * sr, matrix[..., 1], si) + drive
        return self._residual(x, drive), AlphabetLMState(drive[:, 0], history)


class AlphabetLM(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = AlphabetLMConfig() if config is None else config
        c = self.config
        self.embedding = nn.Embedding(c.vocab_size, c.dim)
        self.blocks = nn.ModuleList(AlphabetLMBlock(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.dim, eps=1e-6)
        self.apply(self._initialize)
        residual_std = 0.02 / math.sqrt(2 * max(1, c.layers))
        for block in self.blocks:
            block.evolution.reset_controls()
            # Long poles integrate the drive over many tokens, so start the
            # recurrent residual with a smaller write projection.
            nn.init.normal_(block.W_u.weight, std=0.002)
            nn.init.normal_(block.W_o.weight, std=residual_std)
            nn.init.normal_(block.ffn.down.weight, std=residual_std)

    @staticmethod
    def _initialize(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def prepare_cuda(self):
        load_cuda_scan()
        return self

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters())

    def lm_head(self, x):
        return F.linear(self.norm(x), self.embedding.weight)

    def forward(self, tokens, *, return_state=False):
        x = self.embedding(tokens)
        caches = []
        for block in self.blocks:
            if return_state:
                x, cache = block(x, return_state=True)
                caches.append(cache)
            elif self.training and self.config.gradient_checkpointing and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        logits = self.lm_head(x)
        return (logits, tuple(caches)) if return_state else logits

    def step(self, tokens, state_cache=None):
        if tokens.ndim == 1:
            tokens = tokens[:, None]
        if tokens.ndim != 2 or tokens.shape[1] != 1:
            raise ValueError("Expected one token per batch item")
        x = self.embedding(tokens)
        updated = []
        for i, block in enumerate(self.blocks):
            cache = None if state_cache is None else state_cache[i]
            x, cache = block.step(x, cache)
            updated.append(cache)
        return self.lm_head(x)[:, 0], tuple(updated)


def llama_125m_parameter_count():
    d, layers, hidden, vocab = 768, 12, 2048, 50304
    return vocab * d + layers * (4 * d * d + 3 * d * hidden + 2 * d) + d
