"""Bias-free Llama baseline with tied embeddings and cached decoding."""
import torch
from torch import nn
from torch.nn import functional as F

from .model_protocol import ModelConfig


def apply_rope(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim, hidden = config.dim, config.hidden_dim
        self.heads = config.heads
        self.attn_norm = nn.RMSNorm(dim, eps=1e-5)
        self.ffn_norm = nn.RMSNorm(dim, eps=1e-5)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x, cos, sin, cache=None):
        batch, length, dim = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).view(
            batch, length, 3, self.heads, dim // self.heads
        ).permute(2, 0, 3, 1, 4).unbind()
        q = apply_rope(q, cos.to(q.dtype), sin.to(q.dtype))
        k = apply_rope(k, cos.to(k.dtype), sin.to(k.dtype))
        if cache is not None:
            k = torch.cat((cache[0], k), dim=-2)
            v = torch.cat((cache[1], v), dim=-2)
        update = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.out(update.transpose(1, 2).reshape(batch, length, dim))
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up), (k, v)


class LlamaBaseline(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        if config.dim % (2 * config.heads):
            raise ValueError("RoPE requires an even head dimension")
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.dim, eps=1e-5)
        self.head = nn.Linear(config.dim, config.vocab_size, bias=False)
        self.head.weight = self.embedding.weight
        head_dim = config.dim // config.heads
        self.register_buffer("inv_freq", 10000 ** (-torch.arange(0, head_dim, 2) / head_dim),
                             persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)) and module is not self.head:
                nn.init.normal_(module.weight, std=0.02)

    def count_parameters(self):
        return sum(param.numel() for param in self.parameters())

    def _encode(self, input_ids, offset=0, cache=None):
        angles = torch.outer(torch.arange(offset, offset + input_ids.size(1),
                                          device=input_ids.device).float(), self.inv_freq)
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos(), angles.sin()
        x = self.embedding(input_ids)
        next_cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, cos, sin, None if cache is None else cache[i])
            next_cache.append(kv)
        return self.norm(x).to(x.dtype), next_cache

    def forward(self, input_ids, labels=None):
        hidden, _ = self._encode(input_ids)
        if labels is None:
            return self.head(hidden), None
        # Project only supervised positions, in row-major order.
        mask = labels.ne(-100)
        logits = self.head(hidden[mask])
        return logits, F.cross_entropy(logits, labels[mask])

    @torch.no_grad()
    def step(self, input_ids, state=None):
        if input_ids.ndim != 2 or input_ids.size(1) != 1:
            raise ValueError("step expects [batch, 1] token IDs")
        offset = 0 if state is None else state[0][0].size(-2)
        hidden, cache = self._encode(input_ids, offset, state)
        return self.head(hidden), cache
