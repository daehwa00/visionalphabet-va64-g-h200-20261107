"""Shared H200 comparison presets and the winning-model configuration contract."""

from dataclasses import asdict, fields, replace
import json
from pathlib import Path

import torch

from alphabet.lm import AlphabetLM, AlphabetLMConfig
from scripts.lm_bench.llama_baseline import LlamaBaseline
from scripts.lm_bench.model_protocol import ModelConfig

MODELS = ("alphabet_lm", "llama")
PRESETS = {
    "125m": (768, 12, 32, 12, 2528, 2048),
    "350m": (1024, 24, 32, 16, 3328, 2720),
}


def build(name, preset, candidate, *, smoke=False):
    if smoke:
        dim, layers, native_heads, llama_heads, native_hidden, llama_hidden = 32, 12, 2, 2, 64, 64
    else:
        dim, layers, native_heads, llama_heads, native_hidden, llama_hidden = PRESETS[preset]
    vocab = 64 if smoke else 50304
    if name == "llama":
        model = LlamaBaseline(ModelConfig(vocab, dim, layers, llama_heads, llama_hidden))
    elif name == "alphabet_lm":
        config = AlphabetLMConfig(vocab_size=vocab, dim=dim, layers=layers, heads=native_heads,
                                  poles=2 if smoke else 8, ffn_hidden=native_hidden,
                                  gradient_checkpointing=False)
        if candidate is not None:
            options = candidate.get("alphabet_config", {}).copy()
            allowed = set(field.name for field in fields(config)) - {"vocab_size", "gradient_checkpointing"}
            if options.keys() - allowed:
                raise ValueError(f"Unknown or locked candidate fields: {options.keys()-allowed}")
            if smoke:
                for field in ("dim", "layers", "heads", "ffn_hidden"):
                    options.pop(field, None)
            config = replace(config, **options)
            if config.layers != layers:
                raise ValueError("The candidate layer count must match the comparison preset")
        model = AlphabetLM(config)
    else:
        raise ValueError(f"Unknown model {name}")
    return model, asdict(model.config)


def load_manifest(path, size):
    content = json.loads(Path(path).read_text())
    if set(content) - {"candidate_id", "size", "alphabet_config"}:
        raise ValueError("Unknown candidate manifest fields")
    if not isinstance(content["candidate_id"], str) or not content["candidate_id"].strip():
        raise ValueError("Candidate ID is required")
    if content["size"] != size:
        raise ValueError("Candidate manifest and comparison size disagree")
    if not isinstance(content.get("alphabet_config", {}), dict):
        raise ValueError("Alphabet configuration must contain keyword arguments")
    return content


def parameter_counts(size, candidate=None):
    counts = {}
    for name in MODELS:
        with torch.device("meta"):
            model, _ = build(name,size,candidate)
        counts[name] = sum(p.numel() for p in model.parameters())
    return counts


def optimizer(model):
    matrix, exempt = [], []
    for name, parameter in model.named_parameters():
        no_decay = parameter.ndim < 2 or any(term in name for term in ("embedding.", ".evolution.", "norm."))
        (exempt if no_decay else matrix).append(parameter)
    groups = [{"params": matrix, "weight_decay": 0.1}, {"params": exempt, "weight_decay": 0.0}]
    links = [id(p) for group in groups for p in group["params"]]
    if len(links) != len(set(links)) or set(links) != {id(p) for p in model.parameters()}:
        raise RuntimeError("Optimizer parameter coverage mismatch")
    return torch.optim.AdamW(groups, lr=6e-4, betas=(0.9, 0.95),
                             fused=next(model.parameters()).is_cuda)


def logits(model, tokens):
    result = model(tokens)
    return result[0] if isinstance(result, tuple) else result
