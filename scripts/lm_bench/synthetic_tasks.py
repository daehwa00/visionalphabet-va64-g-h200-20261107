"""Seeded causal diagnostics. Return input IDs and position-aligned labels."""
import torch

SEED = 501
VOCAB = 8192


def make_batch(task, batch, length, variant, rng):
    if task == "state":
        increments = torch.randint(variant, (batch, length), generator=rng)
        return increments, increments.cumsum(dim=1).remainder(variant)

    # Special symbols and random distractors occupy disjoint token ranges.
    inputs = torch.randint(4096, VOCAB, (batch, length), generator=rng)
    labels = torch.full_like(inputs, -100)
    if task == "recall":
        target = torch.randint(3, 4096, (batch,), generator=rng)
        inputs[:, 0] = 1
        inputs[:, 1] = target
        inputs[:, -1] = 2
        labels[:, -1] = target
        return inputs, labels

    if task != "mqar":
        raise ValueError(f"unknown task {task}")
    pairs = variant
    keys = torch.stack([torch.randperm(2045, generator=rng)[:pairs] + 3
                        for _ in range(batch)])
    values = torch.randint(2048, 4096, (batch, pairs), generator=rng)
    order = torch.rand(batch, pairs, generator=rng).argsort(dim=-1)
    inputs[:, :2*pairs:2] = keys
    inputs[:, 1:2*pairs:2] = values
    inputs[:, -2*pairs::2] = 2
    inputs[:, -2*pairs+1::2] = keys.gather(1, order)
    labels[:, -2*pairs+1::2] = values.gather(1, order)
    return inputs, labels
