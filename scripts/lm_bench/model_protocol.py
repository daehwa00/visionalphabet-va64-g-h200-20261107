"""Contract shared by benchmark language models.

Labels align with logits and use -100 for ignored positions. The runner
constructs next-token labels explicitly. A labeled forward may return
only the supervised logits, packed in row-major order. An unlabeled
forward returns [batch, length, vocab] logits and None. Loss is the
mean cross-entropy over supervised positions. step consumes one [batch, 1] token
and returns [batch, 1, vocab] logits and an opaque inference state.
"""
from dataclasses import dataclass
from typing import Any, Protocol

from torch import Tensor


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 50304
    dim: int = 768
    layers: int = 12
    heads: int = 12
    hidden_dim: int = 2048


class LMModel(Protocol):
    def count_parameters(self) -> int: ...

    def forward(self, input_ids: Tensor, labels: Tensor | None = None
                ) -> tuple[Tensor, Tensor | None]: ...

    def step(self, input_ids: Tensor, state: Any = None) -> tuple[Tensor, Any]: ...
