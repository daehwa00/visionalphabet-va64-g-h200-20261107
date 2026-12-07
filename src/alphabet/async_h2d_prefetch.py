"""Event-fenced staging for streaming training batches."""

# Batches are arbitrary nested records supplied by the iterator.
# ruff: noqa: ANN401
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable


def _map_tensors(batch: Any, fn: Callable[[Tensor], Tensor]) -> Any:
    if isinstance(batch, Tensor):
        return fn(batch)
    if isinstance(batch, dict):
        return {key: _map_tensors(value, fn) for key, value in batch.items()}
    if isinstance(batch, tuple):
        values = tuple(_map_tensors(value, fn) for value in batch)
        return type(batch)(*values) if hasattr(batch, "_fields") else values
    if isinstance(batch, list):
        return [_map_tensors(value, fn) for value in batch]
    return batch


def _move(src: Tensor, *, device: torch.device, channels_last: bool) -> Tensor:
    use_channels_last = channels_last and src.ndim == 4 and src.layout == torch.strided
    layout = torch.channels_last if use_channels_last else torch.preserve_format
    return src.to(device, non_blocking=True, memory_format=layout)


def _record(tensor: Tensor, *, stream: torch.cuda.Stream) -> Tensor:
    if tensor.device == stream.device:
        tensor.record_stream(stream)
    return tensor


@dataclass
class _Slot:
    ready: torch.cuda.Event = field(default_factory=torch.cuda.Event)
    consumed: torch.cuda.Event = field(default_factory=torch.cuda.Event)
    buffers: list[tuple[tuple[Any, ...], Tensor]] = field(default_factory=list)

    def enqueue(
        self, batch: Any, device: torch.device, stream: torch.cuda.Stream,
        done: torch.cuda.Event,
    ) -> Any:
        used = 0

        def stage(src: Tensor) -> Tensor:
            nonlocal used
            if src.device.type != "cpu" or src.layout != torch.strided or src.requires_grad:
                return src  # Transfer on the consumer stream, preserving dependencies.
            signature = (src.shape, src.dtype, src.stride())
            if used == len(self.buffers):
                self.buffers.append((signature, torch.empty_like(src, device=device)))
            elif self.buffers[used][0] != signature:
                self.buffers[used] = (signature, torch.empty_like(src, device=device))
            _, dst = self.buffers[used]
            used += 1
            return dst.copy_(src, non_blocking=True)

        with torch.cuda.stream(stream):
            stream.wait_event(self.consumed)
            staged = _map_tensors(batch, stage)
            done.record(stream)
        del self.buffers[used:]
        return staged

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        for _, buffer in self.buffers:
            buffer.record_stream(stream)


class _CudaStaging:
    def __init__(
        self, device: torch.device, slot_count: int, move: Callable[[Tensor], Tensor],
        prepare: Callable[[Any], Any] | None, *, prepare_on_yield: bool,
    ) -> None:
        self.device = device
        self.compute = torch.cuda.current_stream(device)
        self.copy = torch.cuda.Stream(device=device)
        self.aux = torch.cuda.Stream(device=device) if prepare is not None else None
        if self.aux is not None:
            self.aux.wait_stream(self.compute)
        self.host_refs: deque[tuple[torch.cuda.Event, Any]] = deque()
        self.host_limit = 2 * slot_count
        self.move = move
        self.prepare = prepare
        self.prepare_on_yield = prepare_on_yield

    def enqueue(self, slot: _Slot, batch: Any) -> tuple[Any, torch.cuda.Event]:
        # DMA owns its host references independently of destination slot reuse.
        while self.host_refs and self.host_refs[0][0].query():
            self.host_refs.popleft()
        if len(self.host_refs) >= self.host_limit:
            self.host_refs[0][0].synchronize()
            self.host_refs.popleft()
        dma_done = torch.cuda.Event()
        self.host_refs.append((dma_done, batch))
        staged = slot.enqueue(batch, self.device, self.copy, dma_done)
        if self.prepare is not None and not self.prepare_on_yield:
            return self._prepare(slot, staged, dma_done)
        return staged, dma_done

    def _prepare(
        self, slot: _Slot, batch: Any, dma_done: torch.cuda.Event,
    ) -> tuple[Any, torch.cuda.Event]:
        if self.prepare is None or self.aux is None:
            raise RuntimeError("Missing auxiliary CUDA transform")
        with torch.cuda.stream(self.aux):
            self.aux.wait_event(dma_done)
            slot.record_stream(self.aux)
            staged = self.prepare(_map_tensors(batch, self.move))
            slot.ready.record(self.aux)
        return staged, slot.ready

    def acquire(self, slot: _Slot, batch: Any, ready: torch.cuda.Event) -> Any:
        if self.prepare_on_yield:
            batch, ready = self._prepare(slot, batch, ready)
        with torch.cuda.stream(self.compute):
            self.compute.wait_event(ready)
            slot.record_stream(self.compute)
            fn = self.move if self.prepare is None else partial(_record, stream=self.compute)
            return _map_tensors(batch, fn)


def async_h2d_batches(
    batches: Iterable[Any], device: torch.device, *, channels_last: bool = False,
    slot_count: int = 2, prepare: Callable[[Any], Any] | None = None,
    prepare_on_yield: bool = False,
) -> Generator[Any]:
    """Yield batches on the current stream, borrowing the CUDA slots until the next iteration.

    Enqueue all consumers on the entry stream before requesting the next batch.
    Clone any borrowed tensors that need to survive beyond that iteration. Close
    the iterator when exiting early, including when the consumer raises.

    An optional transform runs on a separate stream. The source must supply
    CPU tensors when using it. Use prepare_on_yield to keep RNG calls ordered
    with the caller's training step while running the CUDA work concurrently.
    """
    if slot_count < 2:
        raise ValueError("async H2D needs at least two staging slots")
    if prepare_on_yield and prepare is None:
        raise ValueError("prepare_on_yield requires a transform")

    move = partial(_move, device=device, channels_last=channels_last)
    if device.type != "cuda":
        for batch in batches:
            staged = _map_tensors(batch, move)
            yield prepare(staged) if prepare is not None else staged
        return

    iterator = iter(batches)
    end = object()
    current = next(iterator, end)
    if current is end:
        return
    ring = _CudaStaging(device, slot_count, move, prepare, prepare_on_yield=prepare_on_yield)
    slots = tuple(_Slot() for _ in range(slot_count))
    try:
        index = 0
        staged = ring.enqueue(slots[0], current)
        while True:
            slot = slots[index]
            ready = ring.acquire(slot, *staged)
            current = next(iterator, end)
            index = (index + 1) % slot_count
            if current is not end:
                staged = ring.enqueue(slots[index], current)
            try:
                yield ready
            finally:
                slot.consumed.record(ring.compute)
            if current is end:
                break
    finally:
        ring.copy.synchronize()
