"""Select and reuse a microbatch for one logical optimizer update."""

from __future__ import annotations

import fcntl
import random
import socket
import subprocess
import tempfile
import time
import warnings
from math import isqrt
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from automatic_training_layout import (
    AutomaticTrainingRuntime,
    cpu_tree,
    digest,
    read_json,
    state_hash,
)
from effective_batch_search import baseline_microbatches, measure, valid_receipt
from effective_batch_update import run_update
from imagenet100_checkpoint_runtime import atomic_json

from alphabet.training_compiler import compile_training_update

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor, float | torch.Tensor]
type ProbeModel = Callable[[], torch.nn.Module]
type ProbeLoss = Callable[[torch.nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def divisor_microbatches(effective_batch: int, minimum: int, maximum: int) -> list[int]:
    """Return the eligible divisors, trying larger microbatches first."""
    divisors = set()
    for divisor in range(1, isqrt(effective_batch) + 1):
        if effective_batch % divisor == 0:
            divisors.update((divisor, effective_batch // divisor))
    return sorted((size for size in divisors if minimum <= size <= maximum), reverse=True)


def _probe_microbatch(
    factory: ProbeModel,
    loss_fn: ProbeLoss,
    *,
    batch_size: int,
    accumulation_steps: int,
    device: torch.device,
    precision: str,
    channels_last: bool,
    num_classes: int,
) -> dict[str, Any]:
    model = factory().train()
    memory_format = torch.channels_last if channels_last else torch.contiguous_format
    inputs = torch.empty(
        (batch_size, 3, 224, 224), device=device, memory_format=memory_format,
    ).normal_()
    # The training prefetcher can hold the next input while the current graph runs.
    next_inputs = torch.empty_like(inputs)
    targets = torch.randint(num_classes, (batch_size,), device=device)
    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[
        precision
    ]

    def backward() -> None:
        order = torch.randperm(batch_size, device=device)
        mixed = (0.6 * inputs + 0.4 * inputs[order]).contiguous(memory_format=memory_format)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype != torch.float32):
            loss = loss_fn(model, mixed, targets, targets[order])
        (loss / accumulation_steps).backward()

    backward()
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    for index in range(2):
        backward()
        if (index + 1) % accumulation_steps == 0:
            model.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    del next_inputs
    return {
        "images_per_second": 2 * batch_size / elapsed,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def _measure_microbatch(
    factory: ProbeModel, loss_fn: ProbeLoss, *, device: torch.device, **options: Any,
) -> dict[str, Any]:
    # Each candidate gets a fresh model, including non-persistent buffers and Python state.
    python_state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002
    with torch.cuda.device(device), torch.random.fork_rng(devices=[device]):
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            return _probe_microbatch(factory, loss_fn, device=device, **options)
        except RuntimeError as exc:
            if not isinstance(exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(
                exc
            ).lower():
                raise
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)  # noqa: NPY002
        # The exception frame has been released before returning to the selector.
        return {"status": "oom"}


def select_auto_microbatch(
    factories: Mapping[str, ProbeModel],
    loss_fn: ProbeLoss,
    *,
    device: torch.device,
    batch_size: int,
    accumulation_steps: int,
    effective_batch: int,
    minimum: int,
    maximum: int | None,
    max_vram_frac: float,
    precision: str,
    channels_last: bool,
    num_classes: int,
) -> dict[str, Any]:
    summary = {
        "batch_size": batch_size,
        "gradient_accumulation_steps": accumulation_steps,
        "effective_batch_size": batch_size * accumulation_steps,
        "requested_effective_batch_size": effective_batch,
        "min_batch": minimum,
        "max_batch": maximum,
        "max_vram_frac": max_vram_frac,
        "variants": sorted(factories),
        "candidates": [],
    }
    if device.type != "cuda" or not torch.cuda.is_available():
        return {**summary, "status": "cpu_fallback"}
    sizes = divisor_microbatches(effective_batch, minimum, maximum or effective_batch)
    if not sizes:
        raise ValueError("No divisor of the effective batch size lies within the microbatch bounds")
    total_memory = torch.cuda.get_device_properties(device).total_memory
    summary["total_memory_bytes"] = total_memory
    fitting = []
    for size in sizes:
        by_variant = {}
        for variant, factory in factories.items():
            result = _measure_microbatch(
                factory, loss_fn, device=device, batch_size=size,
                accumulation_steps=effective_batch // size, precision=precision,
                channels_last=channels_last, num_classes=num_classes,
            )
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
            if result.get("status") != "oom":
                peak = max(result["peak_reserved_bytes"], result["peak_allocated_bytes"])
                result["status"] = "vram_limit" if peak > max_vram_frac * total_memory else "ok"
            by_variant[variant] = result
            if result["status"] != "ok":
                break
        summary["candidates"].append({"batch_size": size, "variants": by_variant})
        if all(result["status"] == "ok" for result in by_variant.values()):
            # Equal sample counts per variant give a harmonic mean across workloads.
            rate = len(by_variant) / sum(
                1 / result["images_per_second"] for result in by_variant.values()
            )
            fitting.append((size, rate))
            if len(fitting) == 2:
                break
    if not fitting:
        raise RuntimeError(f"No auto-microbatch candidate fits the VRAM budget: {summary}")
    fastest = max(rate for _, rate in fitting)
    chosen = max(size for size, rate in fitting if rate >= 0.95 * fastest)
    return {
        **summary,
        "status": "selected",
        "batch_size": chosen,
        "gradient_accumulation_steps": effective_batch // chosen,
        "effective_batch_size": effective_batch,
    }


class EffectiveTrainingRuntime(AutomaticTrainingRuntime):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.decisions = {}
        self.fallbacks = {}
        self.compiled_update = compile_training_update(self.model, self.optimizer)

    def saved(self, key: str) -> dict[str, Any] | None:
        doc = read_json(self.base / (key + ".json"))
        if valid_receipt(doc, key):
            self.event(key, "reused", microbatch=doc["microbatch"], decision=doc["status"])
            return doc
        return None

    def configure(self, batch: Batch) -> tuple[str, dict[str, Any]]:
        x, y, other, mix = batch
        device = x.device
        props = torch.cuda.get_device_properties(device)
        fraction = torch.cuda.get_per_process_memory_fraction(device)
        free, total = torch.cuda.mem_get_info(device)
        limit = total * fraction
        available = min(free + torch.cuda.memory_reserved(device), limit)
        # Round driver bookkeeping away when the GPU is otherwise unoccupied.
        budget = limit if available >= 0.95 * limit else available
        info = {
            **self.identity,
            "effective_samples": len(y),
            "batch_layout": [
                (list(value.shape), str(value.dtype), list(value.stride()))
                for value in (x, y, other, mix)
                if torch.is_tensor(value)
            ],
            "loader_batch": self.recipe["batch_size"],
            "schedule_phase": (
                "warmup" if self.epoch_index < self.recipe.get("warmup_epochs", 0) else "scheduled"
            ),
            "zero_lr_groups": [group["lr"] == 0 for group in self.optimizer.param_groups],
            "memory_fraction": fraction,
            "memory_budget_gib": int(budget // 2**30),
        }
        key = digest(info)
        if key in self.decisions:
            return key, self.decisions[key]
        decision = self.saved(key)
        if decision is None:
            fallback = self.fallbacks.get(key)
            if fallback is not None and fallback[0] == self.epoch_index:
                return key, fallback[1]
            self.base.mkdir(parents=True, exist_ok=True)
            gpu = str(getattr(props, "uuid", None) or props.name)
            lock_name = "gpu-" + digest((socket.gethostname(), gpu)) + ".lock"
            with (self.base / (key + ".lock")).open("a") as workload_lock:
                fcntl.flock(workload_lock, fcntl.LOCK_EX)
                decision = self.saved(key)
                if decision is None:
                    with (self.base / lock_name).open("a") as gpu_lock:
                        fcntl.flock(gpu_lock, fcntl.LOCK_EX)
                        decision = self._calibrate(batch, key, info, device)
        if decision["status"] == "retryable-fallback":
            self.fallbacks[key] = self.epoch_index, decision
        else:
            self.decisions[key] = decision
            self.fallbacks.pop(key, None)
        return key, decision

    def _calibrate(
        self,
        batch: Batch,
        key: str,
        info: dict[str, Any],
        device: torch.device,
    ) -> dict[str, Any]:
        self.event(key, "calibrating", effective_samples=len(batch[1]))
        live = self.live_state(device)
        before = {name: state_hash(value) for name, value in live.items()}
        snapshot = {
            "variant": self.variant,
            "model_config": self.model_config,
            "factories": self.factories,
            "recipe": self.recipe,
            "settings": self.settings,
            "model": cpu_tree(live["model"]),
            "optimizer": cpu_tree(live["optimizer"]),
            "rng": cpu_tree(live["rng"]),
            "batch": cpu_tree(batch),
            "index": device.index if device.index is not None else torch.cuda.current_device(),
            "memory_fraction": info["memory_fraction"],
        }
        problem = None
        with tempfile.TemporaryDirectory(prefix=".calibration-", dir=self.base) as temporary:
            workdir = Path(temporary)
            try:
                torch.cuda.synchronize(device)
                with torch.cuda.device(device):
                    torch.cuda.empty_cache()
                decision = measure(snapshot, key, info, workdir)
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                problem = exc
                feasible = [
                    read_json(path.with_name(path.name.removesuffix(".result.json") + ".job"))[
                        "microbatch"
                    ]
                    for path in workdir.glob("*.result.json")
                    if read_json(path).get("status") == "ok"
                ]
                microbatch = min(feasible, default=baseline_microbatches(len(batch[1]))[-1])
                decision = {"status": "retryable-fallback", "microbatch": microbatch}
            finally:
                after = {name: state_hash(value) for name, value in self.live_state(device).items()}
                if before != after:
                    raise RuntimeError(
                        "Calibration changed live model, optimizer, gradients or RNG"
                    )

        if problem is not None:
            warnings.warn(
                f"Effective-update calibration interrupted: {problem}", RuntimeWarning, stacklevel=2
            )
            self.event(
                key, decision["status"], microbatch=decision["microbatch"], error=str(problem)
            )
            return decision
        if not valid_receipt(decision, key):
            raise RuntimeError("Incomplete effective-update calibration evidence")
        decision.update(
            state_before=before, state_after=after, fixed_input_digest=state_hash(snapshot["batch"])
        )
        receipt = self.base / (key + ".json")
        atomic_json(receipt, decision)
        self.event(
            key,
            "calibrated",
            decision=decision["status"],
            microbatch=decision["microbatch"],
            receipt=str(receipt),
            state_preserved=True,
        )
        return decision

    def logical_update(self, batch: Batch) -> dict[str, Any]:
        count = len(batch[1])
        target = self.recipe["effective_batch_size"]
        if count == target and batch[0].is_cuda:
            _, decision = self.configure(batch)
            microbatch = decision["microbatch"]
        else:
            # Prefer a previously validated size on shorter updates.
            microbatch = min(
                count, min((d["microbatch"] for d in self.decisions.values()), default=32)
            )
        options = {"compiled_update": self.compiled_update} if self.compiled_update else {}
        return run_update(
            self.model,
            self.runtime_for(microbatch),
            self.optimizer,
            batch,
            microbatch,
            self.recipe["precision"],
            metrics=True,
            **options,
        )
