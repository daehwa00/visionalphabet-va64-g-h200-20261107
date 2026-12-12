"""Opt-in training compiler policies."""

from __future__ import annotations

import os
from contextlib import contextmanager
from itertools import chain
from threading import Lock
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch._inductor import config as inductor_config
from torch._inductor import list_mode_options
from torch._inductor.custom_graph_pass import CustomGraphPass, get_hash_for_files
from torch.optim.optimizer import _global_optimizer_post_hooks, _global_optimizer_pre_hooks
from torch.utils._pytree import tree_map_only

from .capture_safe_orthogonal import prepare_capture_safe_orthogonal_
from .fixed_graph import FixedGraph, check_slot, compile_fixed, generation

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

_GEMM_FEATURES = frozenset({"max_autotune_gemm", "max_autotune_gemm_aten", "tma_gemm"})
AUTOTUNE_FEATURES = _GEMM_FEATURES | {
    "max_autotune_pointwise", "coord_descent", "aggressive_fusion", "shape_padding",
    "aggressive_epilogue", "multi_kernel",
}
_PARTITIONED_GRAPH = "partitioned_training_cudagraph"
_FEATURES = AUTOTUNE_FEATURES | {
    "capture_safe_ortho", "cuda_graphs", "compiled_update", "inductor_norms",
    "single_threaded_backward", "async_h2d_prefetch", "async_h2d_prefetch3",
    "uint8_training_prefetch", _PARTITIONED_GRAPH, "training_cudagraph",
}


def inductor_norms_enabled() -> bool:
    """Use native norm and activation ops with a Dynamo-guarded policy read."""
    policy = os.environ.get("ALPHABET_COMPILER_FEATURES", "off")
    return "inductor_norms" in [part.strip() for part in policy.split(",")]


def training_compiler_features() -> frozenset[str]:
    policy = os.environ.get("ALPHABET_COMPILER_FEATURES", "off")
    features = frozenset(part.strip() for part in policy.split(","))
    if features == {"off"}:
        return frozenset()
    if features - _FEATURES:
        message = (
            "ALPHABET_COMPILER_FEATURES must be off or a comma-separated list of compiler features"
        )
        raise ValueError(message)
    if "max_autotune_gemm_aten" in features and features & {"max_autotune_gemm", "tma_gemm"}:
        raise ValueError(
            "ALPHABET_COMPILER_FEATURES: ATEN-only GEMM tuning excludes Triton GEMM features"
        )
    if _PARTITIONED_GRAPH in features and features & {
        "cuda_graphs", "capture_safe_ortho", "training_cudagraph",
    }:
        raise ValueError("Partitioned CUDA Graphs require the original matrix exponential")
    return features


def prepare_training_model_(model: nn.Module) -> nn.Module:
    """Replace the exponential while retaining checkpoint and optimizer identities."""
    if training_compiler_features() & {"capture_safe_ortho", "cuda_graphs"}:
        # Graph capture depends on this replacement even if the legacy switch is off.
        prepare_capture_safe_orthogonal_(model, respect_env=False)
    return model


def _set_fusion_options(settings: dict[str, Any], features: frozenset[str]) -> None:
    if "aggressive_fusion" in features:
        settings["aggressive_fusion"] = True
    if "aggressive_epilogue" in features:
        settings.update(aggressive_fusion=True, epilogue_fusion=True)
        for name in ("tiling_prevents_pointwise_fusion", "tiling_prevents_reduction_fusion"):
            if hasattr(inductor_config.triton, name):
                settings[f"triton.{name}"] = False
    if "multi_kernel" in features and hasattr(inductor_config.triton, "multi_kernel"):
        settings["triton.multi_kernel"] = 1


def compile_training_model(
    model: nn.Module, *, options: dict[str, Any] | None = None,
) -> nn.Module:
    """Prepare the model and retain compiler settings through lazy compilation."""
    features = training_compiler_features()
    prepare_training_model_(model)
    graphs = "cuda_graphs" in features
    partitioned = _PARTITIONED_GRAPH in features
    autotune = bool(features & AUTOTUNE_FEATURES)
    if options is None and not autotune and not partitioned:
        if graphs:
            return torch.compile(model, mode="reduce-overhead", fullgraph=True, dynamic=False)
        return model
    settings = dict(list_mode_options("reduce-overhead")) if graphs else {}
    settings.update(options or {})
    if features & _GEMM_FEATURES:
        settings.update(
            max_autotune_gemm=True,
            max_autotune_gemm_backends=(
                "ATEN" if "max_autotune_gemm_aten" in features else "ATEN,TRITON"
            ),
        )
        settings.setdefault("aggressive_fusion", False)
    if "tma_gemm" in features:
        settings["max_autotune_gemm_search_space"] = "DEFAULT"
        if hasattr(inductor_config.triton, "enable_persistent_tma_matmul"):
            settings["triton.enable_persistent_tma_matmul"] = True
    if "max_autotune_pointwise" in features:
        settings.update(max_autotune_pointwise=True, epilogue_fusion=True)
    if "coord_descent" in features:
        settings["coordinate_descent_tuning"] = True
    _set_fusion_options(settings, features)
    if "shape_padding" in features:
        settings["shape_padding"] = True
    if partitioned:
        return _compile_partitioned(model, settings)
    fullgraph = graphs or (autotune and "capture_safe_ortho" in features)
    return torch.compile(model, options=settings, fullgraph=fullgraph, dynamic=False)


def compile_partitioned_training_model(
    model: nn.Module, *, emulate_precision_casts: bool = False,
) -> nn.Module:
    """Capture eligible training partitions around the exact matrix exponential.

    Use torch.compiler.cudagraph_mark_step_begin before each forward, and
    finish its backward and optimizer work before starting the next step.
    """
    return _compile_partitioned(model, {"emulate_precision_casts": emulate_precision_casts})


def _compile_partitioned(model: nn.Module, settings: dict[str, Any]) -> nn.Module:
    return torch.compile(
        model,
        fullgraph=True,
        dynamic=False,
        options={
            **settings,
            "triton.cudagraphs": True,
            "graph_partition": True,
            "custom_should_partition_ops": ["aten::linalg_matrix_exp"],
        },
    )


def partitioned_training_runtime(model: nn.Module, runtime: nn.Module) -> nn.Module:
    """Select the exact exponential partition path for a training forward."""
    if _PARTITIONED_GRAPH not in training_compiler_features():
        return runtime
    first = next(model.parameters(), None)
    if first is None or first.device.type != "cuda":
        return runtime
    # Keep compiled modules out of the owner's state_dict and module traversal.
    cached = runtime.__dict__.get("_partitioned_training_runtime")
    if cached is None:
        cached = compile_training_model(
            model, options={"emulate_precision_casts": inductor_config.emulate_precision_casts},
        )
        runtime.__dict__["_partitioned_training_runtime"] = cached
    return cached


def _clip_static_grads(grads: list[torch.Tensor]) -> torch.Tensor:
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, 2.0)), 2.0)  # noqa: SLF001
    torch._foreach_mul_(grads, (1.0 / (norm + 1e-6)).clamp(max=1.0))
    return norm


def _tensor_update(
    grads: list[torch.Tensor],
    groups: list[tuple],
    *,
    functional: bool = False,
) -> torch.Tensor:
    """Single-device, single-dtype fused AdamW update using stable inputs."""
    with torch.no_grad():
        norm = _clip_static_grads(grads)
        for params, active, avg, sq, max_sq, steps, settings in groups:
            torch._foreach_add_(steps, 1)
            if functional:
                # AOT functionalization cannot lower the in-place overload in 2.9.1.
                updated = torch.ops.aten._fused_adamw.default(  # noqa: SLF001
                    params, active, avg, sq, max_sq, steps, **settings,
                )
                for original, new in zip((params, active, avg, sq, max_sq), updated, strict=True):
                    if original:
                        torch._foreach_copy_(original, new)
            else:
                torch._fused_adamw_(params, active, avg, sq, max_sq, steps, **settings)
        torch._foreach_zero_(grads)
        return norm


def _adamw_settings(group: dict) -> dict:
    beta1, beta2 = group["betas"]
    return {
        "lr": group["lr"], "beta1": beta1, "beta2": beta2,
        "weight_decay": group["weight_decay"], "eps": group["eps"],
        "maximize": group["maximize"], "amsgrad": group["amsgrad"],
    }


def _supports_graph_adamw(optimizer: torch.optim.Optimizer) -> bool:
    supported = type(optimizer) is torch.optim.AdamW
    if not supported:
        try:
            from va_v12_optimizer import HoistedAdamW
        except ImportError:
            return False
        # This backend retains AdamW state tensors, parameter identities and capture bindings.
        supported = type(optimizer) is HoistedAdamW
    return (
        supported
        and not hasattr(optimizer, "grad_scale")
        and not hasattr(optimizer, "found_inf")
        and not optimizer._optimizer_step_pre_hooks  # noqa: SLF001
        and not optimizer._optimizer_step_post_hooks  # noqa: SLF001
        and not _global_optimizer_pre_hooks
        and not _global_optimizer_post_hooks
    )


class _StaticGradUpdate:
    def __init__(
        self, model: nn.Module, optimizer: torch.optim.Optimizer, backend: str | None,
    ) -> None:
        self.params = tuple(model.parameters())
        self.optimizer = optimizer
        self.backend = backend
        self.core = torch.compile(_tensor_update, backend=backend, fullgraph=True) if backend else (
            _tensor_update
        )
        self.zeroed: dict[nn.Parameter, tuple[torch.Tensor, int]] = {}
        self.graph: torch.cuda.CUDAGraph | None = None
        self.key: tuple | None = None
        self.norm: torch.Tensor | None = None
        self.graph_inputs: list[torch.Tensor] = []

    def _inputs(self, active: dict[nn.Parameter, torch.Tensor]) -> list[tuple] | None:  # noqa: C901
        opt = self.optimizer
        if not active or not _supports_graph_adamw(opt):
            return None
        first = next(iter(active.values()))
        device, dtype = first.device, first.dtype
        if (device.type != "cuda" and self.backend is None) or any(
            g.device != device or g.dtype != dtype or g.layout != torch.strided
            or g.requires_grad for g in active.values()
        ):
            return None
        groups = []
        for group in opt.param_groups:
            if not group["fused"] or group["differentiable"]:
                return None
            settings = _adamw_settings(group)
            if any(torch.is_tensor(value) for value in settings.values()):
                return None
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            if any(p not in active for p in params):
                return None
            states = [opt.state.get(p, {}) for p in params]
            avg, sq, max_sq, steps = [], [], [], []
            for state in states:
                if not state:
                    continue  # The first eager step initializes this state.
                avg.append(state["exp_avg"])
                sq.append(state["exp_avg_sq"])
                steps.append(state["step"])
                if settings["amsgrad"]:
                    max_sq.append(state["max_exp_avg_sq"])
            groups.append((params, [active[p] for p in params], avg, sq, max_sq, steps, settings))
        return groups if sum(len(group[0]) for group in groups) == len(active) else None

    def __call__(self) -> torch.Tensor:
        active = {}
        for param in self.params:
            grad = param.grad
            if grad is None:
                continue
            previous = self.zeroed.get(param)
            if previous is not None and grad is previous[0] and grad._version == previous[1]:  # noqa: SLF001
                # This parameter did not participate in the latest backward.
                param.grad = None
            else:
                active[param] = grad
        groups = self._inputs(active)
        warmup = not self.zeroed or (
            groups is not None and any(len(p) != len(steps) for p, *_, steps, _ in groups)
        )
        if groups is None or warmup:
            self.graph = self.key = self.norm = None
            self.graph_inputs = []
            norm = nn.utils.clip_grad_norm_(self.params, 1.0)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=groups is None)
            if groups is not None and self.backend is None:
                # AccumulateGrad may adopt the compiled backward output on the first
                # call. Give persistent grads storage outside the Inductor graph pool.
                for param in active:
                    param.grad = param.grad.clone()
                active = {p: p.grad for p in active}
        elif self.backend is not None:
            norm = self.core(list(active.values()), groups, functional=self.backend != "eager")
        else:
            norm = self._replay(list(active.values()), groups)
        self.zeroed = {p: (g, g._version) for p, g in active.items() if p.grad is g}  # noqa: SLF001
        return norm

    def _replay(self, grads: list[torch.Tensor], groups: list[tuple]) -> torch.Tensor:
        inputs = grads + [t for group in groups for tensors in group[:-1] for t in tensors]
        key = (
            tuple((id(t), t.data_ptr()) for t in inputs),
            tuple(tuple(group[-1].values()) for group in groups),
            tuple(len(group[0]) for group in groups),
        )
        if key != self.key and self.graph is not None:
            # Run the changed binding eagerly before considering it for capture.
            self.graph = None
            self.norm = None
            self.graph_inputs = inputs
            self.key = key
            return _tensor_update(grads, groups)
        if self.graph is None:
            # Capturing enqueues the kernels for later replay. Keep input storage alive
            # independently of .grad and optimizer state assignments.
            with torch.cuda.device(grads[0].device):
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self.norm = _tensor_update(grads, groups)
            self.graph_inputs = inputs
            self.key = key
        if self.graph is None or self.norm is None:
            raise RuntimeError("Missing CUDA Graph optimizer state")
        self.graph.replay()
        torch.autograd.graph.increment_version(inputs)
        return self.norm.clone()


def compile_training_update(
    model: nn.Module, optimizer: torch.optim.Optimizer, *, backend: str | None = None,
) -> Callable[[], torch.Tensor] | None:
    """Build the opt-in post-backward update once per training loop."""
    if "compiled_update" not in training_compiler_features():
        return None
    return _StaticGradUpdate(model, optimizer, backend)


def mark_training_step_begin() -> None:
    """Call before the first forward of each independent training iteration."""
    if training_compiler_features() & {"cuda_graphs", _PARTITIONED_GRAPH}:
        torch.compiler.cudagraph_mark_step_begin()


def backward_training_loss(loss: torch.Tensor) -> None:
    """Run CUDA autograd on the calling thread when requested.

    This keeps forward and backward dispatch on the same host thread while
    leaving data loading and the original autograd and optimizer math intact.
    """
    if loss.is_cuda and "single_threaded_backward" in training_compiler_features():
        with torch.autograd.set_multithreading_enabled(False):
            loss.backward()
    else:
        loss.backward()


@contextmanager
def count_cudagraph_replays() -> Iterator[list[int]]:
    """Collect CUDA Graph identities during a diagnostic step."""
    replays: list[int] = []
    replay = torch.cuda.CUDAGraph.replay

    def counted(graph: torch.cuda.CUDAGraph) -> None:
        replay(graph)
        replays.append(id(graph))

    torch.cuda.CUDAGraph.replay = counted
    try:
        yield replays
    finally:
        torch.cuda.CUDAGraph.replay = replay


class FullTrainingCudaGraph(FixedGraph):
    """One fixed batch, loss, backward, clip and fused AdamW update per replay.

    The step callable owns the objective and must use the provided batch.
    Capture warmup restores model and optimizer tensors. The slot owns the
    gradients. Rebuild after any state binding or optimizer setting change.
    """

    def __init__(
        self, model: nn.Module, optimizer: torch.optim.AdamW, batch: tuple[torch.Tensor, ...],
        step: Callable[[tuple[torch.Tensor, ...]], Any],
    ) -> None:
        super().__init__(batch[0])
        parameters = tuple(model.parameters())
        owned = set(parameters)
        if (
            not model.training or not _supports_graph_adamw(optimizer)
            or any(not (g["fused"] and g["capturable"]) or g["differentiable"]
                   for g in optimizer.param_groups)
            or any(p not in owned for g in optimizer.param_groups for p in g["params"])
        ):
            raise ValueError("Full-step capture requires train mode and capturable fused AdamW")
        if any(t.device != self.stream.device or t.requires_grad for t in batch):
            raise ValueError("Full-step capture needs inputs on one CUDA device with no gradients")
        self._check_model(model)
        self.model = model
        self.optimizer = optimizer
        self._lock = Lock()
        self.batch = tuple(
            torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype).copy_(t)
            for t in batch
        )
        saved_gradients = tuple(p.grad for p in parameters)
        initialized = set(optimizer.state)
        state = [t for s in optimizer.state.values() for t in s.values()]
        if any(t.device != self.stream.device for t in chain(parameters, state)):
            raise ValueError("Model parameters and optimizer state must be on the capture device")
        saved = [
            (t, t.detach().clone())
            for t in dict.fromkeys(chain(parameters, model.buffers(), state))
        ]
        try:
            with torch.random.fork_rng(devices=[batch[0].device]):
                self.capture(lambda: step(self.batch))
        finally:
            with torch.no_grad():
                for t, original in saved:
                    t.copy_(original)
                for param in optimizer.state.keys() - initialized:
                    if self.capture_count:
                        for tensor in optimizer.state[param].values():
                            tensor.zero_()
                    else:
                        del optimizer.state[param]
                if not self.capture_count:
                    for p, grad in zip(parameters, saved_gradients, strict=True):
                        p.grad = grad
        self.model_binding = generation(model, versions=False)
        self.optimizer_binding = self._optimizer_binding()
        self.grads = tuple(p.grad for p in parameters)
        self.mutated = tuple(t for t, _ in saved) + tuple(
            tensor for param in optimizer.state.keys() - initialized
            for tensor in optimizer.state[param].values()
        ) + tuple(t for t in self.grads if t is not None)

    @staticmethod
    def _check_model(model: nn.Module) -> None:
        if any(
            getattr(getattr(module, "orthogonal_map", None), "name", None) == "matrix_exp"
            for module in model.modules()
        ):
            raise ValueError("Native matrix-exp orthogonal parametrization requires partitioning")

    def _optimizer_binding(self) -> tuple:
        def binding(t: torch.Tensor) -> tuple:
            return id(t), t.data_ptr()

        return (
            tuple(
                (tuple(binding(p) for p in g["params"]), tuple(
                    (k, binding(v) if isinstance(v, torch.Tensor) else v)
                    for k, v in g.items() if k != "params"
                ))
                for g in self.optimizer.param_groups
            ),
            tuple(
                (id(p), tuple((k, binding(v)) for k, v in s.items()))
                for p, s in self.optimizer.state.items()
            ),
        )

    def __call__(self, batch: tuple[torch.Tensor, ...]) -> Any:  # noqa: ANN401
        self.check_stream()
        if (
            generation(self.model, versions=False) != self.model_binding
            or not _supports_graph_adamw(self.optimizer)
            or self._optimizer_binding() != self.optimizer_binding
            or any(p.grad is not grad for p, grad in zip(
                self.model.parameters(), self.grads, strict=True,
            ))
        ):
            raise RuntimeError("Training model or optimizer binding changed; recapture required")
        for active, slot in zip(batch, self.batch, strict=True):
            check_slot(active, slot)
        with self._lock:
            for active, slot in zip(batch, self.batch, strict=True):
                slot.copy_(active)
            self.graph.replay()
            self.replay_count += 1
            torch.autograd.graph.increment_version(self.mutated)
            return tree_map_only(torch.Tensor, torch.clone, self.output)


@torch.library.custom_op("alphabet::fixed_orthogonal_exp", mutates_args=())
def _fixed_orthogonal_exp(matrix: torch.Tensor) -> torch.Tensor:
    """Evaluate the small Even42 stem exponential on the capture stream."""
    from .capture_safe_orthogonal import fixed_taylor_matrix_exp

    return fixed_taylor_matrix_exp(matrix, scaling_steps=3, compute_dtype=torch.float64)


@_fixed_orthogonal_exp.register_fake
def _fixed_orthogonal_exp_fake(matrix: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(matrix, memory_format=torch.contiguous_format)


def _save_stem_exp(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _stem_exp_adjoint(ctx, gradient):
    matrix, = ctx.saved_tensors
    adjoint = matrix.mT.contiguous()
    top = torch.cat((adjoint, gradient), dim=1)
    bottom = torch.cat((torch.zeros_like(matrix), adjoint), dim=1)
    block = torch.cat((top, bottom), dim=0)
    n = matrix.shape[0]
    return _fixed_orthogonal_exp(block)[:n, n:]


_fixed_orthogonal_exp.register_autograd(_stem_exp_adjoint, setup_context=_save_stem_exp)


class Even42StemMap(nn.Module):
    """Use the same block-exponential adjoint in both training engines."""

    def __init__(self, base: torch.Tensor):
        super().__init__()
        self.shape = base.shape
        self.register_buffer("base", base)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        lower = coordinates.tril()
        skew = lower - lower.mH
        return self.base @ _fixed_orthogonal_exp(skew)


class _Even42MatrixExpLowering(CustomGraphPass):
    def __init__(self, stem_width: int):
        self.stem_width = stem_width

    def __call__(self, graph: torch.fx.Graph) -> None:
        # Keep AOTAutograd's block exponential adjoint, including its input layout.
        # Replacing the parametrization before tracing changes BF16 gradients.
        for node in graph.nodes:
            if node.op == "call_function" and node.target == torch.ops.aten.linalg_matrix_exp.default:
                value = node.args[0].meta["val"]
                # AOTAutograd represents the adjoint as a 2-by-2 block exponential.
                if (
                    value.dtype == torch.float32 and value.ndim == 2
                    and value.shape[0] == value.shape[1]
                    and value.shape[0] in (self.stem_width, 2 * self.stem_width)
                ):
                    node.target = torch.ops.alphabet.fixed_orthogonal_exp.default

    def uuid(self) -> bytes:
        return get_hash_for_files((__file__,), extra=str(self.stem_width))


class Even42TrainingCudaGraph(FullTrainingCudaGraph):
    """Capture a compiled Even42 forward, backward and caller-provided update.

    make_step receives the compiled model and returns a callable over the fixed
    batch. The callable owns backward and the capturable fused AdamW update.
    """

    def __init__(
        self, model: nn.Module, optimizer: torch.optim.AdamW, batch: tuple[torch.Tensor, ...],
        make_step: Callable[[nn.Module], Callable[[tuple[torch.Tensor, ...]], Any]], *,
        ddp_static_graph: bool = False, max_autotune: bool = False,
    ) -> None:
        from torch._inductor.compile_fx import compile_fx

        lowering = _Even42MatrixExpLowering(self._check_model(model))

        options = (
            torch._inductor.list_mode_options("max-autotune-no-cudagraphs")
            if max_autotune else {}
        )

        def backend(graph: torch.fx.GraphModule, inputs: list[torch.Tensor]):
            return compile_fx(graph, inputs, config_patches={
                **options, "post_grad_custom_post_pass": lowering,
            })

        compiled = torch.compile(model, backend=backend, fullgraph=True, dynamic=False)
        self.capture_warmups = 11 if ddp_static_graph else 2
        # DDP binds its reducer to the stream on which it is constructed.
        # Build it on the slot's warmup stream and keep its buffers alive.
        self._captured_step = None

        def step(active_batch: tuple[torch.Tensor, ...]) -> Any:
            if self._captured_step is None:
                self._captured_step = make_step(compiled)
            return self._captured_step(active_batch)

        super().__init__(model, optimizer, batch, step)

    @staticmethod
    def _check_model(model: nn.Module) -> int:
        from .capture_safe_orthogonal import CaptureSafeMatrixExpOrthogonal

        native = [
            m for m in model.modules()
            if isinstance(m, (Even42StemMap, CaptureSafeMatrixExpOrthogonal))
            or getattr(getattr(m, "orthogonal_map", None), "name", None) == "matrix_exp"
        ]
        base = getattr(native[0], "base", None) if len(native) == 1 else None
        if (
            not isinstance(base, torch.Tensor)
            or base.ndim != 2
            or base.shape[0] != base.shape[1]
            or base.shape[0] == 0
            or native[0].shape != base.shape
            or base.dtype != torch.float32
        ):
            raise ValueError("Expected a square FP32 Even42 orthogonal stem")
        return int(base.shape[0])


def compile_full_training_step(
    model: nn.Module, optimizer: torch.optim.AdamW, batch: tuple[torch.Tensor, ...],
    step: Callable[[tuple[torch.Tensor, ...]], Any],
) -> FullTrainingCudaGraph | None:
    """Capture a caller-supplied fixed step when explicitly selected."""
    if "training_cudagraph" not in training_compiler_features() or not batch[0].is_cuda:
        return None
    return FullTrainingCudaGraph(model, optimizer, batch, step)


class CompiledTrainingGraph(FixedGraph):
    """BF16 cross-entropy forward/backward. Clip and step after the last microstep."""

    def __init__(
        self, model: nn.Module, x: torch.Tensor, target: torch.Tensor, *, accumulation: int = 1,
    ) -> None:
        super().__init__(x)
        if accumulation < 1 or not model.training:
            raise ValueError("training capture needs a train-mode model and positive accumulation")
        if target.device != x.device or x.requires_grad:
            raise ValueError("expected same-device labels and gradient-free inputs")
        if any(p.grad is not None for p in model.parameters()):
            raise ValueError("clear gradients with set_to_none=True before training capture")
        self.model = model
        self.accumulation = accumulation
        self.next_microstep = 0
        prepare_capture_safe_orthogonal_(model, respect_env=False)
        compiled = compile_fixed(model)
        self.x, self.target = (
            torch.empty_strided(t.shape, t.stride(), device=t.device, dtype=t.dtype).copy_(t)
            for t in (x, target)
        )

        def step() -> torch.Tensor:
            with torch.autocast("cuda", torch.bfloat16):
                out = compiled(self.x)
                logits = out if isinstance(out, torch.Tensor) else out[0]
                loss = torch.nn.functional.cross_entropy(logits, self.target) / accumulation
            loss.backward()
            return loss.detach()

        buffers = [(b, b.clone()) for b in model.buffers()]
        try:
            with torch.random.fork_rng(devices=[x.device]):
                self.capture(step)
        except BaseException:
            model.zero_grad(set_to_none=True)
            raise
        finally:
            with torch.no_grad():
                for b, original in buffers:
                    b.copy_(original)
        self.grads = [(p, p.grad) for p in model.parameters() if p.grad is not None]
        self.generation = generation(model, versions=False)
        torch._foreach_zero_([g for _, g in self.grads])

    def __call__(self, x: torch.Tensor, target: torch.Tensor, *, microstep: int) -> torch.Tensor:
        self.check_stream()
        check_slot(x, self.x)
        check_slot(target, self.target)
        if microstep != self.next_microstep:
            raise ValueError(f"expected microstep {self.next_microstep}")
        if generation(self.model, versions=False) != self.generation:
            raise RuntimeError("training slot model storage or mode changed; recapture required")
        if any(p.grad is not g for p, g in self.grads):
            raise RuntimeError("captured gradient storage changed; recapture required")
        if microstep == 0:
            torch._foreach_zero_([g for _, g in self.grads])
        self.x.copy_(x)
        self.target.copy_(target)
        self.graph.replay()
        self.replay_count += 1
        self.next_microstep = (microstep + 1) % self.accumulation
        return self.output.clone()
