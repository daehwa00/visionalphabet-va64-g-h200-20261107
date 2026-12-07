"""Strict single-stream, fixed-shape compiled CUDA graph slots."""

from __future__ import annotations

import ast
import inspect
import textwrap
from collections import Counter
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from itertools import chain
from threading import Lock
from types import MethodType
from typing import TYPE_CHECKING, Any

import torch
import torch._functorch.config as aot_config
from torch import Tensor, nn
from torch._inductor import config as inductor_config
from torch._inductor.compile_fx import compile_fx, compile_fx_inner
from torch._inductor.utils import align_inputs_from_check_idxs
from torch._prims_common import clone_preserve_strides
from torch.utils._pytree import tree_leaves, tree_map_only

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


def signature(x: Tensor) -> tuple:
    return x.shape, x.dtype, x.device, x.stride()


def check_slot(x: Tensor, slot: Tensor) -> None:
    if signature(x) != signature(slot):
        raise ValueError(f"CUDA graph input mismatch: {signature(x)} != {signature(slot)}")


class FixedGraph:
    """One graph bound to its capture device and caller stream."""

    active_backend = "compiled_cuda_graph"
    capture_warmups = 2

    def __init__(self, x: Tensor) -> None:
        if not x.is_cuda or not torch.cuda.is_available():
            raise RuntimeError("compiled CUDA graph requires CUDA inputs")
        self.stream = torch.cuda.current_stream(x.device)
        self.capture_count = self.replay_count = self.fallback_count = 0
        self.graph = torch.cuda.CUDAGraph()

    def capture(self, step: Callable[[], Any]) -> None:
        device = self.stream.device
        with torch.cuda.device(device):
            warm = torch.cuda.Stream(device=device)
            warm.wait_stream(self.stream)
            try:
                with torch.cuda.stream(warm):
                    step()
                    with torch.compiler.set_stance("fail_on_recompile"):
                        for _ in range(self.capture_warmups - 1):
                            step()
                self.stream.wait_stream(warm)
                with (
                    torch.compiler.set_stance("fail_on_recompile"),
                    torch.cuda.graph(self.graph, stream=warm),
                ):
                    self.output = step()
            finally:
                self.stream.wait_stream(warm)
        self.capture_count += 1

    def check_stream(self) -> None:
        if torch.cuda.current_stream(self.stream.device) != self.stream:
            raise RuntimeError("CUDA graph slot is bound to its capture stream")


# Each generated wrapper belongs to an exact Inductor executable. Recompiling
# producers can select a different reduction kernel even at the same dtype.
@dataclass
class _BakeState:
    frozen: set[tuple]
    values: dict = field(default_factory=dict)
    pack_scans: bool = True
    packed_sites: set = field(default_factory=set)
    owned_inputs: set[tuple] | None = None
    output_storages: set[tuple] = field(default_factory=set)
    invocations: int = 0
    callables: dict = field(default_factory=dict)


_bake_state: ContextVar[_BakeState] = ContextVar("fixed_graph_bake_state")


def _names(expr: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name)}


def _tensor_names(expr: ast.expr) -> set[str] | None:
    if isinstance(expr, ast.Name):
        return {expr.id}
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "reinterpret_tensor"
        and isinstance(expr.args[0], ast.Name)
        and all(not _names(arg) for arg in expr.args[1:])
    ):
        return {expr.args[0].id}
    return None


def _triton_access(kernel: Any) -> tuple[list[int], list[int]] | None:  # noqa: ANN401
    # Bind to the emitted ABI. Only lift kernels whose pointer uses are direct
    # loads/stores. Pointer escapes, atomics, and opaque effects stay scheduled.
    formals = kernel.fn.arg_names
    pointers = {k for k, t in kernel.triton_meta["signature"].items() if t.startswith("*")}
    tree = ast.parse(textwrap.dedent(kernel.fn.src))
    loads: set[str] = set()
    stores: set[str] = set()
    analyzed = set()
    for expr in ast.walk(tree):
        if not isinstance(expr, ast.Call) or not isinstance(expr.func, ast.Attribute):
            continue
        op = expr.func.attr
        if op.startswith(("atomic", "inline_asm", "device_print", "globaltimer", "clock")):
            return None
        if op not in {"load", "store"} or not expr.args:
            continue
        args = [n for n in ast.walk(expr.args[0]) if isinstance(n, ast.Name) and n.id in pointers]
        (loads if op == "load" else stores).update(n.id for n in args)
        analyzed.update(args)
    refs = {n for n in ast.walk(tree) if isinstance(n, ast.Name) and n.id in pointers}
    if refs != analyzed or not stores or not loads:
        return None
    abi = [name for i, name in enumerate(formals) if i not in kernel.fn.constexprs]
    return [abi.index(k) for k in loads], [abi.index(k) for k in stores]


def _read_only_call(call: ast.Call, namespace: dict) -> bool:
    if isinstance(call.func, ast.Name):
        return call.func.id in {"assert_size_stride", "assert_alignment", "reinterpret_tensor"}
    # Dispatcher schemas expose mutations and returned aliases of custom ops.
    parts = []
    target = call.func
    while isinstance(target, ast.Attribute):
        parts.append(target.attr)
        target = target.value
    if not isinstance(target, ast.Name) or target.id != "torch" or parts[-1:] != ["ops"]:
        return False
    op = namespace["torch"]
    for part in reversed(parts):
        op = getattr(op, part)
    schema = getattr(op, "_schema", None)
    return (
        schema is not None
        and not schema.is_mutable
        and not any(arg.alias_info for arg in schema.returns)
    )


def _private_uses(body: list[ast.stmt], name: str) -> list[tuple[ast.stmt, set[str]]]:
    """Follow simple wrapper aliases, ignoring only shape guards and lifetime ends."""
    names = {name}
    uses = []
    for stmt in body:
        if not names:
            break
        if not names.intersection(_names(stmt)):
            continue
        if isinstance(stmt, ast.Delete):
            names.difference_update(_names(stmt))
        elif (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.value, ast.Name)
            and stmt.value.id in names
            and isinstance(stmt.targets[0], ast.Name)
        ):
            names.add(stmt.targets[0].id)
        elif not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value.func) in {"assert_alignment", "assert_size_stride"}
        ):
            uses.append((stmt, names.copy()))
    # A live alias could escape the device guard into the wrapper return.
    return [] if names else uses


def _pair_private_scans(body: list[ast.stmt], namespace: dict) -> None:  # noqa: C901
    # Prove the fresh reader allocation and H state each have a single consumer.
    # Inductor may reuse the small pole vectors between H and V.
    from .paired_inference import eligible_chunk, paired_hv_inference  # noqa: PLC0415

    def begin(
        poles: list[Tensor],
        real: Tensor,
        imag: Tensor,
        coarse: bool,  # noqa: FBT001
        site: int,
    ) -> Tensor | tuple:
        if eligible_chunk(real, coarse):
            _bake_state.get().packed_sites.add(site)
            return [p.clone() for p in poles], real, imag
        return torch.ops.alphabet.general_hscan_forward.default(poles, real, imag)

    def finish(
        poles: list[Tensor],
        state: Tensor | tuple,
        auxiliary: list[Tensor],
        path: list[Tensor],
        coarse: bool,  # noqa: FBT001
        epsilon: float,
        *,
        precise: bool = True,
        mode: str = "cuda",
    ) -> tuple[Tensor, Tensor]:
        if isinstance(state, tuple):
            return paired_hv_inference(*state, poles, auxiliary, path, coarse, epsilon, precise)
        return torch.ops.alphabet.general_vscan_forward.default(
            poles, state, auxiliary, path, coarse, epsilon, precise=precise, mode=mode
        )

    namespace.update(_va_begin=begin, _va_finish=finish)
    for i, stmt in enumerate(body):
        if isinstance(stmt, ast.With):
            _pair_private_scans(stmt.body, namespace)
        if not _scan_call(stmt, "dense_nhwc_conv2d"):
            continue
        readers = _private_uses(body[i + 1 :], stmt.targets[0].id)
        if len(readers) != 1 or not _scan_call(h := readers[0][0], "general_hscan_forward"):
            continue
        consumers = _private_uses(body[body.index(h) + 1 :], h.targets[0].id)
        if len(consumers) != 1 or not _scan_call(v := consumers[0][0], "general_vscan_forward"):
            continue
        # Both drives must be constant views of the same, privately owned reader.
        drives = [_tensor_names(a) for a in h.value.args[1:]]
        if (
            len(drives) != 2
            or not drives[0]
            or drives[0] != drives[1]
            or not drives[0] <= readers[0][1]
        ):
            continue
        if len(v.value.args) < 5 or not isinstance(v.value.args[4], ast.Constant):
            continue
        if not isinstance(v.value.args[1], ast.Name) or v.value.args[1].id not in consumers[0][1]:
            continue
        # Elide state size/alignment guards only for the opaque paired payload.
        aliases = {h.targets[0].id}
        for j in range(body.index(h) + 1, body.index(v)):
            mid = body[j]
            if (
                isinstance(mid, ast.Assign)
                and isinstance(mid.value, ast.Name)
                and mid.value.id in aliases
            ):
                aliases.add(mid.targets[0].id)
            if isinstance(mid, ast.Expr) and aliases.intersection(_names(mid)):
                name = next(iter(aliases.intersection(_names(mid))))
                guard = ast.parse(f"if not isinstance({name}, tuple): pass").body[0]
                guard.body = [mid]
                body[j] = guard
        h.value.func = ast.Name(id="_va_begin", ctx=ast.Load())
        h.value.args.extend([v.value.args[4], ast.Constant(i)])
        h.value.keywords = []
        v.value.func = ast.Name(id="_va_finish", ctx=ast.Load())


def _scan_call(stmt: ast.stmt, op: str) -> bool:
    return (
        isinstance(stmt, ast.Assign)
        and isinstance(stmt.targets[0], ast.Name)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == f"torch.ops.alphabet.{op}.default"
        and all(k.arg != "mode" or ast.literal_eval(k.value) == "cuda" for k in stmt.value.keywords)
    )


class _ScheduledWrapper:
    def __init__(self, fn: Callable, fixed: set[int]) -> None:
        self.ns = fn.__globals__.copy()
        self.fixed = fixed
        self.static: set[str] = set()
        self.access: dict = {}
        self.lifted = 0
        self.tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        # The memory planner spells reuse and views as assignments. Such
        # outputs must materialize into ordinary scratch, never alias a cache.
        self.aliased: set[str] = set()
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign) and _tensor_names(node.value):
                self.aliased.update(_names(node))
        self.reuses: dict[str, ast.Assign] = {}
        self.scratch: dict[ast.Assign, str] = {}
        self._storage_effects(self.tree.body[0].body)
        self.ident = object()

    def _storage_effects(self, body: list[ast.stmt]) -> None:
        # Distinguish a view/in-place update from a dead allocation reused as
        # a write-only destination. Keep the original scratch for the latter.
        next_write: set[str] = set()
        writes: Counter[str] = Counter()
        clobbered: set[str] = set()
        aliases: Counter[str] = Counter()
        for i in reversed(range(len(body))):
            stmt = body[i]
            if isinstance(stmt, ast.With):
                self._storage_effects(stmt.body)
                continue
            touched = _names(stmt)
            if isinstance(stmt, ast.Assign) and (src := _tensor_names(stmt.value)):
                aliases.update(src)
                lhs = stmt.targets[0]
                after = body[i + 1 : i + 2]
                if (
                    isinstance(lhs, ast.Name)
                    and lhs.id in next_write
                    and after
                    and isinstance(after[0], ast.Delete)
                    and _names(after[0]) == src
                ):
                    self.reuses[next(iter(src))] = stmt
                elif isinstance(lhs, ast.Name):
                    clobbered.add(lhs.id)
            next_write.difference_update(touched)
            call = getattr(stmt, "value", None)
            if not isinstance(call, ast.Call):
                continue
            info = self._access(call)
            if info is None:
                if not _read_only_call(call, self.ns):
                    clobbered.update(_names(call))
                continue
            reads, outputs = info
            destinations = {arg.id for arg in outputs if isinstance(arg, ast.Name)}
            writes.update(destinations)
            read_names = {name for arg in reads for name in _names(arg)}
            next_write.update(destinations - read_names)
        clobbered.update(n for n, count in writes.items() if count > 1)
        clobbered.update(n for n, count in aliases.items() if count > 1)
        self.aliased.update(clobbered)
        for name in clobbered:
            self.reuses.pop(name, None)

    def _access(self, call: ast.Call) -> tuple[list[ast.expr], list[ast.expr]] | None:
        target = call.func
        if not isinstance(target, ast.Attribute) or not isinstance(target.value, ast.Name):
            return None
        if target.attr == "run":
            kernel = self.ns.get(target.value.id)
            if not hasattr(kernel, "triton_meta"):
                return None
            if kernel not in self.access:
                self.access[kernel] = _triton_access(kernel)
            if info := self.access[kernel]:
                reads, writes = info
                pointers = set(reads) | set(writes)
                if max(pointers) < len(call.args) and all(
                    i in pointers or isinstance(arg, ast.Constant)
                    for i, arg in enumerate(call.args)
                ):
                    return [call.args[i] for i in reads], [call.args[i] for i in writes]
        if target.value.id == "extern_kernels" and len(call.keywords) == 1:
            out = call.keywords[0]
            packet = getattr(torch.ops.aten, target.attr, None)
            overload = getattr(packet, "out", None)
            if out.arg == "out" and overload is not None:
                schema = overload._schema  # noqa: SLF001
                writes = [
                    a.name for a in schema.arguments if a.alias_info and a.alias_info.is_write
                ]
                if writes == ["out"] and not any(
                    "nondeterministic" in str(t) for t in overload.tags
                ):
                    return call.args, [out.value]
        return None

    def _launch(self, stmt: ast.Expr, call: ast.Call) -> list[ast.stmt]:
        if isinstance(call.func, ast.Name) and call.func.id in {
            "assert_size_stride",
            "assert_alignment",
        }:
            return [stmt]
        info = self._access(call)
        if info is None:
            if not _read_only_call(call, self.ns):
                self.static.difference_update(_names(call))
            return [stmt]
        reads, writes = info
        deps = [_tensor_names(arg) for arg in reads]
        outputs = [arg.id for arg in writes if isinstance(arg, ast.Name)]
        if len(outputs) != len(writes) or not all(d and d <= self.static for d in deps):
            for arg in writes:
                self.static.difference_update(_names(arg))
            return [stmt]
        self.static.update(outputs)
        key = f"(_va_schedule, {self.lifted})"
        self.lifted += 1
        save = ", ".join(f"_va_snapshot({name})" for name in outputs)
        branch = ast.parse(f"if {key} not in _va_values:\n    _va_values[{key}] = ({save},)").body[
            0
        ]
        branch.body.insert(0, stmt)
        prefix = []
        for i, name in enumerate(outputs):
            if name in self.reuses:
                self.scratch[self.reuses[name]] = name
                prefix.extend(ast.parse(f"_va_scratch_{name} = {name}").body)
            cached = f"_va_values[{key}][{i}]"
            restore = (
                f"{name}.copy_({cached})"
                if name in self.aliased and name not in self.reuses
                else f"{name} = {cached}"
            )
            branch.orelse.extend(ast.parse(restore).body)
        return [*prefix, branch]

    def _block(self, body: list[ast.stmt]) -> list[ast.stmt]:
        result = []
        for stmt in body:
            if isinstance(stmt, ast.With):
                stmt.body = self._block(stmt.body)
            elif isinstance(stmt, ast.Assign):
                lhs = stmt.targets[0]
                if (
                    isinstance(lhs, ast.Tuple)
                    and isinstance(stmt.value, ast.Name)
                    and stmt.value.id == "args"
                ):
                    self.static.update(n.id for i, n in enumerate(lhs.elts) if i in self.fixed)
                else:
                    self.static.difference_update(_names(lhs))
                    if names := _tensor_names(stmt.value):
                        self.static.difference_update(names)
                    elif isinstance(stmt.value, ast.Call) and not _read_only_call(
                        stmt.value, self.ns
                    ):
                        # The allocator or operator may have taken an alias.
                        self.static.difference_update(_names(stmt.value))
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                result.extend(self._launch(stmt, stmt.value))
                continue
            else:
                self.static.difference_update(_names(stmt))
            result.extend(self._reuse(stmt))
        return result

    def _reuse(self, stmt: ast.stmt) -> list[ast.stmt]:
        if not isinstance(stmt, ast.Assign) or stmt not in self.scratch:
            return [stmt]
        source = self.scratch[stmt]
        for n in ast.walk(stmt.value):
            if isinstance(n, ast.Name) and n.id == source:
                n.id = f"_va_scratch_{source}"
        return [stmt, *ast.parse(f"del _va_scratch_{source}").body]

    def build(self) -> Callable:
        fn = self.tree.body[0]
        scheduled = self._block(fn.body)
        if _bake_state.get().pack_scans:
            _pair_private_scans(scheduled, self.ns)
        fn.body = (
            ast.parse(
                "_va_ctx = _va_state.get()\n_va_ctx.invocations += 1\n_va_values = _va_ctx.values"
            ).body
            + scheduled
        )
        self.ns.update(
            _va_state=_bake_state, _va_schedule=self.ident, _va_snapshot=clone_preserve_strides
        )
        exec(  # noqa: S102 -- private copy of Inductor-generated executable code
            compile(ast.fix_missing_locations(self.tree), "<fixed inference schedule>", "exec"),
            self.ns,
        )
        return self.ns[fn.name]


def _compile_baked(gm: torch.fx.GraphModule, examples: list[Tensor]) -> Callable:
    def inner(graph: torch.fx.GraphModule, args: list, **kwargs: Any) -> Callable:  # noqa: ANN401
        artifact = compile_fx_inner(graph, args, **kwargs)
        runner = getattr(artifact, "compiled_fn_runner", None)
        original = artifact.current_callable
        # Keep Inductor's alignment checks and all outer AOT/Dynamo adapters.
        if runner is not None:
            source = runner.call.__func__
        elif original.__closure__ and "model" in original.__code__.co_freevars:
            source = inspect.getclosurevars(original).nonlocals["model"]
        else:
            source = original
        roots = set(kwargs["static_input_idxs"]) - set(artifact.mutated_input_idxs)
        schedule_id = object()

        def specialize(boxed: list) -> Tensor | tuple:
            state = _bake_state.get()
            if state.owned_inputs is not None:
                if artifact.mutated_input_idxs:
                    raise RuntimeError("snapshot graph writes to a captured input")
                if any(
                    isinstance(t, Tensor)
                    and t.numel()
                    and (t.data_ptr(), t.device) not in state.owned_inputs
                    for t in boxed
                ):
                    raise RuntimeError("snapshot graph reads externally owned tensor storage")
            if schedule_id not in state.callables:
                fixed = {
                    i
                    for i in roots
                    if isinstance(boxed[i], Tensor)
                    and (boxed[i].data_ptr(), boxed[i].device) in state.frozen
                }
                fn = _ScheduledWrapper(source, fixed).build()
                state.callables[schedule_id] = fn if runner is None else MethodType(fn, runner)
            result = state.callables[schedule_id](boxed)
            if state.owned_inputs is not None:
                state.output_storages.update(_tensor_storages(tree_leaves(result)))
            return result

        artifact.current_callable = align_inputs_from_check_idxs(
            specialize,
            artifact.inputs_to_check,
            artifact.mutated_input_idxs,
        )
        return artifact

    # Reuse the vanilla FX graph cache, including the original tuned kernels.
    # The slot-local callable must not be serialized by the outer AOT cache.
    with aot_config.patch(enable_autograd_cache=False):
        return compile_fx(gm, examples, inner_compile=inner)


def compile_fixed(model: nn.Module, *, bake_static: bool = False) -> Callable:
    # A disabled compiler can return the original module without raising.
    def forward(x: Tensor) -> Tensor | tuple:
        if not torch.compiler.is_compiling():
            raise RuntimeError("strict replay encountered an uncompiled model invocation")
        return model(x)

    compiled = (
        torch.compile(model, backend=_compile_baked, fullgraph=True, dynamic=False)
        if bake_static
        else torch.compile(forward, mode="default", fullgraph=True, dynamic=False)
    )
    if inductor_config.triton.cudagraphs:
        raise RuntimeError("strict replay requires enabled compilation and external capture")
    return compiled


def generation(model: nn.Module, *, versions: bool) -> tuple:
    return (
        tuple((id(m), m.training) for m in model.modules()),
        tuple(
            (id(t), t.data_ptr(), signature(t), t._version if versions else t.requires_grad)  # noqa: SLF001
            for t in chain(model.parameters(), model.buffers())
        ),
    )


class PreparedCudaGraphInference(FixedGraph):
    """Capture an already prepared eval model. Outputs are owned by default."""

    @torch.no_grad()
    def __init__(
        self,
        model: nn.Module,
        x: Tensor,
        *,
        clone_outputs: bool = True,
        bake_static: bool = True,
        pack_scans: bool = True,
    ) -> None:
        super().__init__(x)
        if any(m.training for m in model.modules()):
            raise RuntimeError("prepare and eval the model before inference capture")
        self.model = model
        self._lock = Lock()
        self.clone_outputs = clone_outputs
        self.x = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)
        self.x.copy_(x)
        self.generation = generation(model, versions=True)
        self.autocast_policy = self._autocast_policy()
        self._baking = _BakeState(
            {(t.data_ptr(), t.device) for t in chain(model.parameters(), model.buffers())},
            pack_scans=pack_scans,
        )
        self._configure_baking()
        compiled = compile_fixed(model, bake_static=bake_static)
        token = _bake_state.set(self._baking)
        try:

            def step() -> Tensor | tuple:
                before = self._baking.invocations
                output = compiled(self.x)
                if bake_static and self._baking.invocations == before:
                    raise RuntimeError("strict replay encountered an uncompiled model invocation")
                return output

            self.capture(step)
        finally:
            _bake_state.reset(token)
            self._baking.callables.clear()
        if generation(model, versions=True) != self.generation:
            raise RuntimeError("model changed during CUDA graph capture; recapture required")

    def _configure_baking(self) -> None:
        pass

    @staticmethod
    def _autocast_policy() -> tuple:
        return (
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            torch.is_autocast_cache_enabled(),
            torch.get_float32_matmul_precision(),
        )

    @property
    def packed_edge_count(self) -> int:
        return len(self._baking.packed_sites)

    @property
    def baked_producer_count(self) -> int:
        return len(self._baking.values)

    @torch.no_grad()
    def __call__(self, x: Tensor) -> Tensor | tuple:
        self.check_stream()
        check_slot(x, self.x)
        if self.autocast_policy != self._autocast_policy():
            raise RuntimeError("CUDA autocast policy changed; recapture required")
        self._validate_generation()
        with self._lock:
            self.x.copy_(x)
            self.graph.replay()
            self.replay_count += 1
            if self.clone_outputs:
                return tree_map_only(Tensor, torch.clone, self.output)
            return self.output

    def _validate_generation(self) -> None:
        if generation(self.model, versions=True) != self.generation:
            raise RuntimeError("model changed since CUDA graph capture; recapture required")


def _tensor_storages(tensors: Iterable) -> set[tuple]:
    return {
        (t.untyped_storage().data_ptr(), t.device)
        for t in tensors
        if isinstance(t, Tensor) and t.numel()
    }


class _PrivateInferenceSlot(PreparedCudaGraphInference):
    def _configure_baking(self) -> None:
        self._baking.owned_inputs = self._baking.frozen | {(self.x.data_ptr(), self.x.device)}

    def _validate_generation(self) -> None:
        # A snapshot publishes a whole captured slot, never updates its tensors.
        pass

    def capture(self, step: Callable[[], Any]) -> None:
        private = _tensor_storages(chain(self.model.parameters(), self.model.buffers(), [self.x]))

        def checked_step() -> Any:  # noqa: ANN401
            self._baking.output_storages.clear()
            output = step()
            if _tensor_storages(tree_leaves(output)) - private - self._baking.output_storages:
                raise RuntimeError("snapshot returns externally owned tensor storage")
            return output

        if self.clone_outputs:
            super().capture(checked_step)
        else:
            # Borrowers can retain or write their outputs. Keep those writes away
            # from model weights, lifted constants, and the graph's private scratch.
            super().capture(lambda: tree_map_only(Tensor, torch.clone, checked_step()))


class PreparedInferenceSnapshot:
    """Own a private copy of a prepared eval model and atomically publish reloads.

    Operators must declare their tensor dependencies. Supply a quiescent,
    prepared eval model while copying. Replay and reload use the capture
    stream. Borrowed results are reusable buffers overwritten on the next call.
    """

    def __init__(
        self,
        model: nn.Module,
        x: Tensor,
        *,
        clone_outputs: bool = True,
        pack_scans: bool = True,
    ) -> None:
        self._options = {"clone_outputs": clone_outputs, "pack_scans": pack_scans}
        self._lock = Lock()
        self._slot = self._capture(model, x)

    def _capture(self, model: nn.Module, x: Tensor) -> _PrivateInferenceSlot:
        before = generation(model, versions=True)
        private = deepcopy(model)

        if _tensor_storages(chain(model.parameters(), model.buffers())) & _tensor_storages(
            chain(private.parameters(), private.buffers())
        ):
            raise RuntimeError("snapshot has caller-owned storage")
        if generation(model, versions=True) != before:
            raise RuntimeError("model changed during snapshot creation")
        return _PrivateInferenceSlot(private, x, **self._options)

    def reload(self, model: nn.Module) -> None:
        """Publish only after the complete replacement has captured successfully."""
        with self._lock:
            self._slot.check_stream()
            if self._slot.autocast_policy != self._slot._autocast_policy():  # noqa: SLF001
                raise RuntimeError("CUDA autocast policy changed; recapture required")
            replacement = self._capture(model, self._slot.x)
            self._slot.stream.synchronize()
            self._slot = replacement

    def __call__(self, x: Tensor) -> Tensor | tuple:
        with self._lock:
            return self._slot(x)

    @property
    def fallback_count(self) -> int:
        return self._slot.fallback_count
