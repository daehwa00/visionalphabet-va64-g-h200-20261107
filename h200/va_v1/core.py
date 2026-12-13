"""VA model and one static microbatch graph per process."""

import json
from contextlib import nullcontext
from pathlib import Path
import torch
from torch import nn, distributed as dist
from torch.nn.parallel import DistributedDataParallel
import architecture as arch
import recipe
from alphabet.memory_backbone import SwiGLU
from alphabet.va_tile_selection import shape_scope

RECIPES = json.loads(Path(__file__).with_name("recipes_b2048.json").read_text())


class DropPath(nn.Module):
    def __init__(self, rate):
        super().__init__()
        self.keep = 1 - rate

    def forward(self, x):
        if not self.training or self.keep == 1:
            return x
        mask = x.new_empty((len(x),) + (1,) * (x.ndim - 1))
        return x * mask.bernoulli_(self.keep).div_(self.keep)


class StochasticFusion(SwiGLU):
    def _update(self, x, normalized):
        y = super()._update(x, normalized)
        if not self.training:
            return y
        return x + self.drop(y - x)


def build(cfg, classes=1000):
    c = tuple(cfg["widths"])
    a, b, d, e = cfg["output_depths"]
    geometry = arch.Geometry(c, tuple(2 * i for i in c), (a + 1, b, d, e - 1))
    model = arch.build_model(classes, geometry, cfg["polar_bottleneck"])
    layers = []
    for stage, key in enumerate(("56", "28", "14", "7")):
        if stage:
            layers.append(
                getattr(model.backbone, f"stage{stage}").augmented.post_fusion
            )
        layers.extend(
            block.post_fusion for block in arch.stage_blocks(model.backbone, key)
        )
    assert len(layers) == sum(cfg["output_depths"])
    for i, layer in enumerate(layers):
        rate = cfg["drop_path"] * i / (len(layers) - 1)
        if rate:
            layer.__class__ = StochasticFusion
            layer.drop = DropPath(rate)
    return model.to(device="cuda", memory_format=torch.channels_last)


def batch(n):
    x = torch.randn(n, 3, 224, 224, device="cuda").contiguous(
        memory_format=torch.channels_last
    )
    y = torch.arange(n, device="cuda") % 100
    return (
        x,
        y,
        y.clone(),
        torch.ones((), device="cuda"),
        torch.zeros((), device="cuda"),
    )


class Engine:
    def __init__(self, model, cfg, n, accum, bf16=True):
        self.accum, self.clip, self.bf16 = accum, cfg["grad_clip"], bf16
        self.raw = model.train()
        self.rms = model.classifier.affine.standardizer
        self.rms.momentum = 1 - (1 - self.rms.momentum) ** (1 / accum)
        self.ddp = dist.is_initialized()
        self.model = model
        self.opt = recipe.build_optimizer(model)
        for g in self.opt.param_groups:
            if g["name"] == "standard":
                g["weight_decay"] = cfg["weight_decay"]
        self.params = list(model.parameters())
        self.slot = batch(n)
        self.reductions = self.skipped = 0

    def _step(self):
        x, *target = self.slot
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            self.logits = self.runtime(x)[0]
            self.loss = recipe.objective(self.logits, *target)
        (self.loss / self.accum).backward()

    def capture(self):
        # Capture accumulation into persistent .grad storage. Python DDP hooks
        # don't run on replay, so reduce the flat gradient explicitly at commit.
        from torch._functorch import config
        from torch._inductor.compile_fx import compile_fx
        from alphabet.training_compiler import Even42StemMap, _Even42MatrixExpLowering

        config.backward_pass_autocast = "off"
        torch._dynamo.config.optimize_ddp = False
        (stem,) = (
            layer for layer in self.raw.modules() if isinstance(layer, Even42StemMap)
        )
        lowering = _Even42MatrixExpLowering(stem.base.shape[0])

        def backend(graph, inputs):
            return compile_fx(
                graph, inputs, config_patches={"post_grad_custom_post_pass": lowering}
            )

        compiled = torch.compile(
            self.raw, backend=backend, fullgraph=True, dynamic=False
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        # Construct the reducer on the capture stream to avoid legacy-stream waits.
        with torch.cuda.stream(stream):
            if self.ddp:
                self.model = DistributedDataParallel(
                    compiled,
                    device_ids=[torch.cuda.current_device()],
                    broadcast_buffers=False,
                )
                self.runtime = self.model
            else:
                self.runtime = compiled
        with (
            torch.cuda.stream(stream),
            torch.autograd.set_multithreading_enabled(False),
            shape_scope(self.raw, self.slot[0]),
            self.model.no_sync() if self.ddp else nullcontext(),
        ):
            saved = [t.clone() for t in self.rms.buffers()]
            for _ in range(3):
                self._step()
                self.opt.zero_grad(set_to_none=False)
            assert all(p.grad is not None for p in self.params)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._step()
            self.opt.zero_grad(set_to_none=False)
            for t, v in zip(self.rms.buffers(), saved):
                t.copy_(v)
        torch.cuda.current_stream().wait_stream(stream)
        self.breaks = sum(torch._dynamo.utils.counters["graph_break"].values())
        assert not self.breaks

    def micro_step(self, data, index):
        skip = self.ddp and index < self.accum - 1
        with self.model.no_sync() if skip else nullcontext():
            self.skipped += int(skip)
            for slot, t in zip(self.slot, data):
                slot.copy_(t, non_blocking=True)
            self.graph.replay()
        return self.loss.detach()

    def opt_step(self, check_finite=False):
        if self.ddp:
            grads = [p.grad for p in self.params] + [self.rms.running_ms]
            flat = torch._utils._flatten_dense_tensors(grads)
            dist.all_reduce(flat)
            flat.div_(dist.get_world_size())
            torch._foreach_copy_(
                grads, torch._utils._unflatten_dense_tensors(flat, grads)
            )
            self.reductions += 1
        norm = nn.utils.clip_grad_norm_(self.params, self.clip, foreach=True)
        if check_finite:
            from .safety import require_all

            require_all(
                norm.isfinite() & self.rms.running_ms.isfinite().all(), "nonfinite_grad"
            )
        self.opt.step()
        self.opt.zero_grad(set_to_none=False)
        return norm
