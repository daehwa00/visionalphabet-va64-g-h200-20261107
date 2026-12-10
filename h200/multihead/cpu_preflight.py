"""Run the model and gradient checks with a CPU-only Triton import shim."""

import argparse
import sys
from types import ModuleType

import torch
from torch._dynamo.utils import counters
from torch._inductor import compile_fx  # Load CPU Inductor before CUDA-only decorators.


def install_cpu_import_shim():
    if torch.cuda.is_available():
        raise RuntimeError("This preflight is for the Mac CPU")
    names = ("triton", "triton.language", "triton.language.extra",
             "triton.language.extra.cuda", "triton.language.extra.cuda.libdevice",
             "triton.language.extra.libdevice")
    for name in names:
        module = ModuleType(name)
        from importlib.machinery import ModuleSpec
        module.__spec__ = ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = module
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], leaf, module)
    sys.modules["triton"].jit = lambda fn: fn
    sys.modules["triton.language"].constexpr = lambda value: value


def main():
    install_cpu_import_shim()
    import recipe
    from architecture import SCALED, WAVEFRONT_VARIANTS
    from v8_model_verify import origin

    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=WAVEFRONT_VARIANTS)
    parser.add_argument("--origin", action="store_true")
    args = parser.parse_args()
    device = torch.device("cpu")
    torch.set_num_threads(1)
    if args.origin:
        origin(device, require=True)
        return
    torch.manual_seed(812)
    model = recipe.build(args.variant, device).train()
    for classes in (100, 1000):
        counted = model if classes == 100 else recipe.build(args.variant, device, classes)
        params = sum(p.numel() for p in counted.parameters())
        baseline = sum(p.numel() for p in recipe.build(SCALED, device, classes).parameters())
        controls = sum(p.numel() for n, p in counted.named_parameters() if ".v8_controls." in n)
        assert params == baseline + controls
        print("parameters", args.variant, classes, params, "controls", controls, flush=True)
    optimizer = recipe.build_optimizer(model)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    counters.clear()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        source = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
        loss = torch.nn.functional.cross_entropy(compiled(source)[0], torch.tensor([0, 1]))
        loss.backward()
        missing, nonfinite, zero = [], [], []
        for name, value in model.named_parameters():
            if not value.requires_grad:
                continue
            grad = value.grad
            if grad is None:
                missing.append(name)
            elif not grad.isfinite().all():
                nonfinite.append(name)
            elif not grad.count_nonzero() or (".v8_controls." in name and (grad == 0).any()):
                zero.append(name)
        breaks = sum(counters["graph_break"].values())
        print("backward", args.variant, step + 1, "loss", loss.item(), "breaks", breaks,
              "missing", missing, "nonfinite", nonfinite, "zero", zero, flush=True)
        assert loss.isfinite() and not breaks and not missing and not nonfinite
        if step == 1:
            assert not zero
        optimizer.step()


if __name__ == "__main__":
    main()
