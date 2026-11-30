# ruff: noqa: SLF001
"""Check the pico-v11 seed and crop recipe before touching the dataset."""

import argparse
from time import perf_counter
from unittest.mock import patch

import torch
from alphabet_model_builder import parse_nr4_feature_stages
from imagenet100_data_runtime import transforms_for_imagenet100
from train import build
from va_imagenet100_runtime import prepare_model

from alphabet import terminal_imaginary_correlation as nr4
from alphabet.gpu_policy import apply_gpu_policy


def verify_operator(dtype: torch.dtype, height: int, width: int, modes: int) -> None:
    generator = torch.Generator(device="cuda").manual_seed(27)
    drive = torch.randn(2, height, width, modes * 2, generator=generator, device="cuda")
    drive = drive.to(dtype).requires_grad_()
    pole_x, pole_y = (
        tuple(
            (0.25 * torch.randn(1, 1, 1, modes, generator=generator, device="cuda"))
            .to(dtype)
            .requires_grad_()
            for _ in range(4)
        )
        for _ in range(2)
    )
    inputs = (drive, *pole_x, *pole_y)
    upstream = torch.randn(
        2, width, height, 4, modes, 2, generator=generator, device="cuda",
    ).transpose(1, 2)
    expected = nr4._pointwise_nr4_correlation_reference(pole_x, pole_y, drive)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    with (
        patch.object(nr4, "_pointwise_nr4_correlation", wraps=nr4._pointwise_nr4_correlation) as op,
        patch.object(
            nr4,
            "_pointwise_nr4_correlation_backward",
            wraps=nr4._pointwise_nr4_correlation_backward,
        ) as adjoint,
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16),
    ):
        actual = nr4.pointwise_nr4_correlation(pole_x, pole_y, drive)
        actual_grads = torch.autograd.grad(actual, inputs, upstream)
        op.assert_called_once()
        adjoint.assert_called_once()
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    rtol, atol = (8e-3, 5e-5) if dtype == torch.bfloat16 else (3e-5, 3e-6)
    for grad, reference in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(grad, reference, rtol=rtol, atol=atol)


def verify_model(stages: tuple[int, ...]) -> None:
    torch.manual_seed(501)
    model = build(nr4_feature_stages=stages)
    if sum(p.numel() for p in model.parameters()) != 1_446_088:
        raise RuntimeError("Unexpected pico-v11 parameter count")
    blocks = [
        name for name, block in model.named_modules()
        if getattr(block, "feature_nr4_correlation", False)
    ]
    expected_blocks = set()
    if 3 in stages:
        expected_blocks.add("backbone.same_resolution_blocks.14")
        expected_blocks.update(f"backbone.extra_same_resolution_blocks.14.{i}" for i in range(4))
    if 4 in stages:
        expected_blocks.add("backbone.same_resolution_blocks.7")
    if model.backbone.descriptor_dim != 512 or set(blocks) != expected_blocks:
        raise RuntimeError("Unexpected pico-v11 descriptor or NR4 block placement")
    if not stages:
        return
    model = prepare_model(model.to("cuda"), {"channels_last": True}).train()
    # Exercise Dynamo and the AOT backward without a cold full-model Inductor build.
    # The triton_op kernels still execute on CUDA in the AOT graphs.
    compiled = torch.compile(model, backend="aot_eager", fullgraph=True, dynamic=False)
    inputs = torch.randn(2, 3, 224, 224, device="cuda")
    inputs = inputs.contiguous(memory_format=torch.channels_last)
    targets = torch.tensor([1, 2], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = compiled(inputs)[0]
        loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if len(gradients) != 191 or any(grad is None for grad in gradients):
        raise RuntimeError("Expected 191 gradients in the compiled pico-v11 model")
    checks = [loss.isfinite(), *(g.isfinite().all() & g.ne(0).any() for g in gradients)]
    if not torch.stack(checks).all().item():
        raise RuntimeError("Nonfinite loss or nonfinite/zero gradient in compiled pico-v11")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nr4-feature-stages", type=parse_nr4_feature_stages, default=())
    parser.add_argument("--rrc-scale-min", type=float, choices=(0.40,), required=True)
    args = parser.parse_args()
    stages = args.nr4_feature_stages
    start = perf_counter()
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or "H200" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Pico-v11 preflight requires an H200 with BF16 support")
    train_transform, _ = transforms_for_imagenet100(rrc_scale_min=args.rrc_scale_min)
    if train_transform.transforms[0].scale != (0.40, 1.0):
        raise RuntimeError("Expected RandomResizedCrop scale (0.40, 1.0)")
    if stages:
        apply_gpu_policy(allow_fp8=False, overwrite=True)
        # Keep the FP32 reference matmul at IEEE precision for operator parity.
        torch.set_float32_matmul_precision("highest")
        verify_operator(torch.float32, 5, 7, 13)
        for stage, resolution in ((3, 14), (4, 7)):
            if stage in stages:
                verify_operator(torch.bfloat16, resolution, resolution, 64)
        print(f"NR4 FP32/BF16 Triton parity passed for stages {stages}", flush=True)  # noqa: T201
        torch.set_float32_matmul_precision("high")
    verify_model(stages)
    if stages:
        torch.cuda.synchronize()
    print(f"Pico-v11 preflight passed in {perf_counter() - start:.1f}s", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
