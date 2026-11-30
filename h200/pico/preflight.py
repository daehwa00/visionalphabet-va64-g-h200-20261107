# ruff: noqa: SLF001
"""Check the H200 NR4 operator and seed-501 model before touching the dataset."""

from time import perf_counter
from unittest.mock import patch

import torch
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


def verify_model() -> None:
    torch.manual_seed(501)
    model = build(stage4_feature_nr4_correlation=True).to("cuda")
    if sum(p.numel() for p in model.parameters()) != 1_446_088:
        raise RuntimeError("Unexpected pico-v11 parameter count")
    blocks = [
        name for name, block in model.named_modules()
        if getattr(block, "feature_nr4_correlation", False)
    ]
    if model.backbone.descriptor_dim != 512 or blocks != ["backbone.same_resolution_blocks.7"]:
        raise RuntimeError("Unexpected pico-v11 descriptor or NR4 block placement")
    model = prepare_model(model, {"channels_last": True}).train()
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
    if any(grad is None for grad in gradients):
        raise RuntimeError("Missing gradient in the compiled pico-v11 model")
    if not torch.stack([loss.isfinite(), *(g.isfinite().all() for g in gradients)]).all().item():
        raise RuntimeError("Nonfinite loss or gradient in the compiled pico-v11 model")


def main() -> None:
    start = perf_counter()
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or "H200" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Option B preflight requires an H200 with BF16 support")
    apply_gpu_policy(allow_fp8=False, overwrite=True)
    # The reference's complex einsum uses batched matmul. TF32 would make this
    # a comparison of different precisions rather than an FP32 parity check.
    torch.set_float32_matmul_precision("highest")
    verify_operator(torch.float32, 5, 7, 13)
    verify_operator(torch.bfloat16, 7, 7, 64)
    print("Option B FP32/BF16 Triton operator parity passed", flush=True)  # noqa: T201
    torch.set_float32_matmul_precision("high")
    verify_model()
    torch.cuda.synchronize()
    print(f"Option B preflight passed in {perf_counter() - start:.1f}s", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
