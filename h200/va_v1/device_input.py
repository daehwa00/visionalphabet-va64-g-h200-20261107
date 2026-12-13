"""Dedicated augmentation RNG. Keep model Philox and Mixup streams independent."""

import torch
import triton
import triton.language as tl
from .imagenet_gpu_randaugment import GpuRandAugment, N_OPS


@triton.jit
def _normalize(x, y, pixels: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    p = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    for c in tl.static_range(3):
        value = tl.load(x + (b * 3 + c) * pixels + p, mask=p < pixels, other=0).to(
            tl.float32
        )
        mean = (0.485, 0.456, 0.406)
        std = (0.229, 0.224, 0.225)
        tl.store(
            y + (b * pixels + p) * 3 + c,
            (value / 255.0 - mean[c]) / std[c],
            mask=p < pixels,
        )


def prepare(device, ra, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    augment = GpuRandAugment(device, magnitude=ra[1]) if ra else None

    def stage(batch):
        images, targets = batch
        if augment is not None:
            choices = torch.randint(
                N_OPS * 2, (ra[0], len(images)), generator=generator, device=device
            )
            images = augment(images, choices)
        assert images.is_contiguous() and images.dtype == torch.uint8
        x = torch.empty_like(
            images, dtype=torch.float32, memory_format=torch.channels_last
        )
        _normalize[(len(x), triton.cdiv(224 * 224, 512))](images, x, 224 * 224, 512)
        return x, targets

    return stage
