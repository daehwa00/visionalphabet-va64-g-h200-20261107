"""Measure feedback sensitivity against the same real-image RAW objective."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from torchvision import datasets, transforms

from architecture import WAVEFRONT_VARIANTS, early_blocks, late_blocks
import recipe


def run(images, labels, device, b, d, cap_b, cap_d):
    model = recipe.build(WAVEFRONT_VARIANTS[2], device).train()
    maxima = {}
    handles = []
    blocks = [(tag, block) for tag, block, *_ in early_blocks(model)] + list(late_blocks(model))
    with torch.no_grad():
        for tag, block in blocks:
            control = block.v8_controls
            control.b_max, control.d_max = cap_b, cap_d
            control.b_raw.fill_(math.atanh(b / cap_b))
            control.d_raw.fill_(math.atanh(d / cap_d))
            control.phi.fill_(0.23)
            control.tau_raw.fill_(math.log(math.expm1(0.75)))
            def record(module, args, output, tag=tag):
                value = output[0] if isinstance(output, tuple) else output
                maxima[tag] = max(maxima.get(tag, 0), value.detach().abs().max().item())
            handles.append(block.register_forward_hook(record))
    for sample, target in zip(images.split(4), labels.split(4), strict=True):
        logits = model(sample.contiguous(memory_format=torch.channels_last))[0]
        assert logits.isfinite().all()
        (F.cross_entropy(logits.float(), target, reduction="sum") / labels.numel()).backward()
    for handle in handles:
        handle.remove()
    assert len(maxima) == 14 and all(math.isfinite(value) for value in maxima.values())
    grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
    assert all(g.isfinite().all() for g in grads)
    norm = sum(g.double().square().sum() for g in grads).sqrt().item()
    return dict(b=b, d=d, b_max=cap_b, d_max=cap_d, max_activation=max(maxima.values()), preclip_grad_norm=norm, maxima=maxima)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-root", type=Path, default=Path("/home/qai/data/ImageNet100_ext4/train"))
    args = ap.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    transform = transforms.Compose((
        transforms.Resize(256, transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
    ))
    dataset = datasets.ImageFolder(args.dataset_root, transform=transform)
    indices = torch.linspace(0, len(dataset) - 1, 32).long().tolist()
    pairs = [dataset[i] for i in indices]
    images = torch.stack([image for image, _ in pairs]).to(device)
    labels = torch.tensor([target for _, target in pairs], device=device)
    baseline = run(images, labels, device, 0., 0., .5, .25)
    attempt = run(images, labels, device, .35, .15, .5, .25)
    ratio = attempt["preclip_grad_norm"] / baseline["preclip_grad_norm"]
    print(json.dumps(dict(baseline=baseline, active=attempt, ratio=ratio, images=32)), flush=True)
    if ratio > 10:
        fallback = run(images, labels, device, .175, .075, .25, .125)
        print(json.dumps(dict(fallback=fallback, ratio=fallback["preclip_grad_norm"] /
                              baseline["preclip_grad_norm"])), flush=True)


if __name__ == "__main__":
    main()
