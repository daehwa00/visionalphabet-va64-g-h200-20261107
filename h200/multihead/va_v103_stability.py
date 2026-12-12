"""Evaluate the resolution-dependent initialization against its equal-angle control."""
import json
import torch
from torchvision import datasets, transforms
import recipe
from architecture import early_blocks, late_blocks
from v8_backbone import COHERENT_CARRY as TRIG_RESINIT

def gradient_norm(images, labels, equal_angles):
    torch.manual_seed(501)
    model = recipe.build(TRIG_RESINIT, "cuda", classes=1000).train()
    if equal_angles:
        blocks = [b for _,b,*_ in early_blocks(model)] + [b for _,b in late_blocks(model)]
        with torch.no_grad():
            for block in blocks:
                block.v8_controls.b_raw.copy_(block.v8_controls.d_raw)
    for x,y in zip(images.split(4), labels.split(4), strict=True):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)[0]
            loss = torch.nn.functional.cross_entropy(logits.float(), y, reduction="sum") / len(images)
        loss.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None and g.isfinite().all() for g in gradients)
    return sum(g.double().square().sum() for g in gradients).sqrt().item()

if __name__ == "__main__":
    transform = transforms.Compose([transforms.Resize(256, transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(), transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    from pathlib import Path
    data = datasets.ImageFolder(Path.home()/"data/ImageNet100/train", transform=transform)
    samples = [data[i] for i in torch.linspace(0,len(data)-1,32).long().tolist()]
    images = torch.stack([x for x,_ in samples]).cuda().contiguous(memory_format=torch.channels_last)
    labels = torch.tensor([y for _,y in samples],device="cuda")
    equal = gradient_norm(images, labels, True)
    active = gradient_norm(images, labels, False)
    print(json.dumps(dict(images=len(images),equal_angle_norm=equal,active_norm=active,ratio=active/equal)))
    assert active/equal < 2.5
