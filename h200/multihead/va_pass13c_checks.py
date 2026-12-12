"""Run both reference implementations and deterministic real-image stability."""
import contextlib
import io
import json
import os
from pathlib import Path
import runpy
import sys
import traceback

import torch
from torchvision import transforms
from PIL import Image
import suite
from va_pass13c_sweep import save


def stability(carry):
    from subset import WNIDS
    if carry:
        from va_v103_stability import gradient_norm
    else:
        from va_pass10_stability import gradient_norm
    transform = transforms.Compose([
        transforms.Resize(256, transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
    train = Path(os.getenv("VA_IMAGE_ROOT", "/app/data/ImageNet-2012/train"))
    labels = torch.linspace(0, len(WNIDS) - 1, 32).long()
    images = []
    for index in labels.tolist():
        file = next(file for file in sorted((train / sorted(WNIDS)[index]).iterdir())
                    if file.suffix.lower() in (".jpeg", ".jpg", ".png"))
        with Image.open(file) as image:
            images.append(transform(image.convert("RGB")))
    x = torch.stack(images).cuda().contiguous(memory_format=torch.channels_last)
    y = labels.cuda()
    equal, active = (gradient_norm(x, y, flag) for flag in (True, False))
    print(json.dumps(dict(images=len(x), ratio=active/equal, active=active, equal=equal)))
    assert active/equal < 2.5


def check(name, action):
    buffer = io.StringIO()
    result = {}
    try:
        with contextlib.redirect_stdout(buffer):
            torch.manual_seed(501)
            action()
            torch.cuda.synchronize()
        result["ok"] = True
    except Exception:
        result.update(ok=False, error=traceback.format_exc()[-1000:])
    values = [json.loads(s) for s in buffer.getvalue().splitlines() if s.startswith("{")]
    result["rows"] = values
    save("check_" + name, result)
    print(name, result.get("error", result["ok"]), len(values), flush=True)


if __name__ == "__main__":
    import va_trig_preflight as trig
    import va_v103_check as linked
    import va_v10_verify as scan
    suite.configure_runtime()
    carry = sys.argv[1] == "carry"
    group = sys.argv[1]
    if not carry:
        check("reference", lambda: (scan.standalone(), scan.late_cases()))
        check("energy", lambda: [trig.energy(seed) for seed in range(725,735)])
        check("init", trig.forward_contract)
    else:
        check("identity", linked.carry_identity)
        check("adjoint", linked.carry_adjoint)
        check("links", lambda: [linked.precision(n,d) for n in (7,14)
                                 for d in (torch.float32,torch.bfloat16)])
        check("carry_init", linked.forward_contract)
    check(group+"_serial", lambda: runpy.run_module("va_v10_serial_reference", run_name="__main__"))
    check(group+"_stability", lambda: stability(carry))
    os.environ["ALPHABET_V10_LIBRARY"] = os.environ["ALPHABET_V10_SERIAL_LIBRARY"]
    check(group+"_energy", lambda: [trig.energy(seed) for seed in range(725,735)])
