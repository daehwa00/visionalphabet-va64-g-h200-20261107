"""Verify the packed Early CUDA forward and adjoints before training."""
import torch

from architecture import DIAGONAL, build_model, early_blocks
from lorentz import generators
from v60_compact import _compact, reference as packed_reference
from v60_transport import compact_inputs


def run(device):
    cases = []
    model = build_model(DIAGONAL).to(device)
    generator = torch.Generator(device=device).manual_seed(501)
    for tag, block, coarse, heads in early_blocks(model)[:4]:
        length = 56 if heads == 8 else 28
        ref_layer = block.quadrant_path_mode_combiner if coarse else block.path_collapse
        controller = block.v60_transport
        scan = block if coarse else block.pole_scan
        drive = (.11 * torch.randn((1, length, length, heads * 8), device=device, generator=generator)).bfloat16()
        gain = 1 + .05 * torch.randn((1, length, length, heads * 2), device=device, generator=generator)
        eps = ref_layer.channel_rms_epsilon
        for origin in (True, False):
            with torch.no_grad():
                if not origin:
                    for w in (*controller.parameters(), *ref_layer.parameters()):
                        w.add_(.03 * torch.randn(w.shape, device=device, generator=generator))
                args = compact_inputs(controller, drive, gain,
                                      generators(scan, early=True, full_carrier=True), ref_layer)
            args = tuple(x.detach().requires_grad_() for x in args)
            actual = _compact(drive, *args, eps, coarse)
            reference = packed_reference(*args, eps, coarse, drive.dtype)
            upstream = (.01 * torch.randn(actual.shape, device=device, generator=generator)).to(actual.dtype)
            a = torch.autograd.grad(actual, args, upstream)
            b = torch.autograd.grad(reference, args, upstream)
            grad = max(float((x - y).abs().max()) for x, y in zip(a, b, strict=True))
            difference = (actual.detach().float() - reference.detach().float()).abs()
            fwd = float(difference.max())
            ulp = None
            if actual.dtype == torch.bfloat16:
                magnitude = reference.detach().abs().contiguous()
                next_value = (magnitude.view(torch.int16) + 1).view(torch.bfloat16)
                ulp = bool((difference <= next_value.float() - magnitude.float()).all())
            bits = torch.int32 if coarse else torch.int16
            origin_bitwise = torch.equal(actual.detach().contiguous().view(bits),
                                         reference.detach().contiguous().view(bits))
            if not (fwd < 1e-5 and grad < 1e-5 and (origin_bitwise or not origin)
                    and (ulp is None or ulp)):
                raise RuntimeError(f"Native adjoint parity failed at {tag}, origin={origin}: "
                                   f"forward={fwd}, adjoint={grad}, bitwise={origin_bitwise}, BF16={ulp}")
            cases.append(dict(block=tag, origin=origin, bitwise=origin_bitwise,
                              forward=fwd, adjoint=grad, bf16_one_ulp=ulp))
    return dict(status="PASS", cases=cases)
