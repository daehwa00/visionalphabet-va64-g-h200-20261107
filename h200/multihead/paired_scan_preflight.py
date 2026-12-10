"""Compare paired transport and packed Early lanes with the pinned one-path equation."""

import argparse
import torch

from lorentz import packed_early
from v60_transport import (
    Controller, _packed_diagonal_early, adjoint, allstage_fields, bounded_source,
    diagonal_sweep, directional, in_read_order, in_scan_order, rotate_fields, scan_coefficients, unitary,
)


def reference(controller, centered, positive, direction, axes, coarse, early):
    poles, weights = scan_coefficients(axes)
    features, _ = bounded_source(positive, direction)
    h, v = controller(features).unflatten(-1, (2, 2)).unbind(-2)
    basis = unitary(.5 * controller.axis, global_phase=False, reverse=False)
    inputs = rotate_fields(in_scan_order(centered), adjoint(basis))
    fields = directional(
        lambda reverse: diagonal_sweep(inputs, poles[0], weights[0], h, axes[0][0], 2, reverse),
        lambda source, _x, reverse: diagonal_sweep(source, poles[1], weights[1], v, axes[1][0], 1, reverse),
        coarse=coarse, early=early,
    )
    fields = in_read_order(rotate_fields(fields, basis))
    return (packed_early(fields),) if early else fields


def compare(device):
    generator = torch.Generator(device=device).manual_seed(501)
    peak_forward = peak_gradient = 0.0
    for length in (56, 28, 14, 7):
        shape = (1, length, length, 3, 4)

        def random(shape, scale, grad=False):
            return (scale * torch.randn(shape, generator=generator, device=device)).requires_grad_(grad)

        controller = Controller(3, "diagonal").to(device)
        centered = (random(shape, .05, True), random(shape, .05, True))
        positive = random(shape[:-1], .3, True)
        direction = random((*shape[:-1], 3), .3, True)
        axes = tuple((
            (-.22 + random(shape[-2:], .02)).requires_grad_(),
            random(shape[-2:], .22, True), None, None,
        ) for _ in range(2))
        inputs = (*controller.parameters(), *centered, positive, direction,
                  *(p for axis in axes for p in axis[:2]))
        cases = [(False, False), (False, True)]
        if length % 2 == 0:
            cases.append((True, True))

        for origin in (True, False):
            if not origin:
                with torch.no_grad():
                    for parameter in controller.parameters():
                        parameter.copy_(random(parameter.shape, .15))
            for coarse, early in cases:
                args = controller, centered, positive, direction, axes
                expected = reference(*args, coarse, early)
                actual = ((_packed_diagonal_early(*args, coarse),) if early
                          else allstage_fields(*args, coarse=coarse, early=early))
                if origin:
                    assert all(torch.equal(a.detach().contiguous().view(torch.int32),
                                           b.detach().contiguous().view(torch.int32))
                               for a, b in zip(actual, expected, strict=True))
                upstream = tuple(random(t.shape, .02) for t in expected)
                da = torch.autograd.grad(actual, inputs, upstream)
                de = torch.autograd.grad(expected, inputs, upstream)
                forward = max(float((a.detach() - b.detach()).abs().max())
                              for a, b in zip(actual, expected, strict=True))
                gradient = max(float((a - b).abs().max()) for a, b in zip(da, de, strict=True))
                assert forward < 1e-5 and gradient < 1e-5, (length, coarse, early, forward, gradient)
                peak_forward = max(peak_forward, forward)
                peak_gradient = max(peak_gradient, gradient)
    print(f"{device}: Step-0 bitwise, maximum forward {peak_forward:.8g}, maximum adjoint {peak_gradient:.8g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    compare(torch.device(args.device))
