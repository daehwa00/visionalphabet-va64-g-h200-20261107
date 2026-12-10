"""Verify the packed Early CUDA forward and adjoints before training."""
import math

import torch

from alphabet.nambu_readout import components

from architecture import DIAGONAL, build_model, early_blocks
from lorentz import generators
from transport import add, matrix_product, mul
from v60_compact import (
    _compact, basis_entries, hermitian, horizontal_operands, reference as packed_reference, vertical_operands,
)
from v60_paired_cuda import paired_reference
from v60_transport import compact_inputs


ADJOINT_NAMES = ("direction", "positive", "gain", "factors", "basis", "poles", "weights")


def fp64_reference(direction, positive, gain, factors, basis, poles, weights, eps, coarse, dtype):
    """Evaluate the ordered packed equations in float64 at the production BF16 cast boundaries."""
    x_factors, y_factors = factors.unbind(-2)
    x_poles, y_poles = poles.unbind(0)
    horizontal = paired_reference(
        *horizontal_operands(direction, positive, gain, x_factors, basis, x_poles), 2, False)
    vertical = paired_reference(*vertical_operands(*horizontal, y_factors, y_poles), 1, coarse)
    frame = basis_entries(basis)
    field = tuple(zip(*(plane.movedim(0, 3).unbind(-1) for plane in vertical), strict=True))
    left, right = matrix_product(frame, field, 2), hermitian(frame)

    def entry(row, column):
        return add(mul(left[2 * row], right[column]), mul(left[2 * row + 1], right[column + 2]))

    upper, cross, lower = entry(0, 0), entry(0, 1), entry(1, 1)
    real = torch.stack((upper[0], cross[0]), -1).flatten(-2)
    imag = torch.stack((lower[0], cross[1]), -1).flatten(-2)
    packed = torch.cat((real, imag), -1).to(dtype).double()
    modes = weights.size(-1)
    ore = weights[18:34].T.reshape(modes, 4, 4)
    oim = weights[34:50].T.reshape(modes, 4, 4)
    vacuum = tuple(weights[16:18].unbind(0))
    _, _, _, (lr, li), (qr, qi) = components(
        packed, (), (weights[:4], weights[4:8], ore, oim), (weights[8:12], weights[12:16]),
        vacuum, (weights[50:54], weights[54:58], weights[58:62]), eps, False,
    )
    result = torch.cat(((lr + vacuum[0]) + qr, (li + vacuum[1]) + qi), -1)
    return result if coarse else result.to(dtype)


def measure(native, reference, oracle):
    difference = float((native - reference).abs().max())
    return dict(max_abs=difference, max_rel=difference / max(1., float(reference.abs().max())),
                native_oracle=float((native.double() - oracle).abs().max()),
                reference_oracle=float((reference.double() - oracle).abs().max()))


def packed_weight_equivalence(metrics):
    oracle_ceiling = 1.25 * max(metrics["reference_oracle"], 1e-5)
    return dict(native_vs_fp64=metrics["native_oracle"], pytorch_vs_fp64=metrics["reference_oracle"],
                fp64_ceiling=oracle_ceiling, normalized_native_vs_pytorch=metrics["max_rel"],
                absolute_native_vs_pytorch=metrics["max_abs"],
                passed=(metrics["native_oracle"] <= oracle_ceiling
                        and metrics["max_rel"] <= 5e-5 and metrics["max_abs"] <= 1e-4))


def native_case_passes(forward, strict_adjoint, weights, oracle_finite, origin, bf16_one_ulp):
    # Origin keeps the FP32 numerical bound on device. Bitwise equality is reported separately.
    forward_passed = forward <= 1e-5 and (origin or bf16_one_ulp is None or bf16_one_ulp)
    return forward_passed and strict_adjoint <= 1e-5 and weights["passed"] and oracle_finite


def run(device, *, report=None):
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        return _run(device, report=report)
    finally:
        torch.set_float32_matmul_precision(precision)


def _run(device, *, report):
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
            fp64 = tuple(x.detach().double().requires_grad_() for x in args)
            exact = fp64_reference(*fp64, eps, coarse, drive.dtype)
            oracle = torch.autograd.grad(exact, fp64, upstream.to(exact.dtype))
            gradients = {name: measure(x, y, z) for name, x, y, z in
                         zip(ADJOINT_NAMES, a, b, oracle, strict=True)}
            grad = max(row["max_abs"] for row in gradients.values())
            strict_grad = max(gradients[name]["max_abs"] for name in ADJOINT_NAMES if name != "weights")
            weights = packed_weight_equivalence(gradients["weights"])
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
            oracle_finite = all(math.isfinite(value) for row in gradients.values() for value in row.values())
            passed = native_case_passes(fwd, strict_grad, weights, oracle_finite, origin, ulp)
            case = dict(block=tag, origin=origin, bitwise=origin_bitwise, forward=fwd,
                        adjoint=grad, strict_adjoint=strict_grad, bf16_one_ulp=ulp, gradients=gradients,
                        packed_weights=weights, passed=passed)
            if report is not None:
                report(case)
            if not passed:
                raise RuntimeError(f"Native adjoint parity failed at {tag}, origin={origin}: "
                                   f"forward={fwd}, strict adjoint={strict_grad}, packed weights={weights}, "
                                   f"bitwise={origin_bitwise}, BF16={ulp}")
            cases.append(case)
    return dict(status="PASS", cases=cases)
