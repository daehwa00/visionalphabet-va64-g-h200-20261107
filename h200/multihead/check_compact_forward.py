"""Exercise the compact forward arithmetic and all four output quadrants on Mac CPU."""

import ctypes
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch

from alphabet.nambu_readout import EarlyBogoliubovNambuReadout, apply, coefficients
from lorentz import CENTER, source_entries
from v60_transport import (Controller, _packed_diagonal_early, bounded_source, controls,
                           scan_coefficients, unitary)


@torch.no_grad()
def check(run):
    rng = torch.Generator().manual_seed(501)
    torch.set_num_threads(2)
    codes = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    positive_table = torch.nn.functional.softplus(codes.float() + CENTER)
    peak_output_error = 0.
    for length, heads in ((56, 16), (28, 32)):
        modes = 2 * heads
        layer = EarlyBogoliubovNambuReadout(modes, rng)
        controller = Controller(heads, "diagonal")
        drive = (.15 * torch.randn(1, length, length, 4 * heads, generator=rng)).bfloat16()
        gain = torch.ones(1, length, length, heads)
        axes = tuple((
            -.25 + .02 * torch.randn(heads, 4, generator=rng),
            .12 * torch.randn(heads, 4, generator=rng), None, None,
        ) for _ in range(2))

        def invoke(coarse, ctrl, reference_controls=None):
            poles, weight = scan_coefficients(axes)
            poles = torch.stack(tuple(torch.stack((*a, *w)) for a, w in zip(poles, weight, strict=True)))
            basis = unitary(.5 * ctrl.axis, global_phase=False, reverse=False)
            basis = torch.stack(tuple(v for entry in basis for v in entry), -1)
            cap = torch.stack(tuple((math.log(.995) - a[..., :2].amax(-1)).clamp(0, 1.5)
                                    for a, *_ in axes))
            ar, ai, ore, oim = layer.observable_parameters()
            weights = torch.cat((ar, ai, layer.conj_anchor_re, layer.conj_anchor_im,
                layer.vacuum_re[None], layer.vacuum_im[None], ore.flatten(1).T, oim.flatten(1).T,
                *coefficients(layer.bogoliubov_re, layer.bogoliubov_im)))
            width = length // 2 if coarse else length
            packed = torch.empty(1, width, width, 4, 2 * modes, dtype=torch.bfloat16)
            projection = torch.empty_like(packed, dtype=torch.float32)
            output = torch.empty(1, width, width, 2 * modes)
            args = (drive, gain, positive_table, ctrl.weight, ctrl.bias, cap, basis, poles, weights,
                    packed, projection, output)
            assert all(value.is_contiguous() for value in args)
            pointers = tuple(ctypes.c_void_p(value.data_ptr()) for value in args)
            override = reference_controls.data_ptr() if reference_controls is not None else None
            run(length, heads, coarse, *pointers[:-3], override, layer.channel_rms_epsilon, *pointers[-3:])
            return packed, projection, output

        for origin in (True, False):
            if not origin:
                for param in controller.parameters():
                    param.normal_(std=.08, generator=rng)
                layer.obs_rho_raw.normal_(std=.1, generator=rng)
                layer.bogoliubov_re.normal_(std=.03, generator=rng)
                layer.bogoliubov_im.normal_(std=.03, generator=rng)
            for coarse in (False, True):
                projected, pre_round, output = invoke(coarse, controller)
                want = _packed_diagonal_early(controller, *reference_source(drive, gain), axes, coarse)
                projected_reference = want.bfloat16()
                expected = apply(layer, projected_reference, fuse_with_producer=True)
                # Evaluate the port's observable independently of transport rounding.
                same_input = apply(layer, projected, fuse_with_producer=True)
                mismatch = float((projected.float() - projected_reference.float()).abs().max())
                fp32_error = float((pre_round - want).abs().max())
                readout = float((output - same_input).abs().max())
                end_to_end = float((output - expected).abs().max())
                if origin:
                    assert torch.equal(projected.view(torch.int16), projected_reference.view(torch.int16))
                    assert torch.equal(output.view(torch.int32), expected.view(torch.int32))
                peak_output_error = max(peak_output_error, end_to_end)
                print(f"L={length} coarse={coarse} origin={origin} fp32={fp32_error:.8g} packed={mismatch:.8g} "
                      f"observable={readout:.8g} end_to_end={end_to_end:.8g}", flush=True)
                assert fp32_error < 1e-5 and readout < 1e-5
                if end_to_end >= 1e-5:
                    _, positive, direction = reference_source(drive, gain)
                    features, _ = bounded_source(positive, direction)
                    h, v = controller(features).unflatten(-1, (2, 2)).unbind(-2)
                    compact = []
                    for raw, axis in zip((h, v), axes, strict=True):
                        xi, angle, _ = controls(raw, axis[0])
                        compact.extend((xi.exp(), (-xi).exp(), angle.cos(), angle.sin()))
                    _, shadow, shadow_output = invoke(coarse, controller, torch.stack(compact, -1))
                    print(f"  with reference controls: fp32={float((shadow - want).abs().max()):.8g} "
                          f"end_to_end={float((shadow_output - expected).abs().max()):.8g}", flush=True)
    if peak_output_error >= 1e-5:
        raise SystemExit(f"Compact BF16 end-to-end parity failed: maximum error {peak_output_error:.8g}")


def reference_source(drive, gain):
    centered, (positive, _, _, direction), _ = source_entries(drive, gain, None)
    return centered, positive, direction


def adjoints(run):
    rng = torch.Generator().manual_seed(997)
    maximum = 0.
    for _ in range(32):
        values = torch.randn(5, 2, generator=rng).requires_grad_()
        incoming = torch.randn(2, generator=rng)
        gradients = torch.empty_like(values)
        basis = torch.randn(2, 2, 2, generator=rng).requires_grad_()
        state = torch.randn(2, 2, 2, generator=rng).requires_grad_()
        projection_incoming = torch.randn(4, generator=rng)
        projection_gradients = torch.empty(2, 2, 2, 2)
        args = (values, incoming, gradients, basis, state, projection_incoming, projection_gradients)
        run(*(ctypes.c_void_p(x.data_ptr()) for x in args))

        pole, weight, factor, previous, source = torch.view_as_complex(values).unbind()
        output = torch.view_as_real((pole * factor) * previous + weight * source)
        expected, = torch.autograd.grad(output, values, incoming)
        frame, physical = map(torch.view_as_complex, (basis, state))
        result = frame @ physical @ frame.mH
        observable = torch.stack((result[0, 0].real, result[0, 1].real, result[1, 1].real, result[0, 1].imag))
        expected_projection = torch.stack(torch.autograd.grad(observable, (basis, state), projection_incoming))
        maximum = max(maximum, float((expected - gradients).abs().max()),
                      float((expected_projection - projection_gradients).abs().max()))
    assert maximum < 1e-5
    print(f"Local recurrence and projection adjoint error {maximum:.8g}", flush=True)


def observable_adjoint(run):
    rng = torch.Generator().manual_seed(991)
    peak = 0.
    for modes in (32, 64):
        source = (.4 * torch.randn(4, modes, 2, generator=rng)).bfloat16()
        weights = (.1 * torch.randn(62, modes, generator=rng)).requires_grad_()
        with torch.no_grad():
            weights[50:54].add_(1.)
        upstream = .1 * torch.randn(modes, 2, generator=rng)
        dx, dw = torch.empty_like(source, dtype=torch.float32), torch.empty_like(weights)
        eps = 1e-6
        args = (source, weights, upstream, dx, dw)
        run(modes, eps, *(ctypes.c_void_p(x.data_ptr()) for x in args))

        pre = source.float().requires_grad_()
        u, v = pre.unbind(-1)
        c, r, s = weights[50:54], weights[54:58], weights[58:62]
        post = torch.complex((c + r) * u + s * v, s * u + (c - r) * v)
        power = (post.real.square() + post.imag.square()).mean()
        anchors = torch.complex(weights[:4], weights[4:8])
        anti = torch.complex(weights[8:12], weights[12:16])
        vacuum = torch.complex(weights[16], weights[17])
        matrix = torch.complex(weights[18:34], weights[34:50]).reshape(4, 4, modes)
        projected = post.conj() * (matrix * post[None, :, :]).sum(1)
        pre_complex = torch.view_as_complex(pre)
        linear = (anchors.conj() * pre_complex).sum(0) + (anti.conj() * pre_complex.conj()).sum(0)
        output = linear + vacuum + projected.sum(0) * (power + eps).rsqrt()
        expected_dx, expected_dw = torch.autograd.grad(torch.view_as_real(output), (pre, weights), upstream)
        peak = max(peak, float((dx - expected_dx).abs().max()), float((dw - expected_dw).abs().max()))
    assert peak < 1e-5, peak
    print(f"Local observable adjoint with cross-mode normalization error {peak:.8g}", flush=True)


def main():
    here = Path(__file__).resolve().parent
    with TemporaryDirectory(prefix="va-compact-host-") as directory:
        library = Path(directory) / "compact-host.dylib"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2", "-ffp-contract=off",
                        "-shared", str(here / "v60_compact_host.cpp"), "-o", str(library)], check=True)
        module = ctypes.CDLL(str(library))
        grad = module.compact_local_adjoint
        grad.argtypes = [ctypes.c_void_p] * 7
        grad.restype = None
        adjoints(grad)
        observable = module.compact_observable_adjoint
        observable.argtypes = [ctypes.c_int, ctypes.c_float, *([ctypes.c_void_p] * 5)]
        observable.restype = None
        observable_adjoint(observable)
        run = module.compact_host
        ptr = ctypes.c_void_p
        run.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_bool, *([ptr] * 10), ctypes.c_float, ptr, ptr, ptr]
        run.restype = None
        check(run)


if __name__ == "__main__":
    main()
