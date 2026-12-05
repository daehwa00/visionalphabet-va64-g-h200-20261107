import itertools

import pytest
import torch

from alphabet.softball_lindblad_unified import (
    UnifiedObservable,
    axis_coefficients,
    dense_transfer,
    reference_readout,
)
from alphabet.softball_lindblad_unified_flash import (
    flash_grouped_collapse,
    flash_grouped_readout,
    flash_normalized_components,
    flash_readout,
    flash_softnorm,
)

FLAGS = tuple(itertools.product((False, True), repeat=2))


def _physical_inputs(n, dtype, device, dephasing, jump):
    opts = dict(dtype=dtype, device=device)
    sigma = 0.05 + torch.rand(n, **opts)
    omega = torch.rand(n, **opts) * 2 - 1
    theta, eta = [torch.randn(n, 2, **opts) for _ in range(2)]
    d = torch.randn(n, 2, **opts) if dephasing else None
    k = torch.randn(n, **opts) + 2 if jump else None
    return sigma, omega, theta, eta, d, k


def _transfer(args):
    sigma, omega, *rest = args
    base = (-sigma).exp()
    return axis_coefficients(base * omega.cos(), base * omega.sin(), sigma, *rest)


def _assemble_transfer(coefficients, sigma, omega):
    p = torch.view_as_complex(coefficients)
    base = torch.polar((-sigma).exp(), omega)
    diagonal = torch.diag_embed(torch.cat((base[:, None], p[:, :8]), -1))
    mix = torch.zeros_like(diagonal)
    mix[:, 4, 8] = p[:, 8]
    mix[:, 8, 4] = p[:, 8]
    return diagonal + mix


@pytest.mark.parametrize(("dephasing", "jump"), FLAGS)
@pytest.mark.parametrize("dtype", (torch.float64, torch.float32))
def test_dense_oracle(dtype, dephasing, jump):
    torch.manual_seed(42)
    sigma, omega, theta, eta, d, k = _physical_inputs(32, dtype, "cpu", dephasing, jump)
    eta[:4, 1] = eta[:4, 0]
    if k is not None:
        k[:2] = -30
        k[2:4] = 40
    actual = _transfer((sigma, omega, theta, eta, d, k))
    transfer = _assemble_transfer(actual, sigma, omega)
    dense = dense_transfer(sigma, omega, theta, eta, d, k)
    error = (transfer - dense).abs().max().item()
    assert error < (1e-13 if dtype == torch.float64 else 5e-6)
    z = torch.complex(torch.randn(32, 3, 3, dtype=dtype), torch.randn(32, 3, 3, dtype=dtype))
    state = z @ z.mH + 0.1 * torch.eye(3, dtype=dtype)
    # A global scan carrier rotates the complex encoding. PSD applies to the
    # physical density in the rotating frame.
    out = (transfer @ state.reshape(32, 9, 1)).reshape(32, 3, 3)
    out *= torch.polar(torch.ones_like(omega), -omega)[:, None, None]
    minimum = torch.linalg.eigvalsh(out).min().item()
    ratio = (torch.linalg.matrix_norm(out) / torch.linalg.matrix_norm(state)).max().item()
    operator_norm = torch.linalg.matrix_norm(transfer, ord=2).max().item()
    assert minimum > 0 and ratio < 1 and operator_norm < 1
    print(
        f"oracle {dtype=} {dephasing=} {jump=} {error=:.3e} {minimum=:.6f} "
        f"{ratio=:.6f} {operator_norm=:.6f}"
    )


def test_equal_damping_and_small_jump_gradients_match_matrix_exp():
    torch.manual_seed(384)
    sigma, omega, theta, eta, d, k = _physical_inputs(8, torch.float64, "cpu", True, True)
    eta.zero_().requires_grad_()
    k.fill_(-12).requires_grad_()
    args = (sigma, omega, theta, eta, d, k)
    actual = _assemble_transfer(_transfer(args), sigma, omega)
    expected = dense_transfer(*args)
    probe = torch.randn_like(expected)
    actual_grad = torch.autograd.grad(actual, (eta, k), probe)
    expected_grad = torch.autograd.grad(expected, (eta, k), probe)
    for a, e in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-13)


@pytest.mark.parametrize("order", ("direct_epilogue", "post_adjoint", "pre_adjoint"))
def test_zero_initialization_is_quadrant_mean(order):
    collapse = UnifiedObservable(order, "reference")
    paths = torch.randn(2, 4, 256)
    actual = torch.cat(collapse(paths), dim=-1)
    torch.testing.assert_close(actual, paths.mean(-2), rtol=0, atol=0)
    count = 128 * 40 + (8192 if order != "direct_epilogue" else 0)
    assert sum(p.numel() for p in collapse.parameters()) == count


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_partitioned_adjoint_weight_gradient():
    torch.manual_seed(61)
    collapse = UnifiedObservable("pre_adjoint", "cuda").cuda()
    with torch.no_grad():
        collapse.delta_re.normal_(0, 0.02)
        collapse.delta_im.normal_(0, 0.02)
    values = torch.randn(512, 4, 256, device="cuda").requires_grad_()
    operands = (values, collapse.delta_re, collapse.delta_im)
    upstream = torch.randn_like(values) / 64
    expected = collapse._adjoint_with_blocks(values, 0)
    actual = collapse._adjoint(values)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    grads = torch.autograd.grad(actual, operands, upstream)
    reference_grads = torch.autograd.grad(expected, operands, upstream)
    torch.testing.assert_close(grads, reference_grads, rtol=5e-5, atol=5e-6)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("order", ("pre_adjoint", "post_adjoint"))
def test_compiled_bf16_adjoint(order):
    torch.manual_seed(67)
    reference = UnifiedObservable(order, "cuda").cuda()
    native = UnifiedObservable(order, "cuda", adjoint_precision="bf16").cuda()
    with torch.no_grad():
        reference.delta_re.normal_(0, 0.02)
        reference.delta_im.normal_(0, 0.02)
    native.load_state_dict(reference.state_dict())
    shape = (512, 4, 256) if order == "pre_adjoint" else (2048, 256)
    values = torch.randn(shape, device="cuda", dtype=torch.bfloat16).requires_grad_()
    probe = torch.randn(shape, device="cuda") / 64
    compiled = torch.compile(native._adjoint, fullgraph=True)
    expected, actual = reference._adjoint(values), compiled(values)
    torch.testing.assert_close(actual, expected, rtol=3e-3, atol=3e-3)
    ref_grads = torch.autograd.grad(
        expected, (values, reference.delta_re, reference.delta_im), probe
    )
    act_grads = torch.autograd.grad(actual, (values, native.delta_re, native.delta_im), probe)
    for got, want in zip(act_grads, ref_grads, strict=True):
        assert (got.float() - want.float()).norm() < 0.006 * want.float().norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("size", (7, 14))
def test_grouped_readout_layout_and_gradient(size):
    args = (
        torch.randn(2, size, size, 128, device="cuda").requires_grad_(),
        *(torch.randn(32, 9, 2, device="cuda").mul_(0.1).requires_grad_() for _ in range(2)),
    )
    grouped = flash_grouped_readout(*args, True, True)
    actual = grouped.reshape(4, -1, 2, 32).permute(1, 2, 3, 0).reshape(2, size, size, 4, 256)
    expected = flash_readout(*args, True, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, args, upstream),
        torch.autograd.grad(expected, args, upstream),
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grouped_collapse_matches_channel_interleaved():
    from alphabet.anchored_fullrank_observable_fast import collapse

    torch.manual_seed(17)
    reference = UnifiedObservable("direct_epilogue", "cuda").cuda()
    args = reference.observable_parameters()
    with torch.no_grad():
        for p in args:
            p.normal_(0, 0.02)
    grouped = torch.randn(4, 19, 4, 64, device="cuda").requires_grad_()
    states = grouped.reshape(4, -1, 2, 32).permute(1, 2, 3, 0).reshape(19, 4, 256)
    expected = collapse(states, *args)
    actual = flash_grouped_collapse(grouped, *args, torch.float32)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    upstream = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (grouped, *args), upstream),
        torch.autograd.grad(expected, (grouped, *args), upstream),
        rtol=2e-5,
        atol=2e-5,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_compiled_residual_collapse_matches_explicit_tensor_core_adjoint():
    torch.manual_seed(31)
    native = UnifiedObservable("pre_adjoint", "cuda", adjoint_precision="bf16").cuda()
    with torch.no_grad():
        for param in native.parameters():
            param.normal_(0, 0.03)
    residual = torch.randn(4, 64, 512, 4, device="cuda", dtype=torch.bfloat16)
    paths = residual.movedim(1, -1).requires_grad_()
    values = paths.reshape(4, -1, 64)
    mixed = native._mix_grouped(values, 256).reshape_as(paths)
    expected = flash_grouped_collapse(mixed, *native.observable_parameters(), paths.dtype)
    compiled = torch.compile(native.collapse_grouped, fullgraph=True)
    actual = compiled(paths)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    probe = torch.randn_like(actual) * 0.03
    tensors = (paths, *native.parameters())
    got = torch.autograd.grad(actual, tensors, probe)
    want = torch.autograd.grad(expected, tensors, probe)
    for g, w in zip(got, want, strict=True):
        assert (g.float() - w.float()).norm() <= 3e-5 + 0.002 * w.float().norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_fused_softnorm_dtype_and_tail(dtype):
    torch.manual_seed(1)
    linear, quadratic = [torch.randn(256, 17, device="cuda").T.requires_grad_() for _ in range(2)]
    ref = (
        UnifiedObservable("direct_epilogue", "reference").finish_direct(linear, quadratic).to(dtype)
    )
    result = flash_softnorm(linear, quadratic, dtype)
    torch.testing.assert_close(
        result, ref, rtol=2e-5, atol=2e-5 if dtype == torch.float32 else 2e-3
    )
    probe = torch.randn_like(result)
    want = torch.autograd.grad(ref, (linear, quadratic), probe)
    got = torch.autograd.grad(result, (linear, quadratic), probe)
    torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)


def _hermitian(raw):
    diag = torch.diag_embed(raw[:, :4])
    upper = torch.zeros((128, 4, 4), dtype=torch.complex64, device=raw.device)
    row, col = torch.triu_indices(4, 4, offset=1, device=raw.device)
    upper[:, row, col] = torch.complex(raw[:, 4:10], raw[:, 10:])
    return diag + upper + upper.mH


def _parity_case(size, order, dephasing, jump, dtype):
    torch.manual_seed(53)
    device = "cuda"
    drive = torch.randn(2, size, size, 128, device=device, dtype=dtype).requires_grad_()
    physical = [_physical_inputs(32, torch.float32, device, dephasing, jump) for _ in range(2)]
    for axis in physical:
        for p in axis:
            if p is not None:
                p.requires_grad_()
    axes = [_transfer(a) for a in physical]
    observable = UnifiedObservable(order, "cuda").cuda()
    with torch.no_grad():
        observable.anchor_re.normal_(0.25, 0.05)
        observable.anchor_im.normal_(0.0, 0.05)
        if order != "direct_epilogue":
            observable.delta_re.normal_(0.0, 0.015)
            observable.delta_im.normal_(0.0, 0.015)
    h, k = [(0.05 * torch.randn(128, 16, device=device)).requires_grad_() for _ in range(2)]
    matrix = _hermitian(h) + 1j * _hermitian(k)
    ar, ai = observable.anchor_re, observable.anchor_im
    re, im = matrix.real, matrix.imag
    inputs = [drive, *(p for axis in physical for p in axis if p is not None), h, k, ar, ai]
    if order != "direct_epilogue":
        inputs += [observable.delta_re, observable.delta_im]
    from alphabet.anchored_fullrank_observable import observable_components
    from alphabet.anchored_fullrank_observable_fast import collapse

    values = reference_readout(drive, *axes, jump=jump)
    if order == "pre_adjoint":
        values = observable._adjoint(values)
    lr, li, qr, qi = observable_components(values, ar, ai, re, im)
    with torch.autocast(device, enabled=False):
        reference = observable.finish_direct(torch.cat((lr, li), -1), torch.cat((qr, qi), -1))
        if order == "pre_adjoint":
            paths = flash_readout(drive, *axes, jump, True)
            actual = collapse(observable._adjoint(paths), ar, ai, re, im)
        else:
            actual, _ = flash_normalized_components(
                drive, *axes, ar, ai, re, im, jump, True, torch.float32
            )
            if order == "post_adjoint":
                actual = observable._adjoint(actual)
    upstream = torch.randn_like(actual) / 16
    expected_grad = torch.autograd.grad(reference, inputs, upstream, retain_graph=True)
    actual_grad = torch.autograd.grad(actual, inputs, upstream)
    return actual, reference, actual_grad, expected_grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("dephasing", "jump"), FLAGS)
@pytest.mark.parametrize("order", ("direct_epilogue", "post_adjoint", "pre_adjoint"))
@pytest.mark.parametrize("size", (7, 14))
def test_native_fp32_parity(size, order, dephasing, jump):
    actual, expected, gradients, references = _parity_case(
        size, order, dephasing, jump, torch.float32
    )
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-5)
    for got, want in zip(gradients, references, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-4)
    maximum = max((g - r).abs().max().item() for g, r in zip(gradients, references, strict=True))
    print(
        f"parity {size=} {order=} {dephasing=} {jump=} "
        f"output={(actual - expected).abs().max().item():.3e} grad={maximum:.3e}"
    )
