"""Pointwise feature NR4 values, normalization and packed pico-v11 integration."""

from __future__ import annotations

import os
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from alphabet_model_builder import (
    VisionAlphabetIN100,
    build_dw_terminal_rmsnorm,
    model_config,
    parse_nr4_feature_stages,
)
from torch._subclasses.fake_tensor import FakeTensorMode

from alphabet.terminal_imaginary_correlation import (
    _pointwise_nr4_correlation,
    _pointwise_nr4_correlation_kernel,
    _pointwise_nr4_correlation_reference,
    normalize_pointwise_nr4_correlation,
    pointwise_nr4_correlation,
)
from alphabet.triton_bidirectional_product_scan import triton_bidirectional_product_scan

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


def _scan(source, pole, axis, *, reverse=False):
    decay, gain = pole
    if reverse:
        decay, gain = decay.conj(), gain.conj()
        source = source.flip(axis)
    writes = gain * source
    state = torch.zeros_like(writes.select(axis, 0))
    states = []
    for write in writes.unbind(axis):
        state = decay * state + write
        states.append(state)
    output = torch.stack(states, dim=axis)
    return (output.flip(axis), writes.flip(axis)) if reverse else (output, writes)


def _reference(pole_x, pole_y, drive):
    real, imag = drive.float().chunk(2, dim=-1)
    source = torch.complex(real, imag)
    x, y = (
        (torch.complex(ar, ai), torch.complex(gr, gi))
        for ar, ai, gr, gi in (pole_x, pole_y)
    )
    paths = []
    for first, second, axis in ((x, y, 2), (y, x, 1)):
        for reverse in (False, True):
            first_state, _ = _scan(source, first, axis, reverse=reverse)
            states, writes = _scan(first_state, second, 3 - axis)
            paths.append(torch.view_as_real(2 * writes.conj() * states - writes.abs().square()))
    return torch.stack(paths, dim=3)


def test_pointwise_nr4_matches_reference_and_terminal_path_order() -> None:
    generator = torch.Generator().manual_seed(501)
    drive = torch.randn(2, 5, 7, 8, generator=generator).bfloat16().requires_grad_()
    poles = tuple(
        tuple((torch.rand(4, generator=generator) * 0.5).requires_grad_() for _ in range(4))
        for _ in range(2)
    )
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = pointwise_nr4_correlation(*poles, drive)
        normalized = normalize_pointwise_nr4_correlation(actual)
    assert torch.equal(actual, _pointwise_nr4_correlation_reference(*poles, drive))
    expected = _reference(*poles, drive)
    expected_rms = (expected.square().mean((1, 2, 3, 5), keepdim=True) + 1e-6).sqrt()
    expected_normalized = expected / expected_rms
    assert actual.dtype == normalized.dtype == torch.float32
    assert actual.shape == (2, 5, 7, 4, 4, 2)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-7)
    torch.testing.assert_close(normalized, expected_normalized, rtol=3e-5, atol=1e-6)
    weights = torch.randn(actual.shape, generator=generator)
    differentiands = (drive, *poles[0], *poles[1])
    grads = torch.autograd.grad((normalized * weights).sum(), differentiands)
    reference_grads = torch.autograd.grad((expected_normalized * weights).sum(), differentiands)
    for grad, reference_grad in zip(grads, reference_grads, strict=True):
        torch.testing.assert_close(grad, reference_grad, rtol=3e-4, atol=2e-4)
    zero = torch.zeros_like(actual, requires_grad=True)
    zero_normalized = normalize_pointwise_nr4_correlation(zero)
    assert zero_normalized.count_nonzero() == 0
    assert torch.autograd.grad(zero_normalized.sum(), zero)[0].isfinite().all()


def test_pointwise_nr4_triton_op_fake_forward_and_autograd() -> None:
    # triton_op traces its implementation for fake dispatch, including the
    # backward op. CPU fake tensors let us exercise this without a CUDA device.
    with FakeTensorMode():
        x_states = [torch.empty(2, 5, 7, 13, requires_grad=True) for _ in range(4)]
        y_states = [torch.empty(2, 7, 5, 13, requires_grad=True) for _ in range(4)]
        pole_x = [torch.empty(1, 1, 1, 13, requires_grad=True) for _ in range(4)]
        pole_y = [torch.empty(1, 1, 1, 13, requires_grad=True) for _ in range(4)]
        out = _pointwise_nr4_correlation(x_states, y_states, pole_x, pole_y)
        assert out.requires_grad
        assert out.is_contiguous()
        assert out.shape == (2, 5, 7, 4, 13, 2)
        assert out.dtype == torch.float32
        inputs = (*x_states, *y_states, *pole_x, *pole_y)
        grads = torch.autograd.grad(out, inputs, torch.ones_like(out))
        for grad, value in zip(grads, inputs, strict=True):
            assert grad.shape == value.shape
            assert grad.dtype == value.dtype


def _pointwise_inputs(device, dtype, height, width, modes):
    generator = torch.Generator(device=device).manual_seed(27)
    drive = torch.randn(2, height, width, 2 * modes, generator=generator, device=device)
    poles = tuple(
        tuple(
            (torch.randn(1, 1, 1, modes, generator=generator, device=device) * 0.25)
            .to(dtype)
            .requires_grad_()
            for _ in range(4)
        )
        for _ in range(2)
    )
    return *poles, drive.to(dtype).requires_grad_()


def test_first_axis_scan_accepts_triton_only_and_preserves_autograd() -> None:
    pole, _, drive = _pointwise_inputs("cpu", torch.float32, 5, 7, 13)
    source = drive.chunk(2, dim=-1)
    default_states = triton_bidirectional_product_scan(pole, source)
    forced_states = triton_bidirectional_product_scan(pole, source, triton_only=True)
    for actual, expected in zip(forced_states, default_states, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    inputs = (drive, *pole)
    default_grads = torch.autograd.grad(
        sum(value.square().sum() for value in default_states), inputs,
    )
    forced_grads = torch.autograd.grad(sum(value.square().sum() for value in forced_states), inputs)
    for actual, expected in zip(forced_grads, default_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("resolution", [7, 14])
def test_pointwise_nr4_offline_sm90_build(resolution) -> None:
    compiler = pytest.importorskip("triton.compiler", reason="requires the NVIDIA Triton compiler")
    backend = pytest.importorskip("triton.backends.compiler")
    kernel = _pointwise_nr4_correlation_kernel
    modes = 64
    rows = 1 << (resolution - 1).bit_length()
    q_row_stride = resolution * 8 * modes
    q_site_stride = 8 * modes
    for backward in (False, True):
        y_stride, x_stride = (
            (q_site_stride, q_row_stride) if backward else (q_row_stride, q_site_stride)
        )
        for transposed in (False, True):
            constants = {
                "height": resolution,
                "width": resolution,
                "modes": modes,
                "state_strides": (resolution**2 * modes, resolution * modes, modes, 1),
                "correlation_strides": (
                    resolution * q_row_stride, y_stride, x_stride, 2 * modes, 2, 1,
                ),
                "block_rows": rows,
                "block_cols": 32,
                "transposed": transposed,
                "backward": backward,
            }
            signature = {
                name: "constexpr" if name in constants else "*fp32" for name in kernel.arg_names
            }
            binary = compiler.compile(
                compiler.ASTSource(kernel, signature, constexprs=constants),
                target=backend.GPUTarget("cuda", 90, 32),
                options={"num_warps": 1, "enable_fp_fusion": False},
            )
            assert binary.asm["cubin"].startswith(b"\x7fELF")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
@pytest.mark.parametrize(("dtype", "height", "width", "modes"), [
    (torch.float32, 5, 7, 13),
    (torch.bfloat16, 7, 7, 64),
    (torch.bfloat16, 14, 14, 64),
])
def test_pointwise_nr4_cuda_eager_and_fullgraph_parity(dtype, height, width, modes) -> None:
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA device does not support BF16")
    pole_x, pole_y, drive = _pointwise_inputs("cuda", dtype, height, width, modes)
    inputs = (drive, *pole_x, *pole_y)
    # Exercise the actual upstream strides in the fused adjoint.
    generator = torch.Generator(device="cuda").manual_seed(501)
    upstream = torch.randn(
        2, width, height, 4, modes, 2, device="cuda", generator=generator,
    ).transpose(1, 2)
    expected = _pointwise_nr4_correlation_reference(pole_x, pole_y, drive)
    expected_grads = torch.autograd.grad(expected, inputs, upstream)
    compiled = torch.compile(pointwise_nr4_correlation, fullgraph=True, dynamic=False)
    for fn in (pointwise_nr4_correlation, compiled):
        with torch.autocast("cuda", dtype=dtype, enabled=dtype == torch.bfloat16):
            actual = fn(pole_x, pole_y, drive)
        assert actual.dtype == torch.float32
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        grads = torch.autograd.grad(actual, inputs, upstream)
        rtol, atol = (8e-3, 5e-5) if dtype == torch.bfloat16 else (3e-5, 3e-6)
        for grad, reference in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(grad, reference, rtol=rtol, atol=atol)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA and Triton")
def test_pointwise_nr4_cuda_graph_replay_forward_and_backward() -> None:
    pole_x, pole_y, drive = _pointwise_inputs("cuda", torch.float32, 5, 7, 13)
    inputs = (drive, *pole_x, *pole_y)

    def step() -> tuple[torch.Tensor, ...]:
        out = pointwise_nr4_correlation(pole_x, pole_y, drive)
        return out, *torch.autograd.grad(out, inputs, torch.ones_like(out))

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        step()
    torch.cuda.current_stream().wait_stream(side_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = step()
    # Change the static input so stale captured results cannot pass.
    with torch.no_grad():
        drive.mul_(0.5)
    graph.replay()
    for actual, expected in zip(captured, step(), strict=True):
        torch.testing.assert_close(actual, expected)


@pytest.fixture
def pico_builder() -> Iterator[Callable[..., VisionAlphabetIN100]]:
    threads = torch.get_num_threads()
    torch.set_num_threads(2)

    def build(**kwargs: bool | tuple[int, ...]) -> VisionAlphabetIN100:
        torch.manual_seed(501)
        model = build_dw_terminal_rmsnorm(
            model_config(output_dim=1000),
            channels=(64, 72, 80, 128),
            poles=(32, 64, 64, 64),
            depth=(2, 2, 6, 2),
            post_hidden_ratio=1.75,
            factorized_reader=True,
            non_redundant_four_directions=True,
            **kwargs,
        )
        for block in model.modules():
            if isinstance(block, type(model.backbone.terminal)):
                block.enable_pole_unclamp_()
        return model

    try:
        yield build
    finally:
        torch.set_num_threads(threads)


def test_pico_default_is_bit_identical_and_opt_in_preserves_model(pico_builder) -> None:
    baseline = pico_builder()
    disabled = pico_builder(stage4_feature_nr4_correlation=False, nr4_feature_stages=())
    enabled = pico_builder(stage4_feature_nr4_correlation=True)
    explicit_stage4 = pico_builder(nr4_feature_stages=(4,))
    enabled_blocks = [
        name for name, block in enabled.named_modules()
        if getattr(block, "feature_nr4_correlation", False)
    ]
    assert enabled_blocks == ["backbone.same_resolution_blocks.7"]
    assert sum(p.numel() for p in enabled.parameters()) == 1_446_088
    assert enabled.backbone.descriptor_dim == 512
    for model in (disabled, enabled, explicit_stage4):
        expected = baseline.state_dict()
        assert model.state_dict().keys() == expected.keys()
        assert all(torch.equal(t, expected[key]) for key, t in model.state_dict().items())
        model.load_state_dict(expected, strict=True)

    inputs = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.equal(baseline(inputs)[0], disabled(inputs)[0])
        assert torch.equal(enabled(inputs)[0], explicit_stage4(inputs)[0])

    activations = []

    def capture(_module, _inputs, output):
        output.retain_grad()
        activations.append(output)

    with enabled.backbone.same_resolution_blocks["7"].register_forward_hook(capture):
        logits = enabled(inputs)[0]
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2]))
    loss.backward()
    assert loss.isfinite()
    activation_rms = activations[0].detach().square().mean().sqrt().item()
    grad_rms = activations[0].grad.square().mean().sqrt().item()
    assert 0.05 < activation_rms < 10.0
    assert 1e-10 < grad_rms < 1.0
    grads = [p.grad for p in enabled.parameters() if p.requires_grad]
    assert len(grads) == 191
    assert all(g is not None and g.isfinite().all() and g.count_nonzero() for g in grads)
    print(f"Block 0 activation RMS={activation_rms:.6g}, activation gradient RMS={grad_rms:.6g}")  # noqa: T201


@pytest.mark.parametrize(("value", "stages"), [("", ()), ("4", (4,)), ("3,4", (3, 4))])
def test_parse_nr4_feature_stages(value, stages) -> None:
    assert parse_nr4_feature_stages(value) == stages


@pytest.mark.parametrize("value", ["2", "3,3", "3,", "all"])
def test_reject_invalid_nr4_feature_stages(value) -> None:
    with pytest.raises(ValueError, match="NR4 feature stages"):
        parse_nr4_feature_stages(value)


def test_stage34_nr4_placement_and_backward(pico_builder) -> None:
    baseline = pico_builder()
    model = pico_builder(nr4_feature_stages=(3, 4))
    enabled = {
        name: block
        for name, block in model.named_modules()
        if getattr(block, "feature_nr4_correlation", False)
    }
    assert set(enabled) == {
        "backbone.same_resolution_blocks.14",
        "backbone.same_resolution_blocks.7",
        *(f"backbone.extra_same_resolution_blocks.14.{i}" for i in range(4)),
    }
    assert sum(p.numel() for p in baseline.parameters()) == 1_446_088
    assert sum(p.numel() for p in model.parameters()) == 1_446_088
    assert model.backbone.descriptor_dim == 512
    expected = baseline.state_dict()
    model.load_state_dict(expected, strict=True)
    assert all(torch.equal(t, expected[key]) for key, t in model.state_dict().items())

    activations = {}

    def capture(name):
        def hook(_module, _inputs, output):
            output.retain_grad()
            activations[name] = output

        return hook

    with ExitStack() as hooks:
        for name, block in enabled.items():
            assert block.pole_modes == 64
            hooks.enter_context(block.register_forward_hook(capture(name)))
        logits = model(torch.randn(2, 3, 224, 224))[0]
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([1, 2]))
    loss.backward()
    assert loss.isfinite()
    assert activations.keys() == enabled.keys()
    for name, activation in activations.items():
        shape = (2, 7, 7, 128) if name.endswith(".7") else (2, 14, 14, 80)
        assert activation.shape == shape
        assert activation.grad.isfinite().all()
        activation_rms = activation.detach().float().square().mean().sqrt().item()
        grad_rms = activation.grad.float().square().mean().sqrt().item()
        assert 0.05 < activation_rms < 10.0
        assert 1e-8 < grad_rms < 1.0
        print(f"{name}: activation RMS={activation_rms:.6g}, grad RMS={grad_rms:.6g}")  # noqa: T201
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) == 191
    assert all(g is not None and g.isfinite().all() and g.count_nonzero() for g in grads)


def test_stage34_model_compiles_fullgraph_forward_and_backward(pico_builder) -> None:
    torch.compiler.reset()
    model = pico_builder(nr4_feature_stages=(3, 4)).train()
    compiled = torch.compile(model, fullgraph=True, dynamic=False, backend="aot_eager")
    inputs = torch.randn(2, 3, 224, 224).contiguous(memory_format=torch.channels_last)
    targets = torch.tensor([1, 2])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = compiled(inputs)[0]
        loss = torch.nn.functional.cross_entropy(logits, targets)
    loss.backward()
    assert loss.isfinite()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert len(grads) == 191
    assert all(g is not None and g.isfinite().all() and g.count_nonzero() for g in grads)


def test_stage4_nr4_block_compiles_fullgraph_with_bfloat16(pico_builder) -> None:
    block = pico_builder(stage4_feature_nr4_correlation=True).backbone.same_resolution_blocks["7"]
    compiled = torch.compile(block, fullgraph=True, dynamic=False, backend="aot_eager")
    inputs = torch.randn(2, 7, 7, 128).bfloat16().requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected, output = block(inputs), compiled(inputs)
    assert expected.dtype == output.dtype == torch.bfloat16
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(
        torch.autograd.grad(output.float().square().mean(), inputs)[0],
        torch.autograd.grad(expected.float().square().mean(), inputs)[0],
    )


@pytest.mark.parametrize("stages", [(4,), (3, 4)])
def test_pico_seed501_archive_strict_load(pico_builder, stages) -> None:
    archive = os.environ.get("VA_PICO_INIT_ARCHIVE")
    if archive is None:
        pytest.skip("seed-501 archive is kept on the training server")
    state = torch.load(Path(archive), map_location="cpu", weights_only=True)
    assert state["seed"] == 501
    model = pico_builder(nr4_feature_stages=stages)
    model.load_state_dict(state["model"], strict=True)
    assert all(torch.equal(t, state["model"][key]) for key, t in model.state_dict().items())
