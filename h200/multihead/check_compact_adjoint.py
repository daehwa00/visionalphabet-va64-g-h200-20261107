"""Mac checks for canonical Early inputs, slab pullback and compiled dispatch."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from alphabet.nambu_readout import EarlyBogoliubovNambuReadout, apply
from lorentz import source_entries
import v60_compact
from v60_compact import _compact, rematerialized_adjoint
from v60_transport import Controller, _packed_diagonal_early, compact_inputs


def test_case(length, heads, batch, dtype, coarse, *, compile_op=False):
    rng = torch.Generator().manual_seed(501)

    def sample(*shape, scale=.1):
        return scale * torch.randn(shape, generator=rng)

    readout = EarlyBogoliubovNambuReadout(2 * heads, rng)
    controller = Controller(heads, "diagonal")
    packed_drive = sample(batch, length, length, 4 * heads).to(dtype)
    drive = packed_drive.float().requires_grad_()
    gain = (1 + sample(batch, length, length, heads)).requires_grad_()
    axes = tuple(((-.22 + sample(heads, 4, scale=.02)).requires_grad_(),
                  sample(heads, 4).requires_grad_(), None, None) for _ in range(2))
    eps = readout.channel_rms_epsilon
    with torch.no_grad():
        for param in (*controller.parameters(), *readout.parameters()):
            param.add_(sample(*param.shape, scale=.025))

    centered, (positive, _, _, direction), _ = source_entries(drive, gain, None)
    pinned = _packed_diagonal_early(controller, centered, positive, direction, axes, coarse)
    reference = apply(readout, pinned.to(dtype), fuse_with_producer=True)
    if not coarse:
        reference = reference.to(dtype)

    from torch._dynamo.utils import counters
    counters.clear()

    def forward(d, g):
        return _compact(packed_drive, *compact_inputs(controller, d, g, axes, readout), eps, coarse)

    runner = torch.compile(forward, backend="aot_eager", fullgraph=True, dynamic=False) if compile_op else forward
    actual = runner(drive, gain)
    grad = sample(*actual.shape, scale=.01).to(actual.dtype)
    common = (drive, gain, *controller.parameters(), *readout.parameters(),
              *(field for axis in axes for field in axis[:2]))
    actual_grad = torch.autograd.grad(actual, common, grad)
    expected_grad = torch.autograd.grad(reference, common, grad)
    forward_error = float((actual.detach().float() - reference.detach().float()).abs().max())
    backward_error = max(float((x - y).abs().max()) for x, y in zip(actual_grad, expected_grad, strict=True))
    assert forward_error < 1e-5 and backward_error < 1e-5, (length, dtype, coarse, forward_error, backward_error)
    assert sum(counters["graph_break"].values()) == 0
    narrowed_error = 0.
    if dtype == torch.bfloat16:
        actual_bf16, expected_bf16 = (row[0].bfloat16() for row in (actual_grad, expected_grad))
        difference = (actual_bf16.float() - expected_bf16.float()).abs()
        magnitude = expected_bf16.abs().contiguous()
        next_value = (magnitude.view(torch.int16) + 1).view(torch.bfloat16)
        assert (difference <= (next_value.float() - magnitude.float())).all()
        narrowed_error = float(difference.max())

    if batch > 8:
        args = tuple(x.detach() for x in compact_inputs(controller, drive, gain, axes, readout))
        first = rematerialized_adjoint(*args, grad, eps, coarse, dtype)
        second = rematerialized_adjoint(*args, grad, eps, coarse, dtype)
        assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))
    print(f"L={length} batch={batch} {dtype} coarse={coarse} "
          f"AOT={compile_op} forward={forward_error:.8g} adjoint_fp32={backward_error:.8g} "
          f"drive_adjoint_after_cast={narrowed_error:.8g}", flush=True)


def check_launch_contract():
    for (length, coarse), scratch in v60_compact.SCRATCH.items():
        heads = 16 if length == 56 else 32
        b = 2
        shape = (b, length, length, heads)
        drive = torch.empty(*shape[:3], 4 * heads, dtype=torch.bfloat16)
        positive = torch.empty(shape)
        gain = torch.empty_like(positive)
        args = drive, positive, gain, torch.empty(*shape, 2, 4), torch.empty(heads, 8), \
            torch.empty(2, 4, heads, 4), torch.empty(62, 2 * heads)
        width = length // 2 if coarse else length
        modes = 2 * heads
        expected = [
            (f"compact_scan_{length}_{int(coarse)}", (b, heads, 1), (64, 1, 1), scratch, 9),
            (f"compact_finish_{modes}_{'fp32' if coarse else 'bf16'}",
             (b * width * width, 1, 1), (modes, 1, 1), 0, 3),
        ]
        calls = []
        functions = {}

        def launch(name, grid, block, smem, stream, operands):
            assert stream == 17 and functions[name] == smem
            calls.append((name, grid, block, smem, len(operands)))

        driver = SimpleNamespace(driver=None, functions=functions, load_function=functions.__setitem__, launch=launch)
        with (patch.object(v60_compact, "_module", return_value=driver),
              patch.object(v60_compact, "_ensure_context"),
              patch.object(torch.cuda, "device", return_value=nullcontext()),
              patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=17))):
            out, projection = v60_compact.launch_compact(*args, 1e-6, coarse)
        assert calls == expected and out.shape == (b, width, width, 2 * modes)
        assert out.dtype == (torch.float32 if coarse else torch.bfloat16)
        assert projection.shape == (b, width, width, 4, 2 * modes)
    print("All four mocked launch shapes, pointer counts, shared-memory sizes and output dtypes passed")


if __name__ == "__main__":
    torch.set_num_threads(2)
    check_launch_contract()
    for length, heads in ((56, 16), (28, 32)):
        for coarse in (False, True):
            test_case(length, heads, 1, torch.bfloat16, coarse)
    test_case(4, 3, 9, torch.float32, True, compile_op=True)
