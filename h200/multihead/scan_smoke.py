"""Compare packed scans and readouts with an independent complex recurrence."""
import torch

from architecture import ALL, build_model, early_blocks, late_blocks
from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from lorentz import generators, late_lanes, permute_entries, source_entries, states, zoh

torch.set_num_threads(2)
model = build_model(ALL)
rng = torch.Generator().manual_seed(501)

def sweep(grid, coefficients, dim, reverse):
    ar, ai, br, bi = coefficients
    alpha, beta = torch.complex(ar, ai), torch.complex(br, bi)
    if reverse:
        alpha, beta = alpha.conj(), beta.conj()
    axis = grid.unbind(dim)
    order = slice(None, None, -1 if reverse else 1)
    carry = torch.zeros_like(axis[0])
    rows = []
    for cell in axis[order]:
        carry = alpha * carry + beta * cell
        rows.append(carry)
    return torch.stack(rows[order], dim)

for tag, block, early, coarse in [
    *((tag, block, False, False) for tag, block in late_blocks(model)),
    *((tag, block, True, coarse) for tag, block, coarse, _ in early_blocks(model) if tag != "stage3"),
]:
    reader = block.pole_input_projection if coarse else block.reader
    x = torch.randn(2, 6, 8, reader.input_channels, generator=rng)
    drive = reader(x)
    write = block.write_adapter(x)
    gain, axis = (write, None) if early else write
    source, _, query = source_entries(drive, gain, axis)
    scan = block if coarse else block.pole_scan
    geometry = generators(scan, early=early)
    X, Y = [zoh(a, b) for a, b, _, _ in geometry]
    directions = ((False, False), (True, False), (False, True), (True, True))
    grid = torch.complex(*source)
    h = [sweep(grid, X, 2, reverse) for reverse in (False, True)]
    rows = [sweep(h[x], Y, 1, y) for x, y in directions]
    if coarse:
        rows = [row[:, int(not y)::2, int(not x)::2] for row, (x, y) in zip(rows, directions, strict=True)]
    else:
        rows = [rows[i] for i in SCAN_TO_PAULI]
    expected = torch.stack(rows, 3)
    real, imag = states(source, geometry, coarse=coarse, early=early, scan=scan)[0]
    actual = torch.complex(real, imag)
    error = (actual - expected[..., :actual.shape[-1]]).abs().max().item()
    assert error < 1e-5, (tag, error)
    if not early:
        trace, contrast, off, reverse = torch.complex(*late_lanes((real, imag), source, query, False)).unbind(-1)
        assert (torch.stack((trace + contrast, trace - contrast, off, reverse), -1) - actual).abs().max() < 2e-6
        trace, g1, g2, contrast = torch.complex(*late_lanes((real, imag), source, query, True)).unbind(-1)
        q = torch.complex(*query)
        q = (q * (1 + q.abs().square().sum(-1, keepdim=True)).rsqrt()).unsqueeze(3)
        kernel = permute_entries(2 * actual - grid.unsqueeze(3), (0, 2, 3, 1)).unflatten(-1, (2, 2))
        expected_g = (kernel @ q.unsqueeze(-1)).squeeze(-1)
        assert (torch.stack((g1, g2), -1) - expected_g).abs().max() < 1e-5
    print(tag, "sequential ZOH recurrence maximum error", error)
