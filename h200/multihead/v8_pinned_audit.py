"""Audit the pinned model's transfer cardinality and CPU scan association."""

import torch

from architecture import SCALED, build_model, early_blocks, late_blocks
from alphabet.product_scan_reference import (
    _product_scans_from_tables_reference, bidirectional_product_scan_reference,
    static_variance_tables_reference,
)
from alphabet.softball_lindblad_unified import block_coefficients


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    model = build_model(SCALED)
    for tag, block, transition, heads in early_blocks(model):
        n = {"S1": 56, "stage1": 56, "S2": 28, "stage2": 28, "stage3": 14}[tag]
        scan = block if transition else block.pole_scan
        poles = scan.pole_coefficients((1, n, n, heads * 4))
        coefficients = torch.complex(*poles[0][:2]).reshape(heads, 4)
        print("early", tag, coefficients.shape, coefficients[0].tolist(), flush=True)
    for tag, block in late_blocks(model):
        n = 7 if tag.startswith("S4") else 14
        x, _ = block_coefficients(block.pole_scan, (1, n, n, 256))
        x = torch.view_as_complex(x[..., :8, :].contiguous())
        print("late", tag, x.shape, x[0].tolist(), "unique", x[0].unique().numel()
              if not x.is_complex() else len(set(x[0].tolist())), flush=True)

    _, first, _, _ = early_blocks(model)[0]
    size = 56
    px, py = first.pole_scan.pole_coefficients((1, size, size, first.pole_modes))
    torch.manual_seed(19)
    u = torch.randn(1, size, size, first.pole_modes, dtype=torch.complex64)
    drive = u.real, u.imag
    variance, _ = static_variance_tables_reference(px, py, size, size)
    horizontal = bidirectional_product_scan_reference(px, drive)
    oracle = _product_scans_from_tables_reference(py, horizontal[:2], horizontal[2:], variance)
    exact = torch.complex(*oracle[0][:2])
    x, gx = [torch.complex(*axis).flatten() for axis in (px[:2], px[2:])]
    y, gy = [torch.complex(*axis).flatten() for axis in (py[:2], py[2:])]
    zero = torch.zeros_like(u[:, 0, 0])
    state = torch.empty_like(u)
    for row in range(size):
        for col in range(size):
            left = state[:, row, col - 1] if col else zero
            top = state[:, row - 1, col] if row else zero
            corner = state[:, row - 1, col - 1] if row and col else zero
            state[:, row, col] = x * left + y * top - (x * y) * corner + (gx * gy) * u[:, row, col]
    mismatch = (torch.view_as_real(exact).view(torch.int32) !=
                torch.view_as_real(state).view(torch.int32)).sum().item()
    print("pinned_positive_positive", "mismatched_components", mismatch,
          "total_components", u.numel() * 2, "max_abs", (state - exact).abs().max().item())


if __name__ == "__main__":
    main()
