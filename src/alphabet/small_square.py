"""Small dense double-precision products for the stem exponential."""
import torch
import triton
import triton.language as tl


@triton.jit
def _square_product(a, b, out, n: tl.constexpr, tile: tl.constexpr):
    lane = tl.arange(0, tile)
    i = tl.program_id(0) * tile + lane
    j = tl.program_id(1) * tile + lane
    value = tl.full((tile, tile), 0., tl.float64)
    for start in range(0, n, tile):
        k = start + lane
        x = tl.load(a + i[:, None] * n + k[None, :])
        y = tl.load(b + k[:, None] * n + j[None, :])
        value = tl.dot(x, y, value, out_dtype=tl.float64)
    tl.store(out + i[:, None] * n + j[None, :], value)


def square_product(left, right):
    tile = 16
    n = left.shape[0]
    out = torch.empty_like(left)
    with torch.cuda.device(left.device):
        _square_product[(n // tile, n // tile)](
            left, right, out, n, tile, num_warps=4, num_stages=1,
        )
    return out
