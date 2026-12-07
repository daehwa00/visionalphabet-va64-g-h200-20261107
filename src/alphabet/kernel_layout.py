"""Launch choices from tensor layout, hardware parallelism and cache capacity."""

def pad_projection(rows: int, hidden: int, cache_bytes: int) -> bool:
    # A BF16 128-bit transaction covers eight elements.
    return rows > 0 and (2 * hidden) % 8 != 0 and rows * 2 * hidden * 2 > cache_bytes


def wide_offsets(elements: int) -> bool:
    return elements >= 2**31


def rms_ctas_per_sm(elements: int, element_bytes: int, cache_bytes: int) -> int:
    return 8 if elements * element_bytes > 2 * cache_bytes else 2


def pole_row_tile(groups: int, rows: int, width: int, adjoint: bool, bf16_input: bool,
                  sms: int, cache_bytes: int) -> int:
    plane_fits = rows * width * 2 <= cache_bytes
    larger_tile = not adjoint or bf16_input == plane_fits
    return 128 if larger_tile and groups * rows >= sms * 128 * 8 else 64
