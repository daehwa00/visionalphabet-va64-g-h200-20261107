"""Runtime defaults shared by torchrun, the CLI and optional observers."""

import os
from pathlib import Path

for key, value in dict(
    ALPHABET_ALLOW_FP8="0",
    ALPHABET_SCAN_SPLIT_BF16="1",
    ALPHABET_FUSED_FACTORIZED_READER="1",
    ALPHABET_GENERAL_SCANS="1",
    LNET_FUSED_FACTORIZED_READER="1",
    LNET_GENERAL_SCANS="1",
    ALPHABET_COMPILER_FEATURES="single_threaded_backward,async_h2d_prefetch",
    ALPHABET_READER_KERNEL_POLICY="register_sliding_window_all",
    VA_FULLSTACK_POLICY="autotune",
    VA_PASS10_REPEAT_SERIES="1",
    ALPHABET_V10_SERIAL_LIBRARY=str(Path.cwd() / "build/v103/va_v10_serial.so"),
).items():
    os.environ.setdefault(key, value)
