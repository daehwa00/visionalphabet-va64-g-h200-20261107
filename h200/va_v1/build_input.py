"""Build once per host alongside the serial library, before launching ranks."""

import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def build_input(output):
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name("imagenet_uint8_bicubic.cpp")
    final = output / "imagenet_uint8_bicubic.so"
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        tmp = Path(scratch) / final.name
        subprocess.run(
            [
                os.getenv("CXX", "c++"),
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        os.replace(tmp, final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    build_input(parser.parse_args().output_dir)
