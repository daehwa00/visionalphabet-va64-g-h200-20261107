"""Install the pinned NVIDIA CUDA 12.8 redistributable build tools as needed."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen

BASE = "https://developer.download.nvidia.com/compute/cuda/redist"
ARCHIVES = {
    "cuda_nvcc": ("12.8.93", "9961b3484b6b71314063709a4f9529654f96782ad39e72bf1e00f070db8210d3"),
    "cuda_cudart": ("12.8.90", "8d566b5fe745c46842dc16945cf36686227536decd2302c372be86da37faca68"),
    "cuda_cccl": ("12.8.90", "0740e9e01e4f15e17c5ab8d68bba4f8ec0eb6b84edccba4ac45112d2d2174e4b"),
}


def install(root):
    root.mkdir(parents=True, exist_ok=True)
    marker = root / ".cuda-12.8.1-verified"
    if marker.is_file() and all((root / "bin" / name).is_file() for name in ("nvcc", "ptxas")):
        return
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "toolkit.tar.xz"
        for package, (version, expected) in ARCHIVES.items():
            url = f"{BASE}/{package}/linux-x86_64/{package}-linux-x86_64-{version}-archive.tar.xz"
            with urlopen(url, timeout=30) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output)
            with archive.open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != expected:
                    raise ValueError(f"CUDA archive hash mismatch for {package}")
            subprocess.run(["tar", "--extract", "--strip-components=1", "--file", str(archive),
                            "--directory", str(root)], check=True)
    marker.touch()


if __name__ == "__main__":
    install(Path(sys.argv[1]))
