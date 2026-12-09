"""Bounded parallel reads into the Linux page cache without a dataset copy."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time


def main(root):
    deadline = time.monotonic() + 30

    def read_class(directory):
        buffer = bytearray(256 * 1024)
        count = 0
        for path in directory.iterdir():
            if time.monotonic() >= deadline:
                break
            if path.suffix.lower() not in (".jpeg", ".jpg", ".png"):
                continue
            with path.open("rb", buffering=0) as image:
                while image.readinto(buffer):
                    pass
            count += 1
        return count

    classes = sorted(root.iterdir())
    with ThreadPoolExecutor(max_workers=24) as executor:
        total = sum(executor.map(read_class, classes))
    print(json.dumps(dict(files=total, status="complete" if total == 130000 else "partial")))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
