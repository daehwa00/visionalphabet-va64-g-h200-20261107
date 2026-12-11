"""Stream FineWeb-Edu into fixed-size little-endian uint16 token files."""
import argparse
import fcntl
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from datasets import load_dataset
import tiktoken

REPO = "HuggingFaceFW/fineweb-edu"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"


def write_shard(path, records, encoding, count, carry):
    digest = hashlib.sha256()
    remaining = count
    temporary = path.with_suffix(".partial")
    with temporary.open("wb") as file:
        while remaining:
            if not carry:
                record = next(records)
                carry = encoding.encode_ordinary(record["text"]) + [encoding.eot_token]
            take = min(remaining, len(carry))
            data = np.asarray(carry[:take], dtype="<u2").tobytes()
            file.write(data)
            digest.update(data)
            remaining -= take
            carry = carry[take:]
    temporary.replace(path)
    return {"path": str(path), "tokens": count, "sha256": digest.hexdigest()}, carry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/home/qai/daehwa/data/lm_fineweb_edu"))
    parser.add_argument("--validation-tokens", type=int, default=10_000_000)
    parser.add_argument("--train-tokens", type=int, default=200_000_000)
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    args = parser.parse_args()
    if min(args.validation_tokens, args.train_tokens, args.shard_tokens) <= 0:
        parser.error("token counts must be positive")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "data_manifest.json"
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            parser.error("a published manifest already exists; use a new output directory")
        records = iter(load_dataset(REPO, "sample-10BT", revision=REVISION,
                                    split="train", streaming=True))
        encoding = tiktoken.get_encoding("gpt2")
        val, _ = write_shard(root / "val.bin", records, encoding, args.validation_tokens, [])
        train = []
        carry = []  # Discard the last validation document's tail across the split.
        for i, offset in enumerate(range(0, args.train_tokens, args.shard_tokens)):
            shard, carry = write_shard(root / f"train_{i:03d}.bin", records, encoding,
                                       min(args.shard_tokens, args.train_tokens - offset), carry)
            train.append(shard)
            print(shard, flush=True)
        payload = dict(dataset=REPO, revision=REVISION, config="sample-10BT", dtype="<u2",
                       tokenizer="gpt2", eot=encoding.eot_token, validation=val, train=train,
                       split_policy="ordered documents; discard final validation document tail",
                       libraries={name: version(name) for name in ("datasets", "tiktoken", "pyarrow")})
        temporary = root / "data_manifest.tmp"
        temporary.write_text(json.dumps(payload, indent=2) + "\n")
        temporary.replace(manifest)


if __name__ == "__main__":
    main()
