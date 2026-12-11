"""Prepare ordered FineWeb-Edu GPT-2 BPE shards on pod scratch storage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
from importlib.metadata import version
from itertools import islice
import json
from pathlib import Path

import numpy as np

REPO = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
VALIDATION_TOKENS = 10_000_000
SHARD_TOKENS = 100_000_000


def initialize_tokenizer():
    global encoder
    import tiktoken
    encoder = tiktoken.get_encoding("gpt2")
    assert encoder.eot_token == 50256


def encode_document(text):
    return np.asarray(encoder.encode_ordinary(text) + [encoder.eot_token], dtype="<u2")


def ordered_tokens(records, pool, workers):
    while group := list(islice(records, workers * 16)):
        yield from pool.map(encode_document, (r["text"] for r in group), chunksize=8)


def write_shard(path, records, count, carry):
    digest = hashlib.sha256()
    temporary = path.with_suffix(".partial")
    remaining = count
    with temporary.open("wb") as stream:
        while remaining:
            if not len(carry):
                carry = next(records)
            take = min(remaining, len(carry))
            payload = carry[:take].tobytes()
            stream.write(payload)
            digest.update(payload)
            carry = carry[take:]
            remaining -= take
    temporary.replace(path)
    return {"path": path.name, "tokens": count, "sha256": digest.hexdigest()}, carry


def write_corpus(root, records, train_tokens, val_tokens, shard_tokens):
    root.mkdir(parents=True, exist_ok=True)
    empty = np.empty(0, dtype="<u2")
    val, _ = write_shard(root / "val.bin", records, val_tokens, empty)
    train, carry = [], empty
    for offset in range(0, train_tokens, shard_tokens):
        shard, carry = write_shard(root / f"train_{len(train):03d}.bin", records,
                                   min(shard_tokens, train_tokens-offset), carry)
        train.append(shard)
    return dict(dataset=REPO, revision=REVISION, config=CONFIG, dtype="<u2", tokenizer="gpt2",
                eot=50256, validation=val, train=train,
                split_policy="ordered documents, discard final validation document tail")


def verify_manifest(root, train_tokens, *, val_tokens=VALIDATION_TOKENS):
    manifest = json.loads((root / "data_manifest.json").read_text())
    assert (manifest["dataset"], manifest["revision"], manifest["config"]) == (REPO, REVISION, CONFIG)
    assert (manifest["dtype"], manifest["tokenizer"], manifest["eot"]) == ("<u2", "gpt2", 50256)
    assert manifest["validation"]["tokens"] == val_tokens
    assert sum(shard["tokens"] for shard in manifest["train"]) == train_tokens
    names = set()
    for shard in [manifest["validation"], *manifest["train"]]:
        name = shard["path"]
        assert Path(name).name == name and name not in names
        names.add(name)
        path = root / name
        assert path.stat().st_size == 2 * shard["tokens"]
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == shard["sha256"]
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--train-tokens", type=int, required=True)
    cli.add_argument("--workers", type=int, default=16)
    args = cli.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(Path("/app/scratch")) or not 1_000_000_000 <= args.train_tokens <= 2_000_000_000:
        cli.error("Production corpus must use /app/scratch and 1B to 2B training tokens")
    if args.workers < 1:
        cli.error("At least one tokenizer worker is required")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / "data_manifest.json"
        if not path.exists():
            from datasets import load_dataset
            records = iter(load_dataset(REPO, CONFIG, revision=REVISION, split="train", streaming=True))
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_tokenizer) as pool:
                manifest = write_corpus(root, ordered_tokens(records, pool, args.workers),
                                        args.train_tokens, VALIDATION_TOKENS, SHARD_TOKENS)
            manifest["libraries"] = {name: version(name) for name in ("datasets", "tiktoken", "pyarrow")}
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(path)
        verify_manifest(root, args.train_tokens)


if __name__ == "__main__":
    main()
