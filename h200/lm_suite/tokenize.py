"""Prepare ordered FineWeb-Edu GPT-2 BPE shards on pod scratch storage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import hashlib
from importlib.metadata import version
from itertools import islice
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from h200.saturation.telemetry import AuditStopped, redact

from .telemetry import observer_for

REPO = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
REVISION = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
VALIDATION_TOKENS = 10_000_000
SHARD_TOKENS = 100_000_000
PROGRESS_TOKENS = 50_000_000
PARQUET_PREFIX = "sample/10BT/"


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


class Progress:
    def __init__(self, observer, interval=PROGRESS_TOKENS):
        self.observer = observer
        self.interval = interval
        self.started = time.monotonic()
        self.last_poll = self.started
        self.tokens = 0
        self.current_file = None
        self.files = []

    def poll(self, *, force=False):
        if force or time.monotonic() - self.last_poll >= 4:
            self.observer.check_stop()
            self.last_poll = time.monotonic()

    def file(self, name):
        self.current_file = name
        self.files.append(name)
        self.poll(force=True)

    def metrics(self, tokens):
        elapsed = max(time.monotonic() - self.started, 1e-9)
        return dict(tokens_done=tokens, elapsed_seconds=elapsed, tokens_per_second=tokens/elapsed,
                    parquet_file=self.current_file)

    def advance(self, count):
        previous = self.tokens
        self.tokens += count
        for boundary in range((previous // self.interval + 1) * self.interval,
                              self.tokens + 1, self.interval):
            self.poll(force=True)
            self.observer.report("tokenization_progress", self.metrics(boundary))
        self.poll()


def pinned_files():
    from huggingface_hub import HfApi
    names = HfApi().list_repo_files(REPO, repo_type="dataset", revision=REVISION)
    files = sorted(name for name in names if name.startswith(PARQUET_PREFIX) and name.endswith(".parquet"))
    if not files:
        raise RuntimeError("No parquet shards at the pinned dataset revision")
    return files


def download_shard(name, cache, progress):
    # A child process lets the STOP check interrupt an in-flight Hub download.
    code = ("import sys; from huggingface_hub import hf_hub_download; "
            "print(hf_hub_download(sys.argv[1], sys.argv[2], repo_type='dataset', "
            "revision=sys.argv[3], cache_dir=sys.argv[4]))")
    with subprocess.Popen([sys.executable, "-c", code, REPO, name, REVISION, str(cache)],
                          stdout=subprocess.PIPE, text=True) as process:
        try:
            while True:
                try:
                    stdout, _ = process.communicate(timeout=4)
                    break
                except subprocess.TimeoutExpired:
                    progress.poll(force=True)
        except BaseException:
            process.kill()
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"Parquet download failed for {name}: {process.returncode}")
    return Path(stdout.strip())


def parquet_records(path):
    from pyarrow.parquet import ParquetFile
    with ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=4096, columns=["text"]):
            yield from ({"text": value} for value in batch.column(0).to_pylist())


def parquet_tokens(files, resolve, pool, workers, progress):
    for name in files:
        progress.file(name)
        path = resolve(name)
        yield from ordered_tokens(parquet_records(path), pool, workers)


def write_shard(path, records, count, carry, progress):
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
            if progress is not None:
                progress.advance(take)
    temporary.replace(path)
    return {"path": path.name, "tokens": count, "sha256": digest.hexdigest()}, carry


def write_corpus(root, records, train_tokens, val_tokens, shard_tokens, *, progress=None, lookahead=0):
    root.mkdir(parents=True, exist_ok=True)
    empty = np.empty(0, dtype="<u2")
    val, _ = write_shard(root / "val.bin", records, val_tokens, empty, progress)
    train, carry = [], empty
    stored = train_tokens + lookahead
    for offset in range(0, stored, shard_tokens):
        shard, carry = write_shard(root / f"train_{len(train):03d}.bin", records,
                                   min(shard_tokens, stored-offset), carry, progress)
        train.append(shard)
    return dict(dataset=REPO, revision=REVISION, config=CONFIG, dtype="<u2", tokenizer="gpt2",
                eot=50256, validation=val, train=train, train_lookahead=lookahead,
                split_policy="ordered documents, discard final validation document tail")


def verify_manifest(root, train_tokens, *, val_tokens=VALIDATION_TOKENS, lookahead=0):
    manifest = json.loads((root / "data_manifest.json").read_text())
    assert (manifest["dataset"], manifest["revision"], manifest["config"]) == (REPO, REVISION, CONFIG)
    assert (manifest["dtype"], manifest["tokenizer"], manifest["eot"]) == ("<u2", "gpt2", 50256)
    assert manifest["validation"]["tokens"] == val_tokens
    assert manifest.get("train_lookahead", 0) == lookahead
    assert sum(shard["tokens"] for shard in manifest["train"]) == train_tokens + lookahead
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
    cli.add_argument("--events", type=Path, required=True)
    args = cli.parse_args()
    root = args.output.resolve()
    if not root.is_relative_to(Path("/app/scratch")) or not 1_000_000_000 <= args.train_tokens <= 2_000_000_000:
        cli.error("Production corpus must use /app/scratch and 1B to 2B training tokens")
    if args.workers < 1:
        cli.error("At least one tokenizer worker is required")
    root.mkdir(parents=True, exist_ok=True)
    observer = observer_for(args.events)
    progress = Progress(observer)
    try:
        progress.poll(force=True)
        with (root / ".prepare.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = root / "data_manifest.json"
            reused = path.exists()
            if not reused:
                files = pinned_files()
                cache = root / "parquet"
                with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_tokenizer) as pool:
                    records = parquet_tokens(files, lambda name: download_shard(name, cache, progress),
                                             pool, args.workers, progress)
                    manifest = write_corpus(root, records, args.train_tokens, VALIDATION_TOKENS,
                                            SHARD_TOKENS, progress=progress, lookahead=1)
                manifest["parquet_files"] = progress.files
                manifest["libraries"] = {name: version(name) for name in ("huggingface_hub", "tiktoken", "pyarrow")}
                temporary = path.with_suffix(".tmp")
                temporary.write_text(json.dumps(manifest, indent=2) + "\n")
                temporary.replace(path)
            manifest = verify_manifest(root, args.train_tokens, lookahead=1)
        progress.poll(force=True)
        target = VALIDATION_TOKENS + args.train_tokens + 1
        observer.report("tokenization_complete", dict(progress.metrics(target), train_tokens=args.train_tokens,
                        validation_tokens=VALIDATION_TOKENS, train_lookahead=1, reused=reused,
                        parquet_files=manifest["parquet_files"], workers=args.workers))
    except AuditStopped:
        for partial in root.glob("*.partial"):
            partial.unlink(missing_ok=True)
        observer.report("stopped", dict(phase="tokenization", **progress.metrics(progress.tokens)))
        raise SystemExit(3) from None
    except Exception as error:
        observer.report("error", dict(phase="tokenization", error_type=type(error).__name__,
                                      message=redact(str(error))[:1400]))
        raise


if __name__ == "__main__":
    main()
