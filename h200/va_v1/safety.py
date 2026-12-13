"""Collective failure decisions, atomic receipts and cooperative process signals."""

import hashlib
import json
import math
import os
import signal
from pathlib import Path


class Stop(Exception):
    pass


class Diverged(Stop):
    pass


term_requested = []


def install_term():
    flag = term_requested
    flag.clear()

    def mark(signum, frame):
        flag.append(True)

    signal.signal(signal.SIGTERM, mark)
    return flag


def atomic(path, row):
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("w") as stream:
            json.dump(row, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            sha.update(buf)
    return sha.hexdigest()


def verify_receipt(out, model, run, dataset, micro, steps=20):
    r = json.loads((out / "preflight_receipt.json").read_text())
    expected = dict(
        run_id=run,
        model=model,
        dataset=dataset,
        steps_completed=steps,
        target_steps=steps,
        restore_exact=True,
        finite=True,
        report_ok=True,
        backup_ok=True,
        world=1,
        micro_batch=micro,
        batch_size=2048,
        synthetic=False,
    )
    if (
        any(type(r.get(k)) is not type(v) or r[k] != v for k, v in expected.items())
        or not all(
            (out / f).read_text().strip() == run for f in (".report-ok", ".backup-ok")
        )
        or digest(out / "latest.pt") != r.get("latest_sha256")
    ):
        raise ValueError("Incomplete or mismatched preflight")


def finite_tree(x):
    if isinstance(x, dict):
        return all(map(finite_tree, x.values()))
    if isinstance(x, (list, tuple)):
        return all(map(finite_tree, x))
    return not isinstance(x, float) or math.isfinite(x)


def require_all(ok, reason):
    import torch
    import torch.distributed as dist

    valid = torch.as_tensor(ok, device="cuda", dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not bool(valid):
        raise Diverged(reason)


if __name__ == "__main__":
    import sys

    verify_receipt(
        Path(sys.argv[1]),
        sys.argv[2],
        os.environ["VA_RUN_ID"],
        sys.argv[3],
        int(sys.argv[4]),
    )
