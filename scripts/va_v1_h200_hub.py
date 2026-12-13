"""Run behind a TLS reverse proxy with URL logging disabled."""

import argparse
import hashlib
import hmac
import json
import math
import os
import re
import shutil
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SSD = Path("/Volumes/ssd")
ROOT = SSD / "VisionAlphabet/h200-backups"
FIELDS = [
    "val_top1",
    "val_top5",
    "val_ce",
    "train_loss",
    "clean_train_gap",
    "grad_norm",
    "s42_mem_cond",
    "ql_ratio",
    "long_pole_frac",
    "img_s",
    "eta_min",
    "peak_alloc_gib",
    "peak_reserved_gib",
    "global_step",
    "folded_top1",
    "folded_top5",
    "folded_ce",
    "folded_ece15",
]
LOCK = threading.Lock()


def require(condition, status=400):
    if not condition:
        raise ValueError(status)


def safe(root, name):
    path = root / name
    require(path.resolve() == path)
    return path


def valid(run):
    require(
        isinstance(run, str) and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,95}", run)
    )
    return run


def storage(root):
    require(root == ROOT and ROOT.resolve() == ROOT and SSD.is_mount(), 503)


def replace(path, chunks, digest=None):
    sha = hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            for chunk in chunks:
                sha.update(chunk)
                tmp.write(chunk)
            require(digest is None or sha.hexdigest() == digest)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def chunks(self, n):
        while n:
            data = self.rfile.read(min(n, 1 << 20))
            require(data)
            n -= len(data)
            yield data

    def dispatch(self):
        if self.command == "GET" and self.path == "/health":
            return "ok"
        _, action, *args = self.path.split("/")
        token = self.headers.get("X-VA-Token", "")
        require(hmac.compare_digest(token.encode(), self.server.token.encode()), 403)
        logs = self.server.logs
        if self.command == "GET":
            require(action == "stop" and len(args) == 1)
            return (
                "STOP"
                if safe(logs, valid(args[0])).joinpath("STOP").is_file()
                else "OK"
            )
        n = int(self.headers.get("Content-Length", "0"))
        require(0 < n <= 16 << 30)
        if action == "checkpoint":
            require(
                len(args) == 2 and args[1] in ("best.pt", "latest.pt", "metrics.json")
            )
            digest = self.headers.get("X-SHA256", "")
            require(re.fullmatch("[a-f0-9]{64}", digest))
            storage(ROOT)
            require(shutil.disk_usage(SSD).free >= max(50 << 30, n), 507)
            folder = safe(ROOT, valid(args[0]))
            folder.mkdir(parents=True, exist_ok=True)
            replace(safe(folder, args[1]), self.chunks(n), digest)
            return digest
        require(action == "report" and not args and n <= 16384)
        row = json.loads(b"".join(self.chunks(n)))
        require(isinstance(row, dict))
        run = valid(row["run_id"])
        require(set(row) == set(FIELDS + ["run_id", "epoch", "total_epochs", "status"]))
        require(
            type(row["epoch"]) is type(row["total_epochs"]) is int
            and 0 <= row["epoch"] <= row["total_epochs"]
            and row["total_epochs"] > 0
        )
        require(
            re.fullmatch(
                r"(?:running|completed|(?:stopped|failed):[A-Za-z0-9_-]{1,60})",
                row["status"],
            )
        )
        require(
            row["global_step"] is None
            or (type(row["global_step"]) is int and row["global_step"] >= 0)
        )
        for key in FIELDS:
            x = row[key]
            require(x is None or (type(x) in (int, float) and math.isfinite(x)))
        line = (json.dumps(row, allow_nan=False) + "\n").encode()
        with LOCK:
            folder = safe(logs, run)
            folder.mkdir(parents=True, exist_ok=True)
            with safe(folder, "telemetry.jsonl").open("ab", buffering=0) as f:
                f.write(line)
            replace(safe(folder, "latest_status.json"), [line])
            print(
                run,
                row["epoch"],
                row["status"],
                "top1",
                row["val_top1"],
                "loss",
                row["train_loss"],
                flush=True,
            )
        return "OK"

    def do_GET(self):
        self.connection.settimeout(60)
        try:
            body = self.dispatch()
            code = 200
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError) as e:
            code = e.args[0] if e.args and e.args[0] in (403, 503, 507) else 400
            body = "rejected"
        except OSError:
            code, body = 503, "unavailable"
        self.send_response(code)
        self.end_headers()
        self.wfile.write((body + "\n").encode())

    do_POST = do_GET


def server(host, port, logs, backup=ROOT):
    token = os.getenv("VA_H200_HUB_TOKEN", "")
    if not re.fullmatch("[A-Za-z0-9_-]{32,}", token):
        raise SystemExit("Invalid VA_H200_HUB_TOKEN")
    storage(backup)
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.logs = logs.resolve()
    srv.token = token
    return srv


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--log-dir", type=Path, default=Path("outputs/h200-logs"))
    parser.add_argument("--backup-dir", type=Path, default=ROOT)
    a = parser.parse_args()
    try:
        server(a.host, a.port, a.log_dir, a.backup_dir).serve_forever()
    except ValueError:
        raise SystemExit("Requires mounted SSD and fixed backup root")
