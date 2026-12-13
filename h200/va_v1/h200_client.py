"""Rank-zero callbacks. Trainer owns synchronization, state capture and clean exit."""

import threading
import signal
from contextlib import contextmanager
from .safety import term_requested
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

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
OUTPUT = Path("/app/output")


class Direct(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


@contextmanager
def time_limit(seconds):
    # Socket timeouts alone allow arbitrarily slow streaming. The trainer
    # invokes callbacks on the main thread of a Linux process.
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "setitimer"
    ):
        yield
        return

    def expire(*_):
        raise TimeoutError("HTTP budget exhausted")

    old = signal.signal(signal.SIGALRM, expire)
    previous = signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        signal.setitimer(signal.ITIMER_REAL, *previous)


def request(url, data=None, headers=None, timeout=3):
    for attempt in range(1 if hasattr(data, "seek") else 2):
        try:
            if hasattr(data, "seek"):
                data.seek(0)
            with (
                time_limit(timeout),
                build_opener(Direct).open(
                    Request(url, data, headers or {}), timeout=timeout
                ) as response,
            ):
                return response.read(4096).decode().strip()
        except (OSError, ValueError, HTTPException) as error:
            print("H200 request failed", type(error).__name__, flush=True)
            if not attempt:
                time.sleep(0.2)
    return None


class H200Client:
    def __init__(self, run_id=None, max_runtime_sec=None, ckpt_every=10):
        self.run = run_id or os.environ["VA_RUN_ID"]
        self.url = os.environ["VA_H200_HUB_URL"].rstrip("/")
        self.token = os.environ["VA_H200_HUB_TOKEN"]
        self.github = os.environ["H200_KILL_SWITCH_URL"]
        if not re.fullmatch("[A-Za-z0-9_-]{32,}", self.token) or not re.fullmatch(
            "[A-Za-z0-9_][A-Za-z0-9_-]{0,95}", self.run
        ):
            raise ValueError("Invalid credentials or run ID")
        for url in (self.url, self.github):
            if not url.startswith(("https://", "http://127.0.0.1:")):
                raise ValueError("Requires HTTPS")
        runtime = float(max_runtime_sec or os.environ["VA_MAX_RUNTIME_SEC"])
        if not math.isfinite(runtime) or runtime <= 0 or ckpt_every < 1:
            raise ValueError("Invalid limits")
        self.deadline = (
            float(os.getenv("VA_STARTED", time.time()))
            + runtime
            - min(300, runtime * 0.2)
        )
        self.every = ckpt_every
        self.next_poll = 0
        self.reason = ""
        self.last = {}
        self.preflight = os.getenv("VA_PREFLIGHT") == "1"
        self.outage = float(os.getenv("VA_MAX_OUTAGE_SEC", "600"))
        if not math.isfinite(self.outage) or self.outage <= 0:
            raise ValueError("Invalid outage budget")
        self.failures = {}
        self.backups = {}
        self.spool = OUTPUT / ("unsent-" + self.run + ".json")
        self.pending = json.loads(self.spool.read_text()) if self.spool.exists() else []

    def call(self, route, data=None, headers=None, timeout=2):
        return request(
            self.url + route,
            data,
            {"X-VA-Token": self.token, **(headers or {})},
            timeout,
        )

    def track(self, key, ok):
        if ok:
            self.failures.pop(key, None)
        else:
            self.failures.setdefault(key, time.monotonic())

    def flush(self):
        from .safety import atomic

        if self.pending:
            atomic(self.spool, self.pending)
        while self.pending:
            ok = (
                self.call(
                    "/report",
                    json.dumps(self.pending[0], allow_nan=False).encode(),
                    {"Content-Type": "application/json"},
                )
                == "OK"
            )
            self.track("report", ok)
            if not ok:
                return False
            self.pending.pop(0)
            if self.pending:
                atomic(self.spool, self.pending)
                if term_requested:
                    return False
        self.spool.unlink(missing_ok=True)
        return True

    def flush_final(self):
        while self.pending or self.backups:
            if self.should_stop()[0]:
                return False
            time.sleep(min(1, self.outage))
        return True

    def on_stop(self, detail):
        return self.report_epoch(detail)

    def report_epoch(self, metrics=None, **kwargs):
        m = {**(metrics or {}), **kwargs}
        row = dict(
            run_id=self.run,
            epoch=int(m.get("epoch", 0)),
            total_epochs=int(m.get("total_epochs", os.getenv("VA_EPOCHS", 300))),
            status=m.get("status", "running"),
        )
        for key in FIELDS:
            value = m.get(key)
            if value is not None and not math.isfinite(float(value)):
                self.reason = "nonfinite_" + (
                    "loss" if key == "train_loss" else "health"
                )
                value = None
            row[key] = None if value is None else float(value)
        if (row["train_loss"] or 0) > float(os.getenv("VA_MAX_LOSS", "100")):
            self.reason = "diverged"
        if row["global_step"] is not None:
            row["global_step"] = int(row["global_step"])
        if self.reason and row["status"] in ("running", "completed"):
            row["status"] = "failed:" + self.reason
        self.last = row
        self.pending.append(row)
        ok = self.flush()
        if self.preflight and ok and row["status"] == "completed":
            (OUTPUT / ".report-ok").write_text(self.run)
        return ok

    def on_epoch_end(self, metrics):
        ok = self.report_epoch(metrics)
        if metrics.get("status") == "completed" and not self.preflight:
            return ok and not self.backups
        return ok

    def check_kill_switch(self):
        remote = request(self.github, headers={"Cache-Control": "no-cache"}, timeout=2)
        local = self.call(f"/stop/{self.run}")
        self.track("control", remote is not None and local in ("OK", "STOP"))
        return local == "STOP" or any(
            x.strip() == "STOP" for x in (remote or "").splitlines()
        )

    def should_stop(self):
        now = time.monotonic()
        if not self.reason and time.time() >= self.deadline:
            self.reason = "timeout"
        if not self.reason and (term_requested or (OUTPUT / "STOP").exists()):
            self.reason = "signal"
        if not self.reason and any(
            now - start >= self.outage for start in self.failures.values()
        ):
            self.reason = "telemetry_outage"
        if not self.reason and (self.preflight or now >= self.next_poll):
            self.next_poll = now + min(30, self.outage / 2)
            if self.check_kill_switch():
                self.reason = "remote"
            if not self.reason:
                if self.pending:
                    self.flush()
                for kind, (path, epoch) in list(self.backups.items()):
                    self.on_checkpoint_saved(path, kind, epoch)
            if self.preflight and self.failures:
                self.reason = "telemetry_outage"
        if not self.reason and time.time() >= self.deadline:
            self.reason = "timeout"
        if not self.reason and (term_requested or (OUTPUT / "STOP").exists()):
            self.reason = "signal"
        return bool(self.reason), self.reason

    def on_checkpoint_saved(self, path, kind, epoch):
        from .safety import digest

        path = Path(path)
        if (
            kind not in ("best", "latest")
            or path.resolve() != (OUTPUT / f"{kind}.pt").absolute()
        ):
            raise ValueError("Unexpected checkpoint")
        sha = digest(path)
        with path.open("rb") as stream:
            ok = (
                self.call(
                    f"/checkpoint/{self.run}/{path.name}",
                    stream,
                    {"X-SHA256": sha, "Content-Length": str(path.stat().st_size)},
                    timeout=8,
                )
                == sha
            )
        self.track(kind, ok)
        if ok:
            self.backups.pop(kind, None)
            if self.preflight and kind == "latest":
                (OUTPUT / ".backup-ok").write_text(self.run)
        else:
            self.backups[kind] = (path, epoch)
            print("Backup pending", kind, epoch, flush=True)
        return ok

    def save_and_backup_checkpoint(self, state, epoch, is_best=False, force=False):
        # Raw bytes support a stdlib-only storage test.
        if sys.platform == "darwin" and not OUTPUT.resolve().is_relative_to(
            Path("/Volumes/ssd/VisionAlphabet/h200-backups")
        ):
            raise ValueError("External SSD required on Mac")
        results = []
        for kind, save in (
            ("latest", force or self.reason or epoch % self.every == 0),
            ("best", is_best),
        ):
            if not save:
                continue
            subprocess.run(["df", "-h", str(OUTPUT)], check=True)
            dest = OUTPUT / f"{kind}.pt"
            with tempfile.NamedTemporaryFile(dir=OUTPUT, delete=False) as f:
                try:
                    if isinstance(state, bytes):
                        f.write(state)
                    else:
                        import torch

                        torch.save(state, f)
                    f.flush()
                    os.fsync(f.fileno())
                    f.close()
                    os.replace(f.name, dest)
                finally:
                    Path(f.name).unlink(missing_ok=True)
            results.append(self.on_checkpoint_saved(dest, kind, epoch))
        return all(results)


_client = None


def client():
    global _client
    if _client is None:
        _client = H200Client(ckpt_every=int(os.getenv("VA_CKPT_EVERY", 10)))
    return _client


def on_epoch_end(metrics):
    return client().on_epoch_end(metrics)


def on_checkpoint_saved(path, kind, epoch):
    return client().on_checkpoint_saved(path, kind, epoch)


def on_stop(detail):
    return client().on_stop(detail)


def flush_final():
    return client().flush_final()


def should_stop() -> tuple[bool, str]:
    return client().should_stop()


def report_epoch(*args, **kwargs):
    return client().report_epoch(*args, **kwargs)


def check_kill_switch():
    return client().check_kill_switch()


def save_and_backup_checkpoint(*args, **kwargs):
    return client().save_and_backup_checkpoint(*args, **kwargs)


if __name__ == "__main__":
    c = client()
    if sys.argv[1] == "guard":
        if c.preflight:
            for name in (".report-ok", ".backup-ok", "preflight_receipt.json"):
                (OUTPUT / name).unlink(missing_ok=True)
        if c.check_kill_switch() or c.failures:
            raise SystemExit("Stop requested")
        if c.preflight:
            c.deadline = 0
            if c.should_stop() != (True, "timeout"):
                raise SystemExit("Stop dry run failed")
