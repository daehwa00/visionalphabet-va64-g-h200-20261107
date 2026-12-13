"""From project root run python3 -B -m h200.va_v1.selftest."""

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from scripts import va_v1_h200_hub as hub

from . import h200_client as client


def test(tmp):
    for bad in ("", "a" * 31, "!" * 32):
        os.environ["VA_H200_HUB_TOKEN"] = bad
        try:
            hub.server("127.0.0.1", 0, tmp)
        except SystemExit:
            continue
        raise AssertionError("Invalid token accepted")
    token = secrets.token_urlsafe(36)
    os.environ["VA_H200_HUB_TOKEN"] = token
    try:
        hub.server("127.0.0.1", 0, tmp, tmp)
    except ValueError:
        pass
    else:
        raise AssertionError("Unsafe backup root")
    srv = hub.server("127.0.0.1", 0, tmp)
    url = f"http://127.0.0.1:{srv.server_port}"
    run = "_selftest_va_v1"
    dest = hub.ROOT / run
    dest.mkdir(parents=True, exist_ok=False)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        os.environ.update(
            VA_RUN_ID=run,
            VA_H200_HUB_URL=url,
            H200_KILL_SWITCH_URL=url + "/health",
            VA_PREFLIGHT="0",
            VA_MAX_RUNTIME_SEC="600",
            VA_STARTED=str(time.time()),
        )
        client.OUTPUT = dest / "source"
        client.OUTPUT.mkdir()
        c = client.H200Client()
        assert urlopen(url + "/health").read() == b"ok\n"
        base = f"/checkpoint/{run}/"
        for route, code in [
            ("/report", 403),
            (base + "epoch_10.pt", 400),
            (base + "latest.pt", 400),
            ("/checkpoint/../latest.pt", 400),
            ("/report", 400),
        ]:
            try:
                urlopen(
                    Request(
                        url + route,
                        b"{}",
                        {
                            "X-SHA256": "0" * 64,
                            "X-VA-Token": token if code != 403 else "invalid",
                        },
                    )
                )
            except HTTPError as e:
                assert e.code == code
            else:
                raise AssertionError("Invalid request accepted")
        with patch.object(
            hub.shutil, "disk_usage", return_value=SimpleNamespace(free=49 << 30)
        ):
            try:
                urlopen(
                    Request(
                        url + base + "latest.pt",
                        b"ok",
                        {
                            "X-VA-Token": token,
                            "X-SHA256": hashlib.sha256(b"ok").hexdigest(),
                        },
                    )
                )
            except HTTPError as e:
                assert e.code == 507
            else:
                raise AssertionError("Low disk accepted")
        assert not (dest / "latest.pt").exists()
        print("PASS auth, health, paths, schema, digest rejection")
        assert c.on_epoch_end(dict(epoch=10, **dict.fromkeys(hub.FIELDS, 1.0)))
        folder = tmp / run
        assert (
            json.loads((folder / "telemetry.jsonl").read_text())
            == json.loads((folder / "latest_status.json").read_text())
            == c.last
        )
        assert not c.check_kill_switch()
        assert set(client.FIELDS) == set(hub.FIELDS) and {
            "global_step",
            "peak_alloc_gib",
            "peak_reserved_gib",
            "folded_top1",
            "folded_top5",
            "folded_ce",
            "folded_ece15",
        } <= set(hub.FIELDS)
        try:
            urlopen(url + "/stop/" + run)
        except HTTPError as error:
            assert error.code == 403
        else:
            raise AssertionError("missing X-VA-Token accepted")
        from .safety import verify_receipt, digest

        print("PASS X-VA-Token and extended schema")
        (tmp / "github").mkdir()
        (tmp / "github" / "STOP").touch()
        real = client.request

        def remote_stop(route, *a, **kw):
            if route == c.github:
                assert "X-VA-Token" not in kw.get("headers", {})
                return "STOP"
            return real(route, *a, **kw)

        with patch.object(client, "request", remote_stop):
            assert c.check_kill_switch()
        (tmp / "github" / "STOP").unlink()
        c.deadline = 0
        assert c.should_stop() == (True, "timeout")
        c = client.H200Client()
        (folder / "STOP").touch()
        assert c.check_kill_switch() and c.should_stop() == (True, "remote")
        (folder / "STOP").unlink()
        c = client.H200Client()
        data = os.urandom(1100000)
        assert (
            c.save_and_backup_checkpoint(data, 9) and not (dest / "latest.pt").exists()
        )
        assert c.save_and_backup_checkpoint(data, 10, True)
        for name in ("best.pt", "latest.pt"):
            assert (
                hashlib.sha256((dest / name).read_bytes()).digest()
                == hashlib.sha256(data).digest()
            )
        receipt = dict(
            run_id=run,
            model="VA-Nano",
            dataset="in1k",
            steps_completed=20,
            target_steps=20,
            restore_exact=True,
            finite=True,
            report_ok=True,
            backup_ok=True,
            world=1,
            micro_batch=1024,
            batch_size=2048,
            synthetic=False,
            latest_sha256=digest(client.OUTPUT / "latest.pt"),
        )
        for file in (".report-ok", ".backup-ok"):
            (client.OUTPUT / file).write_text(run)
        for edit in [
            {},
            {"steps_completed": 0},
            {"restore_exact": False},
            {"model": "wrong"},
            {"run_id": "other"},
            {"latest_sha256": "stale"},
            {"synthetic": True},
        ]:
            (client.OUTPUT / "preflight_receipt.json").write_text(
                json.dumps(dict(receipt, **edit))
            )
            try:
                verify_receipt(client.OUTPUT, "VA-Nano", run, "in1k", 1024)
            except ValueError:
                assert edit
            else:
                assert not edit
        print("PASS receipt identity, completion and SHA checks")
        assert c.report_epoch(epoch=11, train_loss=float("nan"))
        assert c.should_stop() == (True, "nonfinite_loss")
        assert (
            json.loads((folder / "latest_status.json").read_text())["status"]
            == "failed:nonfinite_loss"
        )
        c = client.H200Client()
        with patch.object(client, "request", return_value=None):
            assert not c.report_epoch(epoch=12)
            assert not c.report_epoch(epoch=13)
        c = client.H200Client()
        assert c.report_epoch(epoch=14, status="completed")
        rows = list(
            map(json.loads, (folder / "telemetry.jsonl").read_text().splitlines())
        )
        assert [r["epoch"] for r in rows[-3:]] == [12, 13, 14] and not c.spool.exists()
        with patch.dict(os.environ, VA_MAX_OUTAGE_SEC="0.03"):
            for kind in ("control", "report"):
                c = client.H200Client()
                with patch.object(client, "request", return_value=None):
                    if kind == "control":
                        assert not c.should_stop()[0]
                    else:
                        assert not c.report_epoch(epoch=15)
                    time.sleep(0.04)
                    assert c.should_stop() == (True, "telemetry_outage")
                assert c.on_stop(
                    dict(epoch=15, global_step=42, status="stopped:telemetry_outage")
                )
                assert (
                    c.last["val_top1"] is None
                    and c.last["status"] == "stopped:telemetry_outage"
                )
        print("PASS replay, bounded outage stop, sanitized divergence, backup cadence")
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(dest)
    script = Path(__file__).with_name("launch_va_v1.sh")
    for args in [
        ["--hook-module", "other"],
        ["--synthetic"],
        ["--preflight"],
        ["--output-dir", "elsewhere"],
        ["--steps", "1"],
    ]:
        assert (
            subprocess.run(
                ["bash", str(script), "--preflight", "VA-Nano", *args],
                capture_output=True,
            ).returncode
            == 2
        )
    print("PASS launcher allowlist")
    p = subprocess.Popen(
        ["bash", str(script), "--trap-test"],
        env=dict(os.environ, VA_TEST_LOG_DIR=str(tmp)),
        stdout=subprocess.DEVNULL,
    )
    try:
        for _ in range(150):
            if (tmp / "run.log").exists() and "ready" in (tmp / "run.log").read_text():
                break
            time.sleep(0.04)
        else:
            raise AssertionError("No live log")
        p.terminate()
        assert p.wait(timeout=6) == 143
        assert "cooperative SIGTERM" in (tmp / "final_tail.log").read_text()
        assert "tail flushed" in (tmp / "final_tail.log").read_text()
        assert "signal=TERM" in (tmp / "exit.status").read_text()
    finally:
        if p.poll() is None:
            p.kill()
    print("PASS TERM and log tail")
    patterns = [
        r"gh[pousr]_[\w]{30,}|github_pat_\w{30,}|AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY",
        r'(?i)(?:token|password|secret)\s*=\s*["\x27][\w-]{16,}',
        r"\b(?:10|192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.\d{1,3}){2,3}\b",
    ]
    for path in [Path(hub.__file__), *script.parent.glob("*")]:
        if path.is_file() and path.suffix in ("", ".py", ".sh", ".md", ".json", ".cpp"):
            sample = path.read_bytes()
            if b"\0" in sample:
                continue
            try:
                source = sample.decode("utf-8")
            except UnicodeDecodeError:
                continue
            assert token not in source and not any(
                re.search(pattern, source) for pattern in patterns
            ), path
    print("PASS secret scan 0 findings")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        test(Path(d))
