"""Run with python -m va_v1.regression on an idle Linux GPU, in a scratch working directory."""

from pathlib import Path
from unittest.mock import patch
import json, os, secrets, sys, tempfile, threading, signal
import torch
from scripts import va_v1_h200_hub as hub
from . import h200_client as client, train
from .safety import digest, Stop


def suite(root):
    out = root / "out"
    out.mkdir()
    client.OUTPUT = out
    hub.ROOT = root / "backup"
    hub.ROOT.mkdir()
    hub.SSD = root

    # Exercise the real HTTP handlers in an isolated scratch volume.
    def scratch_only(path):
        assert path == root / "backup"

    hub.storage = scratch_only
    os.environ.update(
        VA_H200_HUB_TOKEN=secrets.token_urlsafe(36),
        VA_RUN_ID="regression",
        VA_MAX_RUNTIME_SEC="1800",
        VA_PREFLIGHT="1",
    )
    srv = hub.server("127.0.0.1", 0, root, hub.ROOT)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    os.environ.update(VA_H200_HUB_URL=url, H200_KILL_SWITCH_URL=url + "/health")
    status = root / "regression" / "latest_status.json"
    latest = out / "latest.pt"
    best = out / "best.pt"
    receipt = out / "preflight_receipt.json"
    results = {}

    def run(extra="", code=0, epochs=2):
        client._client = None
        argv = [
            "test",
            "--output-dir",
            str(out),
            "--hook-module",
            "va_v1.h200_client",
            "--model",
            "VA-Nano",
            "--synthetic",
            "--dataset",
            "in100",
            "--workers",
            "0",
            "--batch-size",
            "32",
            "--micro-batch-size",
            "8",
            "--epochs",
            str(epochs),
            *extra.split(),
        ]
        got = 0
        with patch.object(sys, "argv", argv):
            try:
                train.train(train.options())
            except SystemExit as err:
                got = err.code
        assert got == code, (got, code)
        return json.loads(status.read_text())

    def load(p):
        return torch.load(p, map_location="cpu", weights_only=False)

    def save(state, p):
        train.disk(p.parent)
        torch.save(state, p)

    try:
        assert not client.client().check_kill_switch()
        status.parent.mkdir()
        stop = status.parent / "STOP"
        stop.touch()
        receipt.write_text("stale")
        row = run("--preflight --steps 20", 2)
        assert (
            row["status"] == "failed:remote"
            and row["global_step"] == 0
            and not receipt.exists()
        )
        results["interrupted_preflight"] = dict(
            exit=2, receipt=False, status=row["status"], step=0
        )
        stop.unlink()
        # Capture the real micro graph once. Reuse its persistent buffers between
        # cases with a full checkpoint restore and cleared gradients each time.
        Engine = train.Engine
        caches = []

        def capture(*args):
            engine = Engine(*args)
            caches.append(engine)
            return engine

        with patch.object(train, "Engine", capture):
            row = run("--preflight --steps 20")
        r = json.loads(receipt.read_text())
        assert (
            r["steps_completed"] == 20
            and r["restore_exact"]
            and r["finite"]
            and r["report_ok"]
            and r["backup_ok"]
        )
        assert all(
            (out / f).read_text() == "regression" for f in (".backup-ok", ".report-ok")
        )
        assert r["latest_sha256"] == digest(hub.ROOT / "regression" / "latest.pt")
        results["preflight"] = dict(r, breaks=caches[0].breaks, status=row["status"])
        os.environ["VA_PREFLIGHT"] = "0"
        (engine,) = caches
        model = engine.raw
        train.Engine = lambda *a: engine
        train.build = lambda *a: model
        engine.capture = lambda: engine.opt.zero_grad(set_to_none=False)
        latest.unlink()
        best.unlink()
        run("--stop-after 1")
        original = load(latest)
        orig_micro = engine.micro_step

        def term_during_update(*args):
            result = orig_micro(*args)
            if args[-1] == 0:
                os.kill(os.getpid(), signal.SIGTERM)
            return result

        with patch.object(engine, "micro_step", term_during_update):
            row = run("--resume auto")
        assert row["status"] == "stopped:signal" and row["global_step"] == 3
        assert load(latest)["global_step"] == 3 and digest(latest) == digest(
            hub.ROOT / "regression" / "latest.pt"
        )
        results["sigterm"] = dict(
            exit=0, status=row["status"], global_step=3, uploaded=True
        )
        save(original, latest)
        good = digest(latest)
        micro = engine.micro_step
        forward = model.forward

        def bad_loss(*args):
            return micro(*args) * float("nan")

        def bad_grad(*args):
            value = micro(*args)
            engine.params[0].grad.fill_(float("inf"))
            return value

        def bad_logits(*args):
            logits, *rest = forward(*args)
            return (logits * float("nan"), *rest)

        tests = dict(
            loss=patch.object(engine, "micro_step", bad_loss),
            grad=patch.object(engine, "micro_step", bad_grad),
            val=patch.object(model, "forward", bad_logits),
            health=patch.object(
                torch.linalg, "cond", return_value=torch.tensor(float("inf"))
            ),
        )
        for reason, inject in tests.items():
            with inject:
                row = run("--resume auto", 3)
            assert (
                digest(latest) == good and row["status"] == "failed:nonfinite_" + reason
            ), row
            assert all(row[k] is None for k in hub.FIELDS if k != "global_step")
            results[reason] = dict(
                before=good, after=digest(latest), status=row["status"], exit=3
            )
        drift = load(latest)
        drift["dataset_identity"]["manifest_hash"] = "bad"
        save(drift, latest)
        try:
            run("--resume auto")
        except ValueError as err:
            assert "dataset" in str(err)
        else:
            raise AssertionError("Checkpoint manifest change accepted")
        save(original, latest)
        with patch.object(train, "loaders", wraps=train.loaders):
            try:
                run("--resume auto --manifest-hash invalid")
            except ValueError as err:
                assert "manifest" in str(err)
            else:
                raise AssertionError("invalid manifest accepted")
        results["manifest_mismatch"] = "rejected"
        for epoch, score, path in [(10, 50.0, latest), (17, 60.0, best)]:
            fixture = load(latest)
            fixture.update(epoch=epoch, global_step=2 * epoch, best_top1=score)
            fixture["scheduler"]["step"] = 2 * epoch
            fixture["scheduler"]["recipe"]["cfg"]["epochs"] = 18
            save(fixture, path)
        high = digest(best)
        real_val = train.validate

        def score55(*args):
            return dict(real_val(*args), top1=55.0)

        with patch.object(train, "validate", score55):
            row = run("--resume auto --stop-after 11", epochs=18)
        assert (
            row["val_top1"] == 55
            and high == digest(best)
            and load(latest)["best_top1"] == 60
        )
        results["best"] = dict(
            before=high,
            after=digest(best),
            epoch=load(best)["epoch"],
            score=row["val_top1"],
            retained=load(latest)["best_top1"],
        )
        best.unlink()
        save(original, latest)
        clean = train.clean

        def interrupt(*args, **kwargs):
            if args[2]:
                raise Stop("remote")
            return clean(*args, **kwargs)

        with patch.object(train, "clean", interrupt):
            row = run("--resume auto")
        assert (
            row["status"] == "stopped:remote"
            and load(latest)["epoch"] == 2
            and not load(latest)["final_eval_done"]
        )
        raw = digest(latest)
        row = run("--resume auto")
        final = json.loads((out / "final_metrics.json").read_text())
        assert (
            row["status"] == "completed"
            and final["final_eval_done"]
            and raw == digest(latest)
        )
        assert all(row["folded_" + k] != None for k in ("top1", "top5", "ce", "ece15"))
        results["final_resume"] = dict(
            raw=raw, final_eval_done=True, telemetry=row, clean=final["clean_rms"]
        )
    finally:
        srv.shutdown()
        srv.server_close()
    return results


if __name__ == "__main__":
    if sys.platform != "linux":
        raise SystemExit("Use Linux scratch storage")
    train.disk(Path.cwd())
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
        results = suite(Path(d).resolve())
    Path("run/hard-regression.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    print("PASS", *results)
