"""Paired tests run in fresh processes with isolated imports and code caches."""
import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zlib

import numpy as np
from bench_h200_v3 import DEFAULT, GRAPH, ROOT, Supervisor
from telemetry import Telemetry


def compare(left, right, base, candidate, batch, mode, other_mode):
    a = np.load(base / f"{batch}-{mode}.npy").astype(np.float64)
    b = np.load(candidate / f"{batch}-{other_mode}.npy").astype(np.float64)
    delta = a - b
    cuts = np.cumsum(left["gradient_sizes"])[:-1]
    relative = [np.linalg.norm(d) / max(np.linalg.norm(g), 1e-30)
                for d, g in zip(np.split(delta, cuts), np.split(a, cuts))]
    return dict(loss_relative=abs(left["step0_loss"]-right["step0_loss"])/left["step0_loss"],
                global_gradient_relative=np.linalg.norm(delta)/np.linalg.norm(a),
                tensor_p99_relative=np.percentile(relative, 99), exact=bool(np.array_equal(a,b)),
                nonfinite=int((~np.isfinite(b)).sum()))


def main():
    summary = {"commit": os.environ["H200_AUDIT_COMMIT"], "cases": {}, "errors": {}, "parity": {}}
    paths = os.environ["PYTHONPATH"]
    telemetry = Telemetry()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        scratch = Path(tmp)
        for arm in ("baseline", "hopper_opt"):
            folder = scratch / arm
            folder.mkdir()
            os.environ["PYTHONPATH"] = (
                str(ROOT/"baseline/src")+":"+str(ROOT/"baseline/scripts")+":"+paths
                if arm == "baseline" else paths)
            os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(ROOT/"cache"/arm)
            run = Supervisor(telemetry, folder)
            if arm == "baseline":
                env = run.invoke("environment")
                assert env and env["whole_h200"], env
            for batch in (1024, 512, 2048):
                for mode in (DEFAULT, GRAPH):
                    run.invoke("synthetic", mode, batch, timeout=180)
            # Keep real-batch gradients separate from synthetic parity snapshots.
            run.scratch = folder/"real"
            run.scratch.mkdir()
            for mode in (DEFAULT, GRAPH):
                row = run.invoke("real", mode, 1024, 16, timeout=180)
                if arm == "hopper_opt" and row and (row.get("pct_of_same_mode_synthetic") or 100) < 95:
                    run.invoke("worker_sweep", mode, 1024, 24, timeout=150)
            run.invoke("profile", DEFAULT, 1024, 16, timeout=180)
            summary["cases"][arm] = run.rows
            summary["errors"][arm] = run.errors
        for batch in (512,1024):
            for lhs, mode, other_mode in (("baseline",DEFAULT,DEFAULT),("baseline",GRAPH,GRAPH),
                                          ("hopper_opt",DEFAULT,GRAPH)):
                right = summary["cases"]["hopper_opt"].get(f"synthetic/{batch}/{other_mode}/0")
                left = summary["cases"][lhs].get(f"synthetic/{batch}/{mode}/0")
                if right and left:
                    summary["parity"][f"{batch}/{lhs}-{mode}/{other_mode}"] = compare(
                        left,right,scratch/lhs,scratch/"hopper_opt",batch,mode,other_mode)
    for rows in summary["cases"].values():
        for row in rows.values():
            row.pop("gradient_sizes",None)
    data = json.dumps(summary, allow_nan=False).encode()
    (ROOT/"paired.json").write_bytes(data)
    print("HOPPER_RESULT",hashlib.sha256(data).hexdigest(),
          base64.b64encode(zlib.compress(data,9)).decode(),flush=True)


if __name__ == "__main__":
    main()
