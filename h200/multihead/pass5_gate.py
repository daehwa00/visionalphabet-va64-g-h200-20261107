"""Whole H200 Pass 5 operator parity and model checks."""

import json
import math
from pathlib import Path
import subprocess
import sys

from v8_backbone import PASS5_VARIANTS


def run_pass5_gate(dataset, observer, schema):
    def emit(event, **data):
        observer.report(event, dict(schema=schema, **data))

    def run(name, script, *args):
        observer.check_stop()
        emit("gate1_check_started", check=name)
        proc = subprocess.run([sys.executable, "-u", str(Path(__file__).with_name(script)), *args],
                              stdout=subprocess.PIPE, text=True)
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}: {proc.stdout[-900:]}")
        return proc.stdout.splitlines()

    try:
        raw = run("fp64_recurrence", "v8_wavefront_verify.py")
        values = [[float(x) for x in line.split()[5:]] for line in raw if line.startswith("parity ")]
        assert len(values) == 40 and all(len(row) == 4 for row in values)
        assert all(math.isfinite(x) for row in values for x in row)
        assert any(line.startswith("standalone_compile 1 0 ") for line in raw)
        forward = max(row[0] for row in values)
        adjoint = max(max(row[1:]) for row in values)
        assert max(forward, adjoint) <= 1e-5
        emit("gate1_recurrence", cases=len(values), forward_max=forward, adjoint_max=adjoint, graph_breaks=0)

        for fixed, count in ((False, 21), (True, 7)):
            label = "zerophase" if fixed else "pass5"
            options = ("--zero-phase",) if fixed else ()
            rows = [json.loads(line) for line in run(label + "_fused", "v8_fused_verify.py", *options)
                    if line.startswith("{")]
            assert len(rows) == count
            forward = max(row["forward"] for row in rows)
            adjoint = max(row.get("fp32_adjoint", max(row["adjoint"])) for row in rows)
            compressed = max(row.get("compression_delta", 0) for row in rows)
            assert max(forward, adjoint) <= 1e-5 and compressed <= 5e-4
            emit("gate1_fused", specialization=label, cases=count, forward_max=forward,
                 adjoint_max=adjoint, compressed_delta_max=compressed)

        origin = [line.split() for line in run("fp32_origin", "v8_model_verify.py", "origin",
                    "--pass5", "--require") if line.startswith("origin ")]
        assert tuple(row[1] for row in origin) == PASS5_VARIANTS
        for _, variant, device, precision, finite, exact, error, scale in origin:
            assert device == "cuda:0" and precision == "fp32" and finite == "True"
            assert float(error) <= 1e-5
            emit("gate1_origin", architecture=variant, max_abs=float(error), bitwise=exact=="True",
                 max_baseline_logit=float(scale))

        for variant in PASS5_VARIANTS:
            stability = [json.loads(line) for line in run(
                "stability_" + variant, "pass5_verify.py", "stability", variant,
                "--dataset-root", str(dataset / "train"), "--training-caps") if line.startswith("{")]
            assert len(stability)==1
            row=stability[0]
            assert tuple(row[k] for k in ("b","d","b_max","d_max")) == (.70,.35,1.,.5)
            assert row["images"]==32 and 0 < row["ratio"] <= 2.5
            assert all(len(row[mode]["maxima"]) == 14 for mode in ("open","active"))
            emit("gate1_stability", **row)

        for variant in PASS5_VARIANTS:
            gradients = [line for line in run("gradient_" + variant, "v8_model_verify.py",
                         "gradient", "--variant", variant, "--require") if line.startswith("gradient ")]
            assert len(gradients)==2
            assert gradients[1].endswith("bad [] zero_control [] zero_inherited [] breaks 0")
            emit("gate1_gradient", architecture=variant, backward=2, graph_breaks=0,
                 finite_nonzero_learned_gradients=True, loss=float(gradients[1].split()[4]))
    except (AssertionError, RuntimeError, ValueError, KeyError) as error:
        emit("gate1_failed", error_type=type(error).__name__, message=str(error)[:1000])
        raise
