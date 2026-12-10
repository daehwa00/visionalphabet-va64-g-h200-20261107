"""Run the Pass 2 checks in fresh processes before allocating benchmark graphs."""

import json
import math
from pathlib import Path
import subprocess
import sys

from architecture import WAVEFRONT_VARIANTS


def run_gate(dataset_root, observer, schema, *, quick=False):
    def emit(event, **data):
        observer.report(event, dict(schema=schema, **data))

    def run(name, script, *args):
        observer.check_stop()
        emit("gate1_check_started", check=name)
        process = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).with_name(script)), *args],
            stdout=subprocess.PIPE, text=True,
        )
        if process.returncode:
            raise RuntimeError(f"Gate 1 check {name} exited {process.returncode}: {process.stdout[-900:]}")
        return process.stdout.splitlines()

    def check():
        if not quick:
            raw = run("fp64_recurrence", "v8_wavefront_verify.py")
            errors = [[float(v) for v in line.split()[5:]] for line in raw if line.startswith("parity ")]
            assert len(errors) == 40 and all(len(row) == 4 for row in errors)
            assert all(math.isfinite(value) for row in errors for value in row)
            forward = max(row[0] for row in errors)
            adjoint = max(max(row[1:]) for row in errors)
            assert forward <= 1e-12 and adjoint <= 1e-10
            assert any(line.startswith("standalone_compile 1 0 ") for line in raw)
            emit("gate1_fp64_recurrence", cases=len(errors), forward_max=forward, adjoint_max=adjoint,
                 graph_breaks=0)

            fused = [json.loads(line) for line in run("fused_observation", "v8_fused_verify.py") if line.startswith("{")]
            assert len(fused) == 21
            for row in fused:
                emit("gate1_fused_case", **row)
            forward = max(row["forward"] for row in fused)
            fp32 = max(row.get("fp32_adjoint", max(row["adjoint"])) for row in fused)
            compressed = max(row.get("compression_delta", 0) for row in fused)
            assert max(forward, fp32) <= 1e-5 and compressed <= 5e-4
            emit("gate1_fused_complete", cases=len(fused), forward_max=forward,
                 fp32_adjoint_max=fp32, compressed_adjoint_delta_max=compressed)

        origin = run("fp32_origin", "v8_model_verify.py", "origin", "--require")
        rows = [line.split() for line in origin if line.startswith("origin ")]
        assert tuple(row[1] for row in rows) == WAVEFRONT_VARIANTS
        for _, variant, device, precision, finite, exact, difference, scale in rows:
            assert device == "cuda:0" and precision == "fp32" and finite == "True"
            assert float(difference) <= 1e-5
            emit("gate1_origin", architecture=variant, finite=True, bitwise=exact == "True",
                 max_abs=float(difference), max_baseline_logit=float(scale))

        feedback = run("real_image_feedback", "v8_feedback_audit.py", "--dataset-root", str(dataset_root / "train"))
        feedback = [json.loads(line) for line in feedback if line.startswith("{")]
        assert len(feedback) == 1
        stability = feedback[0]
        assert stability["images"] == 32 and 0 < stability["ratio"] <= 10
        assert stability["active"]["b_max"] == 0.5 and stability["active"]["d_max"] == 0.25
        assert len(stability["active"]["maxima"]) == 14
        emit("gate1_feedback_stability", **stability)

        if not quick:
            for variant in WAVEFRONT_VARIANTS:
                lines = run("compiled_gradient_" + variant, "v8_model_verify.py",
                            "gradient", "--variant", variant, "--require")
                gradients = [line for line in lines if line.startswith("gradient ")]
                assert len(gradients) == 2
                assert gradients[1].endswith("bad [] zero_control [] zero_inherited [] breaks 0")
                emit("gate1_gradient", architecture=variant, backward=2, graph_breaks=0,
                     finite_nonzero_learned_gradients=True, loss=float(gradients[1].split()[4]))

    try:
        check()
    except (AssertionError, RuntimeError, ValueError, KeyError) as error:
        emit("gate1_failed", check_error=type(error).__name__, message=str(error)[:900])
        raise
