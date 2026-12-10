"""Gate the verified Fast Suite on the allocated H200."""

import json
import math
from pathlib import Path
import subprocess
import sys

from architecture import AXIAL_VARIANTS, N2LATE, N2LATE_CAP10


def run_fast_gate(dataset, root, observer, schema):
    def emit(event, **data):
        observer.report(event, dict(schema=schema, **data))

    def run(name, script, *args):
        observer.check_stop()
        emit("gate1_check_started", check=name)
        result = subprocess.run(
            [sys.executable, "-u", str(Path(__file__).with_name(script)), *args],
            stdout=subprocess.PIPE, text=True,
        )
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}: {result.stdout[-900:]}")
        return result.stdout.splitlines()

    try:
        n2 = [json.loads(row) for row in run("n2late_standalone", "v83_verify.py",
              "--output", str(root / "n2late-gate.json")) if row.startswith("{")]
        assert len(n2) == 1 and n2[0]["standalone_pass"]
        cases = n2[0]["standalone"]
        assert len(cases) == 16
        forward = max(row["precast_forward"] for row in cases)
        adjoint = max(max(row["precast_adjoint"]) for row in cases)
        assert all(math.isfinite(x) and x <= 1e-5 for x in (forward, adjoint))
        physical = n2[0]["physical"]
        assert all(physical[mode]["residual"] == 0.0 and physical[mode]["cuda_observation_abs_max"] <= 1e-5
                   for mode in ("open", "active"))
        emit("gate1_n2late", cases=len(cases), precast_forward_max=forward, precast_adjoint_max=adjoint,
             anti_hermitian_residual=0.0, physical_diagnostic=physical)

        axial = [json.loads(row) for row in run("axial_fused_and_recurrence", "v8_axial_verify.py", "parity")
                 if row.startswith("{")]
        observations = [row for row in axial if row.get("kind") in ("early", "late")]
        recurrence = [row for row in axial if row.get("kind") == "recurrence"]
        assert len(observations) == 40 and len(recurrence) == 32
        assert any(row.get("cases") == 40 and row["failures"] == [] for row in axial)
        for name, cases in (("fused", observations), ("recurrence", recurrence)):
            forward = max(row["forward"] for row in cases)
            adjoint = max(row["fp32_adjoint"] if "fp32_adjoint" in row else max(row["adjoint"]) for row in cases)
            compressed = max(row.get("compression_delta", 0.) for row in cases)
            assert max(forward, adjoint) <= 1e-5 and compressed <= 5e-4
            emit("gate1_axial_parity", check=name, cases=len(cases), forward_max=forward,
                 adjoint_max=adjoint, compressed_delta_max=compressed)

        origins = [json.loads(row) for row in run("axial_origin", "v8_axial_verify.py", "origin-gpu")
                   if row.startswith("{")]
        assert tuple(row["variant"] for row in origins) == AXIAL_VARIANTS
        for row in origins:
            assert row["device"] == "cuda:0" and row["abs_max"] <= 1e-5
            emit("gate1_axial_origin", **row)

        for variant in (N2LATE, AXIAL_VARIANTS[1]):
            stability = [json.loads(row) for row in run("stability_" + variant, "v8_fast_verify.py",
                         "stability", variant, "--dataset-root", str(dataset / "train")) if row.startswith("{")]
            assert len(stability) == 2
            for row, expected in zip(stability, ((.35,.15,.5,.25),(.70,.35,1.,.5)), strict=True):
                assert tuple(row[k] for k in ("b", "d", "b_max", "d_max")) == expected
                assert row["variant"] == variant and row["images"] == 32 and 0 < row["ratio"] <= 2.5
                assert all(len(row[mode]["maxima"]) == 14 for mode in ("open", "active"))
                emit("gate1_stability", **row)

        for variant in (N2LATE, N2LATE_CAP10, AXIAL_VARIANTS[1]):
            lines = run("gradient_" + variant, "v8_fast_verify.py", "gradient", variant)
            gradients = [row for row in lines if row.startswith("gradient ")]
            assert len(gradients) == 2
            assert gradients[1].endswith("bad [] zero_control [] zero_inherited [] breaks 0")
            emit("gate1_gradient", architecture=variant, backward=2, graph_breaks=0,
                 finite_nonzero_learned_gradients=True, loss=float(gradients[1].split()[4]))
    except (AssertionError, RuntimeError, ValueError, KeyError) as error:
        emit("gate1_failed", error_type=type(error).__name__, message=str(error)[:1000])
        raise
