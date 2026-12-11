"""Report allocation and verify the native sm_90 compiler diagnostics."""

import argparse
import os
from pathlib import Path
import re

from alphabet.lm.scan import load_cuda_scan
from h200.saturation.telemetry import AuditStopped, Telemetry

from .suite import RUN_ID, hardware, launch_sequence


def compiler_metrics(log):
    entries = re.findall(r"Compiling entry function .*? for '(sm_[0-9]+)'", log)
    spills = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
    if not entries or set(entries) != {"sm_90"} or len(spills) < len(entries):
        raise ValueError("Incomplete sm_90 ptxas diagnostics")
    stores, loads = (sum(map(int, amounts)) for amounts in zip(*spills, strict=True))
    if stores or loads:
        raise ValueError(f"sm_90 spills detected: {stores} store bytes, {loads} load bytes")
    return dict(arch="sm_90", kernels=len(entries), spill_store_bytes=stores, spill_load_bytes=loads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("allocated", "build", "verify", "tokenization", "launch_error"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--build-log", type=Path)
    parser.add_argument("--status", type=int)
    args = parser.parse_args()
    if args.phase == "build":
        load_cuda_scan()
        return
    path = args.output / "events.jsonl"
    observer = Telemetry(path, run_id=RUN_ID)
    observer.seq = launch_sequence(path)
    commit = os.environ["H200_LM_COMMIT"]
    if args.phase == "launch_error":
        observer.report("launch_error", dict(commit=commit, exit_status=args.status))
        return
    try:
        observer.check_stop()
        if args.phase == "allocated":
            _, info = hardware()
            observer.report("pod_allocated", dict(commit=commit, output=str(args.output), **info))
        elif args.phase == "verify":
            observer.report("cuda_build_verified", dict(
                commit=commit, **compiler_metrics(args.build_log.read_text())))
        else:
            observer.report("tokenization_started", dict(commit=commit))
    except AuditStopped:
        observer.report("stopped", dict(commit=commit))
        raise SystemExit(3)


if __name__ == "__main__":
    main()
