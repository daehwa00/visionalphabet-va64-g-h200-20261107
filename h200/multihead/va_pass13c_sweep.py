"""Single-process benchmark group. No epochs, downloads or checkpoint writes."""
import gc
import json
import os
from pathlib import Path
import re
import sys
import time
import traceback

import torch
from va_pass13c import bench, TRIG_RESINIT, COHERENT_CARRY


def summarize(events):
    groups = {}
    late = False
    for name, ms in events:
        kind = "Other"
        if "serial_normalize<" in name:
            pass
        elif any(tag in name for tag in ("serial_late_cta<", "associative_late<",
                 "serial_query_reduce<", "serial_observation<", "serial_transposed_observation<",
                 "serial_export<", "link_query_adjoint<")):
            kind = "Late"
        elif "serial_forward<" in name or "serial_backward<" in name:
            late = bool(re.search(r"serial_(?:forward|backward)<[0-9]+, true,", name))
            kind = "Late" if late else "Early"
        elif "serial_reduce(" in name:
            kind = "Late" if late else "Early"
        elif "::serial_" in name or "associative_scan<" in name:
            kind = "Early"
        a = groups.setdefault((kind, name), [0, 0])
        a[0] += 1
        a[1] += round(ms * 1e6)
    return [[k, n, *v] for (k, n), v in groups.items()]


def save(tag, data):
    Path("results", tag + ".json").write_text(json.dumps(data, allow_nan=False))


def run():
    variant = COHERENT_CARRY if sys.argv[1] == "carry" else TRIG_RESINIT
    engine = os.environ.get("VA_ENGINE", "direct")
    key = sys.argv[1] + "_" + engine
    sizes = list(map(int, sys.argv[2:]))
    for fp8 in (False, True):
        for b in sizes:
            if fp8 and (b < 1024 or engine != "direct" or sys.argv[1] == "alternate"):
                continue
            tag = key + ("_fp8_" if fp8 else "_bf16_") + str(b)
            try:
                torch.cuda.empty_cache()
                row = bench(variant, b, fp8, engine)
                row["groups_ns"] = summarize(row.pop("events"))
                row["schedule"] = os.path.basename(os.environ["ALPHABET_V10_SERIAL_LIBRARY"])
                save(tag, row)
                print(tag, row["ms"], row["peak"], row["finite"], flush=True)
            except Exception as exc:
                message = traceback.format_exc()
                save(tag, dict(error=message[-1200:], oom=isinstance(exc, torch.cuda.OutOfMemoryError),
                               batch=b, variant=variant, fp8=fp8, engine=engine,
                               peak=torch.cuda.max_memory_allocated()/2**30))
                print(tag, message[-700:], flush=True)
            gc.collect()


if __name__ == "__main__":
    run()
