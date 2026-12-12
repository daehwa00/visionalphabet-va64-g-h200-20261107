"""Return a compact, deterministic receipt through the scheduler log."""
import base64
import hashlib
import json
import lzma
from pathlib import Path
import sys

folder = Path("results")
data = {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}
for p in folder.glob("*.csv"):
    data[p.name] = p.read_text()
data["exit"] = sys.argv[1:]
if Path("status").exists():
    data["status"] = Path("status").read_text()
# Deduplicate demangled template names across shapes before transport.
names = {}
for v in data.values():
    if isinstance(v, dict):
        for row in v.get("groups_ns", []):
            row[1] = names.setdefault(row[1], len(names))
data["names"] = list(names)


def encode():
    return lzma.compress(json.dumps(data, separators=(',', ':')).encode(), preset=6)


# Store maxima per seed and dtype for each five-amplitude sweep.
for key, value in data.items():
    if not key.startswith("check_") or not key.endswith("energy"):
        continue
    rows = value.pop("rows")
    value["cases"] = len(rows)
    value["rows"] = []
    for seed, dtype in sorted({(r["seed"], r["dtype"]) for r in rows}):
        subset = [r for r in rows if (r["seed"], r["dtype"]) == (seed, dtype)]
        value["rows"].append(dict(seed=seed, dtype=dtype, cases=len(subset),
            residual=max(r["residual"] for r in subset),
            contraction_excess=max(r["contraction_excess"] for r in subset)))
payload = encode()
if len(payload) > 44400:
    # Preserve all component times, counts and full numerical gates if the
    # scheduler's 65,000-character comment cannot hold every template name.
    data["names"] = [n[:68]+"_"+hashlib.sha256(n.encode()).hexdigest()[:12] if len(n)>100 else n
                     for n in data["names"]]
    payload = encode()
if len(payload) > 44400:
    for key, v in data.items():
        if isinstance(v, dict) and "groups_ns" in v:
            totals = {}
            for part, name, count, ns in v["groups_ns"]:
                rec = totals.setdefault(part, [0, 0])
                rec[0] += count
                rec[1] += ns
            v["totals"] = totals
            v["groups_ns"] = sorted(v["groups_ns"],key=lambda x:-x[-1])[:40]
    payload = encode()
print("VA13C", hashlib.sha256(payload).hexdigest(), base64.b64encode(payload).decode(), flush=True)
