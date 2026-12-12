import csv,os
import hashlib
import json
import re
import subprocess
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from va_v10_build import resource_rows

root=Path("build/resources");root.mkdir(exist_ok=True)
rows=[]
arches=tuple(map(int,os.environ.get("VA_AUDIT_ARCHES","90").split(",")))
def assemble(ptx,name,arch,shared=0,filter_names=None):
    raw=ptx if isinstance(ptx,bytes) else ptx.encode()
    target=re.search(rb"\.target (sm_[0-9]+a?)",raw).group(1).decode()
    if target == "sm_89" and arch >= 89:target=f"sm_{arch}"
    name+="__"+str(arch)
    file=root/(name+".ptx");file.write_bytes(raw)
    log=root/(name+".log")
    with log.open("w") as f:
        subprocess.run([str(Path(triton.__file__).parent/"backends/nvidia/bin/ptxas"),"-arch="+target,"-v",str(file),"-o",str(root/(name+".cubin"))],stdout=f,stderr=subprocess.STDOUT,check=True)
    for row in resource_rows(log,name):
        if filter_names is not None and row["entry"] not in filter_names: continue
        row["architecture"]=target
        row["shared_bytes"]=max(shared,row["shared_bytes"])
        rows.append(row)

for path in (Path("build/v103/compiler_resources.csv"),Path("build/opt11/compiler_resources.csv")):
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["architecture"] in {f"sm_{a}" for a in arches}:rows.append(row)

for p in sorted(Path("build/active").glob("*.ptx")):
    entries={v.split()[1] for v in (p.parent/"entries.txt").read_text().splitlines() if v.startswith(p.stem+" ")}
    if entries:
        for arch in arches:assemble(p.read_bytes(),"nvrtc_"+p.stem,arch,filter_names=entries)
# Timing trials use a separate cache. Release prototypes generate only the
# selected custom configurations here; compiler-generated autotune GEMMs
# and framework/vendor internals are outside this custom-kernel audit.
seen=set()
for p in sorted(Path("cache/release-triton").rglob("*.ttir")):
    if p.stem.startswith(("triton_","decompose_","cuda_")):continue
    m=json.loads(p.with_suffix(".json").read_text())
    options={k:m[k] for k in ("num_warps","num_ctas","num_stages","maxnreg","enable_fp_fusion","debug","sanitize_overflow") if k in m}
    code=p.read_text()
    sig=hashlib.sha256((re.sub(r'#loc[^\n]*','',code)+str(options)).encode()).hexdigest()[:16]
    if (p.stem,sig) in seen:continue
    seen.add((p.stem,sig))
    for arch in arches:
        kernel=triton.compile(str(p.resolve()),target=GPUTarget("cuda",arch,32),options=options)
        assemble(kernel.asm["ptx"],p.stem+"_"+sig,arch,kernel.metadata.shared)
with Path("results/compiler_resources.csv").open("w") as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
bad=[r for r in rows if int(r["spill_load_bytes"]) or int(r["spill_store_bytes"])]
print(json.dumps(dict(entries=len(rows),custom_triton_configurations=len(seen),spill_entries=bad)),flush=True)
assert not bad and seen
