"""Keep the worker import path free of CUDA calls for forkserver workers."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zlib


def run_case():
    from types import SimpleNamespace
    import torch
    from bench import measure, ROOT, DEFAULT, GRAPH
    from real_final_driver import configure
    if loc := os.getenv("ALPHABET_FX_LOCATION_LOG"):
        from wave3_locations import instrument
        instrument(loc)
    arch, b, workers, action = sys.argv[2:]
    b, workers = int(b), int(workers)
    configure(arch)
    torch.set_num_threads(1)
    torch._dynamo.config.recompile_limit = 32
    path=Path(os.environ["WINDOW_RESULT"])
    def emit(event,row):
        with path.open("a") as f:
            f.write(json.dumps(dict(event=event, arch=arch,b=b,w=workers,action=action,data=row))+"\n")
    os.environ.update(VALIDATION_ARCH=arch,H200_ARM=f"{arch}-{b}-{workers}-{action}",
        SAVE_BASELINE_REFERENCE=str(int(action=="reference")),
        COMPARE_BASELINE_REFERENCE=str(int(action in ("parity","tune") and (ROOT/f"reference-{arch}-{b}.pt").exists())),
        H200_SAME_BATCH_PARITY=str(int(action=="parity")),H200_PROFILE_AFTER=str(int(action=="parity")))
    try:
        measure(SimpleNamespace(kind="real", mode=DEFAULT if action=="reference" else GRAPH,
            batch_size=b, workers=workers, scratch=ROOT),emit)
    except Exception as exc:
        emit("error",dict(exception=type(exc).__name__,message=traceback.format_exc()[-4500:]))


def main():
    if "--case" in sys.argv:
        run_case()
        return
    from bench import ROOT
    source=Path(__file__).resolve().parents[2]
    baseline=ROOT/"reference_checkout"
    if not baseline.exists():
        subprocess.run(["git","worktree","add","--detach",str(baseline),
                        "269beb74615cbdfd2eadcb38f6fb3e01aaca9681"],check=True)
    import qualify
    qualify.main()
    packet=json.loads((qualify.OUT/"packet.json").read_text())
    base,candidate=packet.get("base",{}),packet.get("candidate",{})
    def qualifies(prefix):
        rows=[k for k in base if k.startswith(prefix)]
        return bool(rows) and all(k in candidate and
            all(v==0 for name,v in candidate[k].items() if name.startswith("max_abs"))
            for k in rows) and sum(candidate[k]["ms"] for k in rows) < sum(base[k]["ms"] for k in rows)
    groups={
        "unified":("softball_lindblad_unified_flash.py","softball_lindblad_unified_flash.cu"),
        "nambu":("early_nambu_scan.py","anchored_fullrank_observable.cu","bdg_nambu_readout.py","nambu_readout.py"),
        "cayley":("nosoftnorm.py",),
    }
    decision={"unified":qualifies("unified_"),"nambu":qualifies("nambu_")}
    cayley=candidate.get("cayley",{})
    decision["cayley"]=cayley.get("gram",1)<1e-6 and max(cayley.get("forward",1),cayley.get("backward",1))<1e-5
    for name,files in groups.items():
        if not decision[name]:
            for file in files:
                (source/"src/alphabet"/file).write_bytes((baseline/"src/alphabet"/file).read_bytes())
    path=ROOT/"windows.jsonl"
    path.write_text(json.dumps(dict(event="selection",data=decision))+"\n")
    def run(arch,b,workers,action):
        env={**os.environ,"WINDOW_RESULT":str(path)}
        if action=="reference":
            env["PYTHONPATH"]=str(baseline/"src")+":"+env["PYTHONPATH"]
        try:
            proc=subprocess.run([sys.executable,__file__,"--case",arch,str(b),str(workers),action],env=env,
                stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=360)
            if proc.returncode:
                raise RuntimeError(f"exit {proc.returncode}: {proc.stdout[-1800:]}")
        except Exception as exc:
            with path.open("a") as f:
                f.write(json.dumps(dict(event="process_error",arch=arch,b=b,w=workers,action=action,data=str(exc)))+"\n")
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        # Always print a compact cumulative packet so an allocation deadline preserves completed cases.
        print("RAW_PACKET "+base64.b64encode(zlib.compress(json.dumps(packet).encode(),9)).decode(),flush=True)
        print("WINDOW_PACKET "+base64.b64encode(zlib.compress(json.dumps(rows).encode(),9)).decode(),flush=True)
        return max((r["data"]["images_per_s"] for r in rows if r["event"]=="real" and r["arch"]==arch
                    and r["b"]==b and r["w"]==workers),default=0)
    best={}
    for arch in ("pico","nano"):
        run(arch,2048,24,"reference")
        x=run(arch,2048,24,"parity")
        y=run(arch,2048,32,"sweep")
        best[arch]=24 if x>=y else 32
    for arch,b in (("pico",4096),("pico",1024),("nano",1024),("pico",3072),("nano",3072)):
        run(arch,b,best[arch],"window")


if __name__ == "__main__":
    main()
