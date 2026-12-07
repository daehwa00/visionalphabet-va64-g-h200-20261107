"""Six isolated cases on one allocation. Only compact measurements leave the pod."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zlib

HERE=Path(__file__).resolve().parent
PRIOR="4e4300472c7727afd1c91cf497d5d03069d24029"
ROOT=Path(os.environ["H200_AUDIT_ROOT"])
def pack(d):
    return base64.b64encode(zlib.compress(json.dumps(d,allow_nan=False,separators=(",",":")).encode(),9)).decode()
def emit(d):
    print("FINAL_UNIFIED "+pack(d),flush=True)
def child(arch,b,ref):
    import torch
    from bench import measure, GRAPH
    from model_contract import build
    from real_final_driver import configure
    from types import SimpleNamespace
    from final_asm import observe
    configure(arch)
    torch.set_num_threads(1);torch._dynamo.config.recompile_limit=40
    if not ref:observe(ROOT)
    if ref:
        # Reproduce the archived control's grouped-backward launch without an external tuning table.
        # Only the historical checkout imports this module; the unified source contains no table dispatch.
        from alphabet import scan_tuning
        scan_tuning.selected=lambda op,h,w,backward,device=None: op=="grouped" and backward and h*w<=64
        from alphabet import softball_lindblad_unified_flash as grouped
        grouped.selected=scan_tuning.selected
    os.environ.update(VALIDATION_ARCH=arch,H200_ARM=f"{arch}-{b}-unified",SAVE_BASELINE_REFERENCE=str(int(ref)),
        COMPARE_BASELINE_REFERENCE=str(int(not ref and b==2048)),H200_SAME_BATCH_PARITY=str(int(not ref and b==2048)),
        H200_PROFILE_AFTER=str(int(not ref and b==2048)))
    path=Path(os.environ["FINAL_JOURNAL"])
    def record(k,v):
        if k=="profile":
            v={**{n:v[n] for n in ("steps","wall_ms_per_step","gpu_busy_fraction","subsystems")},
               "kernels":[[x["name"][:320],x["ms_per_step"],x["calls"]] for x in v["top_kernels"]]}
        elif k=="real":
            from wave2 import compact
            v=compact(dict(event=k,data=v))["data"]
            v.pop("warmup_gradient_hashes",None)
        with path.open("a") as f:f.write(json.dumps(dict(event=k,data=v),allow_nan=False)+"\n")
    try:
        measure(SimpleNamespace(kind="real",mode=GRAPH,batch_size=b,workers=32,scratch=ROOT),record)
    except Exception:
        record("error",dict(message=traceback.format_exc()[-6000:]))
def main():
    control=ROOT/"unified-control"
    if not control.exists():subprocess.run(["git","worktree","add","--detach",str(control),PRIOR],check=True)
    result={"cases":[]}
    from surgical_probe import run_isolated
    try:result["surgical"]=run_isolated(ROOT)
    except Exception:result["isolated_error"]=traceback.format_exc()[-1800:]
    emit(result)
    for arch,b,ref in (("pico",2048,True),("pico",2048,False),("nano",2048,True),("nano",2048,False),("nano",3072,False),("pico",4096,False)):
        output=ROOT/f"final-{arch}-{b}-{int(ref)}.jsonl";output.write_text("")
        env=dict(os.environ,FINAL_JOURNAL=str(output),TORCHINDUCTOR_CACHE_DIR=str(ROOT/("archived-inductor" if ref else "final-inductor")/arch))
        # Keep original control, selected and isolation compiler outputs attributable.
        env["TRITON_CACHE_DIR"]=str(ROOT/("control-triton" if ref else "production-triton")/arch)
        if ref:env["PYTHONPATH"]=":".join(map(str,(HERE.parent/"pico", control/"src",control/"scripts")))+":"+env["PYTHONPATH"]
        if not ref:
            env.update(TRITON_KERNEL_DUMP="1", TRITON_DUMP_DIR=str(ROOT/"unified-dump"))
        rec=dict(arch=arch,b=b,reference=ref);start=time.monotonic()
        try:
            job=subprocess.run([sys.executable,__file__,"child",arch,str(b),str(int(ref))],env=env,capture_output=True,text=True,timeout=620)
            if job.returncode:rec["error"]=job.stderr[-2400:]
        except Exception as e:rec["error"]=str(e)
        rec["seconds"]=time.monotonic()-start
        rec["rows"]=[json.loads(line) for line in output.read_text().splitlines() if line.strip()]
        result["cases"].append(rec);emit(result)
    try:
        from final_asm import collect
        result["assembly"]=collect(ROOT)
        result["archived_control_assembly"]=collect(ROOT,control=True)
    except Exception:result["assembly_error"]=traceback.format_exc()[-1800:]
    emit(result)
if __name__=="__main__":
    if len(sys.argv)>1:child(sys.argv[2],int(sys.argv[3]),bool(int(sys.argv[4])))
    else:main()
