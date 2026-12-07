import gc
import os
import shutil
import traceback
from pathlib import Path

import torch
from types import SimpleNamespace
from bench import DEFAULT, GRAPH, ROOT, measure
from gpu_audit import hardware, static_check
from model_contract import build, optimizer_contract
from telemetry import Telemetry

def record(kind, row):
    key = (arch,kind,row['batch_size'],row['mode'],row.get('workers',0))
    cases[key]=row
    tel.report(kind,dict(arch=arch,**row))

def run(kind,b,mode,w=0,profile=False):
    global arch
    if (arch,mode) in blocked:
        return
    args=SimpleNamespace(kind=kind,batch_size=b,mode=mode,workers=w,scratch=ROOT)
    os.environ["H200_ARM"]=f"{arch}-{b}-{mode}-{w}"
    os.environ["H200_PROFILE_AFTER"]="1" if profile else "0"
    tel.report("start",dict(arch=arch,kind=kind,batch=b,mode=mode,workers=w))
    try:
        measure(args,record)
    except torch.OutOfMemoryError as e:
        blocked.add((arch,mode))
        tel.report("oom",dict(arch=arch,batch=b,mode=mode,error=str(e)[-900:]))
    except Exception:
        tel.report("error",dict(arch=arch,batch=b,mode=mode,kind=kind,error=traceback.format_exc()[-4200:]))
        if kind=="synthetic":
            blocked.add((arch,mode))
    finally:
        gc.collect()
        torch.cuda.empty_cache()
    return cases.get((arch,kind,b,mode,w))

def gate():
    model=build("cuda")
    _,contract=optimizer_contract(model)
    errors=[]
    for m in model.modules():
        if hasattr(m,"channel_cayley_raw"):
            for raw in (m.channel_cayley_raw.detach(),torch.randn_like(m.channel_cayley_raw)*0.15):
                re,im=m.cayley_residual(raw)
                eye=torch.eye(4,device='cuda')
                u=torch.complex(eye+re,im)
                errors.append(torch.linalg.matrix_norm(u.mH@u-eye).max().item())
    contract.update(max_gram=max(errors),arch=arch,ratio=os.getenv("H2_RATIO","1.75"))
    tel.report("contract",contract)
    assert max(errors)<1e-5

def main():
    global arch, tel, cases, blocked
    torch.set_num_threads(1)
    tel = Telemetry(run_id='h200-unitary-saturation')
    device = hardware()
    tel.report("hardware",device)
    assert device["whole_h200"]
    cases = {}
    blocked = set()
    arch="pico"
    gate()
    for b in (1024,2048,512,3072,4096):
        for mode in (DEFAULT,GRAPH):
            row=run("synthetic",b,mode)
            if not row:
                continue
            assert row["all_finite"] and row["dynamo_graph_breaks"]==0
            if mode==GRAPH and b in (512,1024):
                base=cases.get((arch,"synthetic",b,DEFAULT,0))
                if base:
                    tel.report("parity",dict(batch=b,exact_gradient=row["step0_grad_sha256"]==base["step0_grad_sha256"],loss_delta=row["step0_loss"]-base["step0_loss"]))
            real=run("real",b,mode,16,profile=(b in (1024,2048) and mode==GRAPH))
            if real and b in (2048,3072) and real["images_per_s"]<.95*row["images_per_s"]:
                for w in (24,32):
                    run("worker_sweep",b,mode,w)
        if b==1024 and len(blocked)==2:
            raise RuntimeError("Both execution modes failed at the first batch")
        if b==2048:
            arch="nano"
            os.environ["H2_DEPTH"]="2,2,7,4"
            for ratio in (1.75,2,2.25,2.5,2.75,3,3.25,3.5,3.75,4,4.5,5):
                os.environ["H2_RATIO"]=str(ratio)
                candidate=build("cpu")
                count=sum(p.numel() for p in candidate.parameters())
                del candidate
                if 2400000<=count<=2600000:
                    gate()
                    for nb in (1024,2048):
                        run("real",nb,GRAPH,16,profile=True)
                    break
            else:
                tel.report("nano_error",dict(reason="parameter count outside range"))
            arch="pico"
            os.environ.pop("H2_DEPTH")
            os.environ.pop("H2_RATIO")
    real_rows=[r for (a,k,*_),r in cases.items() if a=="pico" and k in ("real","worker_sweep") and r["all_finite"]]
    if real_rows:
        best=max(real_rows,key=lambda r:r["images_per_s"])
        if ("pico","profile",best["batch_size"],best["mode"],best["workers"]) not in cases:
            run("profile",best["batch_size"],best["mode"],best["workers"])
    tel.report("ptxas",static_check())
    tel.report("done",dict(ncu=shutil.which("ncu")))


if __name__ == "__main__":
    main()
