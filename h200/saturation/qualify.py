"""Run each implementation in a fresh interpreter against identically seeded inputs."""
import base64
import csv
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import traceback
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = "269beb74615cbdfd2eadcb38f6fb3e01aaca9681"
OUT = Path("/app/output/raw-kernel-qualification")
OUT.mkdir(parents=True, exist_ok=True)


def child(arm, counters):
    import torch
    from alphabet.softball_lindblad_unified_flash import flash_grouped_readout, _grouped_backward
    from alphabet.early_nambu_scan import _vertical, _back
    torch.manual_seed(567)
    result = {}
    if not counters:
        from gpu_audit import assemble_unit
        from alphabet.softball_lindblad_unified_flash import kernel_spec, _source
        import alphabet
        root=Path(alphabet.__file__).parent
        units={"early": (root/"anchored_fullrank_observable.cu").read_text()}
        if (root/"channel_cayley.cu").exists():
            units["cayley_kernel"]=(root/"channel_cayley.cu").read_text()
        for side in (14,7):
            for back in (False, True):
                threads=128 if back or (side==7 and arm=="base") else 256 if arm=="base" else 512
                macro,size=kernel_spec(side,side,torch.bfloat16,False,False,back,True,threads,grouped=True)
                cache=back and (side==14 or arm!="base")
                units[f"tile_{side}_{back}"]=("#define UNIFIED_CACHE_GROUPED_INPUTS\n" if cache else "")+_source()+"\n"+macro
        with tempfile.TemporaryDirectory() as tmp:
            for key,src in units.items():
                r=assemble_unit(Path(tmp),key,src)
                result["asm_"+key]={k:v for k,v in r.items() if k not in ("nvcc","entries")}
    def save():
        if not counters:
            (OUT/f"{arm}.json").write_text(json.dumps(result))
    save()
    def measure(name, fn):
        first = fn()
        torch.cuda.synchronize()
        if counters:
            torch.cuda.cudart().cudaProfilerStart()
            fn()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
            return
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(10):
            fn()
        end.record()
        end.synchronize()
        row = dict(ms=start.elapsed_time(end)/10)
        for i, value in enumerate(first if isinstance(first, tuple) else (first,)):
            namepath = OUT / f"{name}-{i}.pt"
            if arm == "base":
                torch.save(value.cpu(), namepath)
            else:
                old = torch.load(namepath).to(value.device)
                diff = value.float()-old.float()
                row[f"max_abs_{i}"] = diff.abs().max().item()
                row[f"relative_l2_{i}"] = (diff.norm()/old.float().norm().clamp_min(1e-30)).item()
        result[name]=row
        save()
    def rand(shape, dtype=torch.float32):
        return torch.randn(shape, device="cuda", dtype=dtype)*0.1
    for side in (14,7):
        # Probe finite unit-test outputs with identical nonzero input and upstream.
        x=rand((64,side,side,128),torch.bfloat16)
        a,b=rand((32,9,2)),rand((32,9,2))
        f=lambda:flash_grouped_readout(x,a,b,False,True)
        dy=torch.randn_like(f())
        measure(f"unified_{side}_f",f)
        measure(f"unified_{side}_b",lambda:_grouped_backward(x,a,b,dy,False,True))
    for h,w,m in ((56,56,32),(22,30,32),(64,64,32)):
        batch=8
        x=rand((4,batch,h,w,m),torch.bfloat16)
        poles=[rand((m,)) for _ in range(4)]
        tables=[torch.ones(shape,device="cuda") for shape in ((2*w,m),(2*h,m),(m,))]
        weights=[rand(shape) for shape in ((4,m),(4,m),(m,4,4),(m,4,4),(22,m))]
        for coarse in (False,True):
            args=(x,poles,tables,weights)
            f=lambda:_vertical(*args,1,1e-6,coarse,True)
            dy=torch.randn_like(f())
            measure(f"nambu_{h}x{w}_{coarse}_f",f)
            measure(f"nambu_{h}x{w}_{coarse}_b",lambda:_back(*args,dy,1,1e-6,coarse,True))
    if arm != "base" and not counters:
        from model_contract import build
        model=build("cuda")
        block=next(m for m in model.modules() if hasattr(m,'channel_cayley_raw'))
        raw=rand((32,16)).requires_grad_()
        reference=block.cayley_residual(raw.double())
        candidate=block.cayley_residual(raw)
        gradient=[torch.randn_like(v) for v in candidate]
        old=torch.autograd.grad(reference,raw,gradient)[0]
        new=torch.autograd.grad(candidate,raw,gradient)[0]
        unit=torch.complex(*candidate)+torch.eye(4,device="cuda")
        result["cayley"]=dict(gram=(unit.mH@unit-torch.eye(4,device="cuda")).abs().max().item(),
            forward=max((a-b).abs().max().item() for a,b in zip(reference,candidate)),backward=(old-new).abs().max().item())
        save()
        for label, hw in (("res256",(256,256)),("rectangular",(176,240))):
            try:
                model.zero_grad(set_to_none=True)
                output=model(torch.randn(2,3,*hw,device="cuda").contiguous(memory_format=torch.channels_last))
                logits=output if isinstance(output,torch.Tensor) else output[0]
                logits.float().mean().backward()
                result[label]=dict(shape=list(logits.shape),finite=bool(torch.isfinite(logits).all()))
            except Exception:
                result[label]=dict(error=traceback.format_exc()[-1400:])
    save()


def main():
    if "--child" in sys.argv:
        child(sys.argv[2],"--counters" in sys.argv)
        return
    baseline=OUT/"baseline"
    subprocess.run(["git","worktree","add","--detach",str(baseline),BASE],check=not baseline.exists()) if not baseline.exists() else None
    packet={}
    try:
        from gpu_audit import analyze_trace
        old=Path("/app/output/v3-unitary-saturation-20261207")
        packet["historical_mixed"]={}
        for trace in old.glob("trace-final-*-2048-*.json"):
            with trace.open() as stream:
                data=analyze_trace(json.load(stream)["traceEvents"],5)
            packet["historical_mixed"][trace.name]=data["mixed_ms"]
        for arm,source in (("base",baseline),("candidate",ROOT)):
            env={**os.environ,"PYTHONPATH":str(source/"src")+os.pathsep+os.environ["PYTHONPATH"]}
            command=[sys.executable,str(Path(__file__).resolve()),"--child",arm]
            for count in (False,True):
                cmd=command
                if count:
                    cmd=["ncu","--profile-from-start","off","--kernel-name","regex:.*(unified_tile|wide_nambu_backward).*","--launch-count","5","--csv","--metrics",",".join((
                        "gpu__time_duration.sum","dram__throughput.avg.pct_of_peak_sustained_elapsed",
                        "lts__t_sector_hit_rate.pct","l1tex__t_sector_hit_rate.pct","sm__warps_active.avg.pct_of_peak_sustained_active",
                        "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct","launch__registers_per_thread","launch__shared_mem_per_block")),*command,"--counters"]
                try:
                    proc=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=220)
                    if count:
                        packet[arm+"_ncu"]=proc.stdout[-14000:]+proc.stderr[-1500:]
                    elif proc.returncode==0:
                        packet[arm]=json.loads((OUT/f"{arm}.json").read_text())
                    else:
                        packet[arm+"_error"]=proc.stderr[-4500:]
                        if (OUT/f"{arm}.json").exists():
                            packet[arm]=json.loads((OUT/f"{arm}.json").read_text())
                except Exception as exc:
                    packet[arm+str(count)+"_error"]=str(exc)
    except Exception:
        packet["error"]=traceback.format_exc()
    (OUT/"packet.json").write_text(json.dumps(packet))
    print("RAW_PACKET "+base64.b64encode(zlib.compress(json.dumps(packet).encode(),9)).decode(),flush=True)


if __name__=="__main__":
    main()
