"""Measure the actual rank-four BF16 filter layout, including independent adjoints."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import traceback


def run(path):
    import torch
    from alphabet import factorized_reader_kernels as mod
    from alphabet import scan_tuning
    from model_contract import build
    model=build("cpu")
    readers=sorted({(m.output_modes,m.rank,m.kernel_size) for m in model.modules()
        if type(m).__name__=="FactorizedMemoryReader"})
    del model
    result={"device":scan_tuning.device_geometry(0),"model_readers":readers,"base":{},"trial":{}}
    selected={}
    original=mod._launch_reader_cuda
    constructor=mod._CudaModule
    ptx={}
    def module(image,device):
        instance=constructor(image,device)
        ptx[id(instance)]=ctypes.string_at(image)
        return instance
    mod._CudaModule=module
    def digest(v):
        h=hashlib.sha256()
        for chunk in v.contiguous().view(torch.uint8).view(-1).split(32<<20):
            h.update(memoryview(chunk.cpu().numpy()))
        return h.hexdigest()
    def one(side,m,rank,k):
        torch.manual_seed(138+side)
        x=torch.randn((2048,side,side,m*rank),device="cuda",dtype=torch.bfloat16)
        w=torch.randn((2,m,rank,k,k),device="cuda",dtype=torch.bfloat16)
        gr=torch.randn((2048,side,side,2*m),device="cuda",dtype=torch.bfloat16)
        for arm in ("base","trial"):
            os.environ["ALPHABET_QUALIFIED_KERNELS"]=json.dumps(dict(trial=arm=="trial", device=scan_tuning.device_geometry(0)))
            scan_tuning._choices.cache_clear()
            samples={};images={};launches={}
            def timed(module,op,*args,**kwargs):
                a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record();original(module,op,*args,**kwargs);b.record()
                samples.setdefault(op,[]).append((a,b))
                images[op]=ptx[id(module)]
                launches[op]=[args[0],kwargs.get("threads",128)]
            mod._launch_reader_cuda=timed
            for n in range(6):
                out=mod._packed_spatial(x,w[0],w[1],False)
                dx,dw=mod._packed_spatial_backward(gr,x,w[0],w[1],False)
            torch.cuda.synchronize()
            for op,events in samples.items():
                generic=next((v for v in ("dweight","dinput","forward") if op.startswith(v)),None)
                if not generic:continue
                values=[a.elapsed_time(b) for a,b in events[1:]]
                v={"ms":statistics.median(values),"samples":values,"symbol":"reader_"+op,
                   "launch":launches[op],"ptx_sha256":hashlib.sha256(images[op]).hexdigest()}
                key=f"reader_{generic}/m{m}r{rank}/{x.dtype}/{side}/{side}/{int(generic!='forward')}"
                v["digest"]=digest({"forward":out,"dinput":dx,"dweight":dw}[generic])
                with tempfile.TemporaryDirectory() as tmp:
                    src=Path(tmp)/"selected.ptx";src.write_bytes(images[op])
                    asm=subprocess.run(["ptxas","-v","-arch=sm_90a","-e","reader_"+op,str(src),"-o",str(src.with_suffix(".cubin"))],capture_output=True,text=True)
                    text=asm.stderr
                    stats=re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",text)
                    regs=re.search(r"Used (\d+) registers",text)
                    v["stack_store_load"]=list(map(int,stats.groups())) if stats else None
                    v["registers"]=int(regs[1]) if regs else None
                    if asm.returncode:v["asm_error"]=text[-400:]
                result[arm][key]=v
                if arm=="trial":
                    base=result["base"][key]
                    changed=(v["ptx_sha256"],v["launch"])!=(base["ptx_sha256"],base["launch"])
                    selected[key]=bool(changed and v["digest"]==base["digest"] and v["ms"]<base["ms"]*.98
                        and v["stack_store_load"]==[0,0,0])
            mod._launch_reader_cuda=original
            path.write_text(json.dumps(result))
    for side,m in ((56,32),(28,64),(14,64),(7,64)):
        try:
            rank,k=next((r,k) for count,r,k in readers if count==m)
            one(side,m,rank,k)
        except Exception:result["error/"+str(side)]=traceback.format_exc()[-1800:]
        finally:mod._launch_reader_cuda=original
    try:
        from alphabet.channel_cayley import residual, _gradient
        torch.manual_seed(975)
        raw=torch.randn((32,16),device="cuda")*.1
        real,imag=residual(raw)
        gr,gi=torch.randn_like(real),torch.randn_like(imag)
        forward=lambda:residual(raw)
        backward=lambda:_gradient(real,imag,gr,gi)
        prof={}
        for name,fn in (("forward",forward),("backward",backward)):
            fn()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                kept=[fn() for _ in range(6)]
            graph.replay()
            times=[]
            for _ in range(15):
                a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(20):graph.replay()
                b.record()
                b.synchronize()
                times.append(a.elapsed_time(b)/20)
            prof[name+"_six_ms"]=statistics.median(times)
            del kept,graph
        unit=torch.complex(real,imag)+torch.eye(4,device="cuda")
        prof["gram"]=(unit.mH@unit-torch.eye(4,device="cuda")).abs().max().item()
        result["cayley"]=prof
    except Exception:result["cayley_error"]=traceback.format_exc()[-1600:]
    result["choices"]=selected
    path.write_text(json.dumps(result))


if __name__=="__main__":run(Path(sys.argv[1]))
