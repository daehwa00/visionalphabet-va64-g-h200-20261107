"""Full B2048 operation timings. Return only small metrics through the scheduler."""
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile
import traceback


def probe(arm, path):
    import torch
    import alphabet
    from alphabet.softball_lindblad_unified_flash import flash_grouped_readout, _grouped_backward, kernel_spec, _source
    from alphabet.early_nambu_scan import _vertical, _back
    from alphabet.r7cd_nosoftnorm_cuda import readout, _backward
    from gpu_audit import assemble_unit
    folder=Path(alphabet.__file__).parent
    rows={}
    def save(): path.write_text(json.dumps(rows))
    def test(key,fn,symbol):
        out=fn()
        times=[]
        for _ in range(7):
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            fn()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        hashes=[]
        for tensor in out if isinstance(out,tuple) else (out,):
            # Follow physical strides identically in both implementations.
            v=tensor.detach().contiguous().view(torch.uint8).view(-1)
            digest=hashlib.sha256()
            for part in v.split(16*1024**2): digest.update(memoryview(part.cpu().numpy()))
            hashes.append(digest.hexdigest())
        rows[key]=dict(ms=statistics.median(times),samples=times,hashes=hashes,symbol=symbol)
        save()
    def rand(shape,dtype=torch.float32):return torch.randn(shape,device="cuda",dtype=dtype)*.12
    def safe(name,fn):
        try:fn()
        except Exception:rows["error/"+name]=traceback.format_exc()[-1800:];save()
        torch.cuda.empty_cache()
    def grouped(h):
        torch.manual_seed(100+h)
        x=rand((2048,h,h,128),torch.bfloat16)
        axes=[rand((32,9,2)) for _ in range(2)]
        fn=lambda:flash_grouped_readout(x,*axes,False,True)
        up=torch.randn_like(fn())
        test(f"grouped/{h}/{h}/0",fn,f"tile_{h}_0/unified_tile")
        test(f"grouped/{h}/{h}/1",lambda:_grouped_backward(x,*axes,up,False,True),f"tile_{h}_1/unified_tile")
    def early(h,m,coarse):
        torch.manual_seed(450+h+int(coarse))
        x=rand((4,2048,h,h,m),torch.bfloat16)
        poles=[rand((m,)) for _ in range(4)]
        tables=[torch.ones(shape,device="cuda") for shape in ((2*h,m),(2*h,m),(m,))]
        weights=[rand(sh) for sh in ((4,m),(4,m),(m,4,4),(m,4,4),(22,m))]
        args=(x,poles,tables,weights)
        f=lambda:_vertical(*args,1,1e-6,coarse,True)
        up=torch.randn_like(f())
        kind="coarse" if coarse else "local"
        prefix=("wide" if arm=="base" else "replay")+("_coarse" if coarse else "")+"_nambu_"
        test(f"{kind}/{h}/{h}/0",f,"early/"+prefix+"forward_bf16")
        test(f"{kind}/{h}/{h}/1",lambda:_back(*args,up,1,1e-6,coarse,True),"early/"+prefix+"backward_bf16")
    def late(h):
        torch.manual_seed(670+h)
        x=rand((4,2048,h,h,4,64),torch.bfloat16)
        w=rand((60,128))
        f=lambda:readout(x,w,1e-6,True)
        up=torch.randn_like(f())
        test(f"late/{h}/{h}/0",f,"late/r7cd_nosoftnorm_forward_bf16")
        test(f"late/{h}/{h}/1",lambda:_backward(x,w,up,1e-6,True),"late/"+("shared_rms_backward" if arm!="base" else "r7cd_nosoftnorm_backward_bf16"))
    def reader(h,m,rank):
        from alphabet import factorized_reader_kernels as mod
        torch.manual_seed(900+h)
        x=rand((2048,h,h,m*rank),torch.bfloat16)
        r,i=rand((m,rank,3,3)),rand((m,rank,3,3))
        f=lambda:mod._packed_spatial(x,r,i,False)
        up=torch.randn_like(f())
        original=mod._launch_reader_cuda
        entries={}
        def timed(module,op,*args,**kwargs):
            a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record();original(module,op,*args,**kwargs);b.record()
            entries.setdefault(op,[]).append((a,b))
        mod._launch_reader_cuda=timed
        try:
            for _ in range(6):f();mod._packed_spatial_backward(up,x,r,i,False)
            torch.cuda.synchronize()
            for k,v in entries.items():
                samples=[a.elapsed_time(b) for a,b in v[1:]]
                rows[f"reader/{h}/{m}/{rank}/{k}"]=dict(ms=statistics.median(samples),samples=samples)
            save()
        finally:mod._launch_reader_cuda=original
    units={"early":(folder/"anchored_fullrank_observable.cu").read_text(),"late":(folder/"r7cd_nosoftnorm_cuda.cu").read_text()}
    if arm!="base":units["cayley"]=(folder/"channel_cayley.cu").read_text()
    for h in (7,14):
        for b in (0,1):
            th=128 if b or h==7 else 256
            flags=("#define UNIFIED_CACHE_GROUPED_INPUTS\n" if b and (h==14 or arm!="base") else "")
            if arm!="base" and (not b or h*h>64):flags+="#define UNIFIED_STRIP_CHECKPOINT\n"
            macro,_=kernel_spec(h,h,torch.bfloat16,False,False,bool(b),True,threads=th,grouped=True)
            units[f"tile_{h}_{b}"]=flags+_source()+"\n"+macro+"\n"
    asm={}
    with tempfile.TemporaryDirectory() as tmp:
        for k,src in units.items():
            unit=assemble_unit(Path(tmp),k,src)
            for line in unit.get("compiler_lines",[]):
                match=re.search("Compiling entry function '([^']+)'",line)
                if match:current=asm.setdefault(k+"/"+match[1],{})
                match=re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",line)
                if match:current["stack_store_load"]=list(map(int,match.groups()))
                match=re.search(r"Used (\d+) registers",line)
                if match:current["registers"]=int(match[1])
            if unit["status"]!="ok":rows["error/asm/"+k]=unit.get("detail","compile failed")
    rows["assembly"]=asm;save()
    for h in (14,7):safe("grouped"+str(h),lambda:grouped(h))
    for h,m in ((56,32),(28,64)):
        for coarse in (False,True):safe(f"early-{h}-{coarse}",lambda:early(h,m,coarse))
    for h in (14,7):safe("late"+str(h),lambda:late(h))
    for h,m in ((56,32),(28,64),(14,64),(7,64)):safe("reader"+str(h),lambda:reader(h,m,2))


if __name__=="__main__":probe(sys.argv[1],Path(sys.argv[2]))
