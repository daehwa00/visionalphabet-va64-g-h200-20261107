"""B2048 full-tensor gates, compiled resources, and module traversal."""
import ctypes
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import traceback

import torch
from alphabet import fused_stem_ops, scan_tuning

RESULT={}
dest=Path(sys.argv[1]) if len(sys.argv)>1 else None

def publish():
    dest.write_text(json.dumps(RESULT, allow_nan=False))

def safe(name,fn):
    try: RESULT[name]=fn()
    except Exception: RESULT[name]={"error":traceback.format_exc()[-2000:]}
    publish()
    torch.cuda.empty_cache()

def elapsed(fn):
    fn()
    values=[]
    for _ in range(7):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();fn();b.record();b.synchronize()
        values.append(a.elapsed_time(b))
    return {"ms":statistics.median(values),"samples":values}

def compare(a,b):
    if isinstance(a,(tuple,list)): return [compare(x,y) for x,y in zip(a,b,strict=True)]
    av,bv=a.reshape(-1),b.reshape(-1)
    stats=torch.zeros(3,device=a.device,dtype=torch.float64)
    for x,y in zip(av.split(8<<20),bv.split(8<<20),strict=True):
        x=x.double(); e=x-y
        stats[0]=torch.maximum(stats[0],e.abs().amax())
        stats[1]+=torch.dot(e,e);stats[2]+=torch.dot(x,x)
    mx,se,sx=stats.tolist()
    return {"abs":mx,"rel":math.sqrt(se/max(sx,1e-300))} if math.isfinite(mx+se+sx) else {"abs":None,"rel":None}

def asm(ptx,symbol):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"kernel.ptx";p.write_bytes(ptx)
        target=re.search(rb"\.target\s+(sm_\w+)",ptx)[1].decode()
        child=subprocess.run(["ptxas","-v","-arch="+target,"-e",symbol,str(p),"-o",str(p.with_suffix(".cubin"))],capture_output=True,text=True)
        s=child.stderr
        frame=re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",s)
        regs=re.search(r"Used (\d+) registers",s)
        smem=re.search(r"(\d+) bytes smem",s)
        return dict(symbol=symbol,static_smem=int(smem[1]) if smem else 0,registers=int(regs[1]) if regs else None,
            stack_store_load=list(map(int,frame.groups())) if frame else None,
            error=s[-450:] if child.returncode else None)

def env_flags(choices):
    os.environ["ALPHABET_QUALIFIED_KERNELS"]=json.dumps({"device":scan_tuning.device_geometry(0),"grouped/7/7/1":True,**choices})
    scan_tuning._choices.cache_clear()

def grouped(back, variant="grouped_transfer"):
    from alphabet import softball_lindblad_unified_flash as u
    h=14; torch.manual_seed(1410)
    def run(b,dtype):
        x=torch.randn((b,h,h,128),device="cuda",dtype=dtype)*.12
        axis=[torch.randn((32,9,2),device="cuda")*.12 for _ in range(2)]
        up=torch.randn_like(u.flash_grouped_readout(x,*axis,False,True)) if back else None
        op=(lambda:u._grouped_backward(x,*axis,up,False,True)) if back else (lambda:u.flash_grouped_readout(x,*axis,False,True))
        data={}
        for tag in ("base","trial"):
            env_flags({f"{variant}/{h}/{h}/{int(back)}":tag=="trial"});u._module.cache_clear()
            observer=[]
            original=fused_stem_ops._compile_source
            def compile(cap,src):
                obj=original(cap,src);observer.append(ctypes.string_at(obj));return obj
            fused_stem_ops._compile_source=compile
            try:out=op()
            finally:fused_stem_ops._compile_source=original
            if tag=="base":base=out
            else:data["error_metrics"]=compare(base,out)
            if b==2048:
                data[tag]=elapsed(op)
                data[tag]["asm"]=asm(observer[-1],"unified_tile")
        return data
    return {"bf16":run(2048,torch.bfloat16),"fp32":run(2,torch.float32)}

def early(h,m,coarse):
    from alphabet import early_nambu_scan as e
    from alphabet.anchored_fullrank_observable_fast import _launch
    from alphabet import anchored_fullrank_observable_fast as af
    torch.manual_seed(898+h+int(coarse))
    def run(b,dtype):
        x=torch.randn((4,b,h,h,m),device="cuda",dtype=dtype)*.12
        pole=[torch.randn(m,device="cuda")*.12 for _ in range(4)]
        tables=[torch.ones(v,device="cuda") for v in ((2*h,m),(2*h,m),(m,))]
        weights=[torch.randn(v,device="cuda")*.12 for v in ((4,m),(4,m),(m,4,4),(m,4,4),(22,m))]
        t=weights[-1];r=t[14:18];i=t[18:];t[10:14]=torch.sqrt(1+r*r+i*i)
        args=(x,pole,tables,weights)
        baseline=lambda:e._vertical(*args,1,1e-6,coarse,True)
        expected=baseline();dy=torch.randn_like(expected)
        baseline_b=lambda:e._back(*args,dy,1,1e-6,coarse,True)
        out=torch.empty_like(expected)
        dx,dp,dw=e._fake_back(*args,dy,1,1e-6,coarse,True)
        grid,th,shared=e._geometry(x,coarse,False)
        saved=x.new_empty((grid[0],4,h,2*m)); field=torch.empty_like(saved)
        operands=e._operands(*args,1,1e-6)
        prefix="saved_"+("coarse_" if coarse else "")
        suffix="_"+("bf16" if dtype==torch.bfloat16 else "fp32")
        symbols=[prefix+"nambu_forward"+suffix,prefix+"readout_backward"+suffix,prefix+"scan_backward"+suffix]
        def f():_launch(symbols[0],x,grid,th,shared,(*operands,out,saved))
        def p1():_launch(symbols[1],x,grid,th,4*62*m*4,(*operands,dy,dx,dp,dw,saved,field))
        def p2():_launch(symbols[2],x,grid,th,4*((h+1)//2)*m*8,(*operands,dy,dx,dp,dw,saved,field))
        f();p1();p2()
        data=dict(error_metrics=[compare(expected,out),*compare(baseline_b(),(dx,dp,dw))],
            saved_bytes=saved.numel()*saved.element_size(),temporary_bytes=field.numel()*field.element_size())
        if b==2048:
            for k,op in zip(("base_f","base_b","saved_f","readout_b","scan_b"),(baseline,baseline_b,f,p1,p2)):
                data[k]=elapsed(op)
            def trial(): f();p1();p2()
            def reference(): baseline();baseline_b()
            data["base_combined"]=elapsed(reference);data["trial_combined"]=elapsed(trial)
            src=Path(af.__file__).with_name("anchored_fullrank_observable.cu").read_text()
            ptx=ctypes.string_at(fused_stem_ops._compile_source(torch.cuda.get_device_capability(),src))
            data["asm"]=[asm(ptx,n) for n in symbols]
            data["dynamic_smem"]=[shared,4*62*m*4,4*((h+1)//2)*m*8];data["threads"]=th
        return data
    return {"bf16":run(2048,torch.bfloat16),"fp32":run(2,torch.float32)}

def layers(arch):
    from model_contract import build
    from real_final_driver import configure
    configure(arch); model=build("cuda");seen={}; hooks=[]
    for name,module in model.named_modules():
        if type(module).__name__=="SwiGLU":
            def visit(m,args,n=name):
                seen[n]={"input":list(args[0].shape),"hidden":m.hidden,
                         "wide_B2048":2048*math.prod(args[0].shape[1:-1])*2*m.hidden>=2**31}
            hooks.append(module.register_forward_pre_hook(visit))
    x=torch.randn((1,3,224,224),device="cuda").contiguous(memory_format=torch.channels_last)
    try:
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):model(x)
    except Exception as exc:
        seen["eager_error"]=str(exc)[-400:]
    for name,module in model.named_modules():
        if type(module).__name__!="SwiGLU" or name in seen:continue
        m=re.search(r"(?:extra_same_resolution_blocks|same_resolution_blocks)\.(\d+)",name)
        stage=re.search(r"stage(\d+)",name)
        if not m and not stage:continue
        side=int(m[1]) if m else 56//(2**int(stage[1]))
        seen[name]={"input":[1,side,side,module.width],"hidden":module.hidden,
                    "wide_B2048":2048*side*side*2*module.hidden>=2**31,"source":"builder topology"}
    return seen

def swiglu(rows,h):
    from alphabet.tiled_swiglu_rmsnorm import _swiglu_vec2d_kernel as kernel
    import triton
    joint=torch.randn((rows,2*h),device="cuda",dtype=torch.bfloat16)
    grad=torch.randn((rows,h),device="cuda",dtype=torch.bfloat16)
    f=lambda j:(lambda a,b:a*torch.nn.functional.silu(b))(*j.chunk(2,-1))
    def b(j,g):
        a,z=j.chunk(2,-1)
        return torch.cat((g*torch.nn.functional.silu(z), torch.ops.aten.silu_backward(g*a,z)),dim=-1)
    out={}
    small=torch.randn((37,2*h),device="cuda",dtype=torch.float32)
    sg=torch.randn((37,h),device="cuda",dtype=torch.float32)
    x,z=small.double().chunk(2,-1);sig=z.sigmoid()
    reference_f=x*z*sig;reference_b=torch.cat((sg.double()*z*sig,sg.double()*x*sig*(1+z*(1-sig))),-1)
    C=min(512,triton.next_power_of_2(h))
    for bn,reference in enumerate((reference_f,reference_b)):
        test=torch.empty_like(reference,dtype=torch.float32)
        kernel[(triton.cdiv(37,8),triton.cdiv(h,C))](small,sg,test,37,h,8,C,bool(bn),
              wide=True,fused_math=True,enable_fp_fusion=False,num_warps=4)
        out["fp32/"+str(bn)]=compare(reference,test)
    for back,fn in enumerate((f,b)):
        base=torch.compile(fn,fullgraph=True,dynamic=False)
        args=(joint,grad) if back else (joint,)
        baseline=lambda:base(*args)
        ref=baseline()
        dest=torch.empty_like(ref)
        block_cols=min(512,triton.next_power_of_2(h))
        grid=(triton.cdiv(rows,8),triton.cdiv(h,block_cols))
        record={"base":elapsed(baseline)}
        for fuse in (0,1):
            def op():return kernel[grid](joint,grad,dest,rows,h,8,block_cols,bool(back),
                 wide=joint.numel()>=2**31,fused_math=bool(fuse),enable_fp_fusion=False,num_warps=4)
            compiled=op()
            value=elapsed(op)
            value.update(error_metrics=compare(ref,dest),asm=asm(compiled.asm["ptx"].encode(),compiled.name))
            record[str(fuse)]=value
        out["backward" if back else "forward"]=record
    return out

def main():
    env_flags({});RESULT["device"]=scan_tuning.device_geometry(0)
    for a in ("pico","nano"):safe("layers/"+a,lambda:layers(a))
    shapes={(2048*math.prod(v["input"][1:-1]),v["hidden"]) for a in ("pico","nano")
            for v in RESULT.get("layers/"+a,{}).values() if isinstance(v,dict) and v.get("wide_B2048")}
    for rows,h in sorted(shapes):safe(f"activation/{rows}/{h}",lambda:swiglu(rows,h))
    for back in (False,True):safe("grouped/"+str(int(back)),lambda:grouped(back))
    for h,m in ((56,32),(28,64)):
        for canned in (False,True):safe(f"early/{h}/{int(canned)}",lambda:early(h,m,canned))
    publish()

if __name__=="__main__":main()
