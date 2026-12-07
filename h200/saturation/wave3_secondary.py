"""Test additional coalesced transfers, register tiles, and persistent RMS blocks."""
import json
import math
from pathlib import Path
import sys
import torch
import triton
import wave3_micro as probe
from alphabet import scan_tuning

def norm(rows,width):
    from alphabet.tiled_swiglu_rmsnorm import _rmsnorm_backward_kernel as kernel,_rmsnorm_backward_rows
    torch.manual_seed(170); block=_rmsnorm_backward_rows(width);wc=triton.next_power_of_2(width)
    sms=torch.cuda.get_device_properties(0).multi_processor_count
    def test(count,dtype):
        x=torch.randn((count,width),device="cuda",dtype=dtype)*.3
        g=torch.randn_like(x)*.3;w=torch.randn(width,device=x.device,dtype=dtype)
        inv=torch.rsqrt(x.float().square().mean(-1)+1e-6)
        result={}
        for per in (2,8):
            ctas=min(per*sms,triton.cdiv(count,block))
            dx=torch.empty_like(x);p=x.new_empty((ctas,width),dtype=torch.float32)
            def launch():return kernel[(ctas,)](x,w,inv,g,dx,p,count,width,width,width,block,wc,True,True,enable_fp_fusion=False)
            compiled=launch()
            def full():launch();return p.sum(0).to(w.dtype)
            dw=full()
            if count==rows:
                result[str(per)]=dict(**probe.elapsed(full),asm=probe.asm(compiled.asm["ptx"].encode(),compiled.name),ctas=ctas)
            if per==2:base=(dx,dw)
            else:result["error_metrics"]=probe.compare(base,(dx,dw))
        if count!=rows:
            z=x.double()*inv.double()[:,None];q=g.double()*w.double()
            ref_dx=(q-z*(q*z).mean(-1,keepdim=True))*inv.double()[:,None]
            ref_dw=(g.double()*z).sum(0)
            result["reference_errors"]=probe.compare((ref_dx,ref_dw),(dx,dw))
        return result
    return {"bf16":test(rows,torch.bfloat16),"fp32":test(37,torch.float32)}

def pole(rows,back,keep):
    from alphabet.grouped_pole_gemm import _pole_residual_kernel as kernel
    torch.manual_seed(192)
    def test(n,reference=False):
        dtype=torch.float32 if back and keep else torch.bfloat16
        src=torch.randn((4,n,64) if back else (4,64,n),device="cuda",dtype=dtype)*.1
        x=src if back else src.transpose(1,2)
        w=torch.randn((4,64,64),device=x.device,dtype=torch.bfloat16)*.1
        if back:w=w.transpose(1,2)
        result={}
        for tile in (64,128):
            y=(x.new_empty((4,64,n),dtype=torch.bfloat16).transpose(1,2) if back else torch.empty((4,n,64),device=x.device,dtype=torch.float32 if keep else torch.bfloat16))
            def launch():return kernel[(triton.cdiv(n,tile),4)](x,w,y,n,*x.stride(),*w.stride(),*y.stride(),tile,num_warps=4)
            compiled=launch()
            if not reference:result[str(tile)]=dict(**probe.elapsed(launch),asm=probe.asm(compiled.asm["ptx"].encode(),compiled.name))
            if tile==64:base=y
            else:result["error_metrics"]=probe.compare(base,y)
        if reference:
            oracle=(torch.bmm(x.bfloat16().double(),w.double())+x.double()).to(y.dtype)
            result["reference_errors"]=probe.compare(oracle,y)
        return result
    return {"bf16":test(rows),"fp32":test(31,True)}

def masked_widths():
    from alphabet.tiled_swiglu_rmsnorm import _swiglu_vec2d_kernel as kernel
    out={};torch.manual_seed(432)
    for h in (15,63,127,193,513):
        x=torch.randn((37,2*h),device="cuda")
        g=torch.randn((37,h),device="cuda")
        a,b=x.double().chunk(2,-1);sig=b.sigmoid()
        refs=(a*b*sig,torch.cat((g.double()*b*sig,g.double()*a*sig*(1+b*(1-sig))),-1))
        c=min(512,triton.next_power_of_2(h))
        for back,ref in enumerate(refs):
            y=torch.empty_like(ref,dtype=torch.float32)
            kernel[(triton.cdiv(37,8),triton.cdiv(h,c))](x,g,y,37,h,8,c,bool(back),wide=True,fused_math=True,
                enable_fp_fusion=False,num_warps=4)
            out[f"{h}/{back}"]=probe.compare(ref,y)
    return out

def main():
    cfg=json.loads(Path(sys.argv[2]).read_text())
    probe.dest=Path(sys.argv[1])
    props=torch.cuda.get_device_properties(0)
    probe.RESULT["hardware"]={k:getattr(props,k,None) for k in ("major","minor","multi_processor_count","total_memory","regs_per_multiprocessor","max_threads_per_multi_processor","shared_memory_per_multiprocessor","shared_memory_per_block_optin","warp_size")}
    probe.publish()
    probe.safe("masked_widths",masked_widths)
    from wave3_activation import activation
    for rows,h in cfg["ragged_shapes"]:
        probe.safe(f"padding/{rows}/{h}",lambda:activation(rows,h,True))
    for rows,h in cfg["wide_shapes"]:
        probe.safe(f"columns/{rows}/{h}",lambda:activation(rows,h,False))
    for b in (0,1):probe.safe("vector/"+str(b),lambda:probe.grouped(bool(b),"grouped_vector"))
    for rows,w in cfg["norm_shapes"]:
        probe.safe(f"rms/{rows}/{w}",lambda:norm(rows,w))
    for h in (14,7):
        rows=2048*h*h*4
        for back,keep in ((0,0),(0,1),(1,0),(1,1)):
            probe.safe(f"pole/{rows}/{back}/{keep}",lambda:pole(rows,back,keep))
    probe.publish()

if __name__=="__main__":main()
