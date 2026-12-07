"""Independent pitches and column widths on the measured B2048 activation shapes."""
import torch
import triton
import wave3_micro as probe
from alphabet.tiled_swiglu_rmsnorm import _swiglu_vec2d_kernel as kernel, _off_swiglu, _off_swiglu_backward

def activation(rows,h,padded):
    torch.manual_seed(182)
    gap=(-2*h)%8 if padded else 0
    def run(n,dtype):
        joint=torch.randn((n,2*h+gap),device="cuda",dtype=dtype)
        grad=torch.randn((n,h),device="cuda",dtype=dtype)
        d={}
        def ref_f():
            j=joint[:,:2*h].contiguous()
            if padded:return _off_swiglu(j)
            v,g=j.chunk(2,-1);return v*torch.nn.functional.silu(g)
        def ref_b():
            j=joint[:,:2*h].contiguous()
            if padded:return torch.nn.functional.pad(_off_swiglu_backward(j,grad),(0,gap))
            v,g=j.chunk(2,-1)
            return torch.cat((grad*torch.nn.functional.silu(g),torch.ops.aten.silu_backward(grad*v,g)),-1)
        for back,ref in enumerate((ref_f,ref_b)):
            dst=torch.empty((n,2*h+gap) if back else (n,h),device="cuda",dtype=dtype)
            if n==rows:
                # Closures with no tensor arguments can trigger graph caching of data pointers.
                # Captured tensors here are still Dynamo graph inputs through their closure cells.
                compiled=torch.compile(ref,fullgraph=True,dynamic=False)
                rv=compiled();items={"base":probe.elapsed(compiled)}
            else:
                v,g=joint[:,:2*h].double().chunk(2,-1);sig=g.sigmoid()
                rv=(torch.nn.functional.pad(torch.cat((grad.double()*g*sig,grad.double()*v*sig*(1+g*(1-sig))),-1),(0,gap)) if back else v*g*sig)
                items={}
            for c in ((min(512,triton.next_power_of_2(h)),) if padded else (64,128,256)):
                def fn():
                    return kernel[(triton.cdiv(n,8),triton.cdiv(h,c))](joint,grad,dst,n,h,8,c,bool(back),
                        wide=not padded,fused_math=not padded,row_padding=gap,num_warps=4,enable_fp_fusion=False)
                built=fn();v=probe.compare(rv,dst)
                items[str(c)]={"error_metrics":v}
                if n==rows:
                    items[str(c)].update(**probe.elapsed(fn),asm=probe.asm(built.asm["ptx"].encode(),built.name))
            d[str(back)]=items
        return d
    return {"bf16":run(rows,torch.bfloat16),"fp32":run(37,torch.float32)}
