"""Device-event and numerical checks for the aligned wide activation."""
import json,sys,statistics
from pathlib import Path
import torch,triton
from alphabet.tiled_swiglu_rmsnorm import _wide_swiglu_forward_kernel
from final_asm import assemble
def test():
    torch.manual_seed(801)
    result={}
    for n,h,dtype in ((2048*56*56,296,torch.bfloat16),(37,296,torch.float32),(37,512,torch.float32)):
        x=torch.randn((n,2*h),device='cuda',dtype=dtype)*.35
        def control(x):
            a,b=x.chunk(2,-1);return a*torch.nn.functional.silu(b)
        ref_fn=torch.compile(control,fullgraph=True,dynamic=False)
        ref=ref_fn(x);y=torch.empty_like(ref)
        lanes=16//x.element_size()
        def launch():
            return _wide_swiglu_forward_kernel[(triton.cdiv(n*h//lanes,128),)](x,y,n*h//lanes,h,lanes,128,num_warps=4,enable_fp_fusion=False)
        k=launch()
        def timed(f):
            for _ in range(4):f()
            events=[torch.cuda.Event(enable_timing=True) for _ in range(12)];events[0].record()
            for e in events[1:]:f();e.record()
            events[-1].synchronize()
            return [a.elapsed_time(b) for a,b in zip(events,events[1:])]
        d={'exact':torch.equal(ref,y)}
        if n>37:
            d['baseline']=timed(lambda:ref_fn(x));d['trial']=timed(launch)
        else:
            a,b=x.double().chunk(2,-1);delta=y.double()-a*b*b.sigmoid()
            d['fp64_oracle_max_abs']=delta.abs().max().item()
        p=Path('/tmp/w4-activation.ptx');p.write_text(k.asm['ptx']);d['assembly']=assemble(p,k.name,'CUDA micro')
        d['ld128']='ld.global.v4.b32' in k.asm['ptx'];result[f'{n}/{h}']=d
    Path(sys.argv[1]).write_text(json.dumps(result))
if __name__=='__main__':test()
