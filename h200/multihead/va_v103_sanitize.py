"""Exercise the packed producer, linked consumer, and both native adjoints."""
import torch
from va_coherent_carry import CoherentCarry, scan
from v8_backbone import _axis_poles
from alphabet.va_v103_residual import residual_rms

def exercise(n):
    torch.manual_seed(n)
    batch=4
    def input_field():
        return torch.randn(batch,n,n,128,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    u,v=input_field(),input_field()
    axes=(torch.randn(256,2,device="cuda")*.2 for _ in range(4))
    pole=_axis_poles(*axes).detach().requires_grad_()
    ctrl=torch.tensor([.72,.33,.14,.1],device="cuda").repeat(256,1).requires_grad_()
    link=CoherentCarry(64).cuda()
    link.r.data.fill_(.2)
    empty=u.new_empty(0,dtype=torch.float32)
    left,z,*_=scan(u,pole,ctrl,empty,empty,True,True)
    right,*_=scan(v,pole,ctrl,z,link.weights(),True,False)
    first,second=input_field(),input_field()
    weight=torch.ones(128,dtype=u.dtype,device="cuda",requires_grad=True)
    raw,norm,_=residual_rms(first,second,weight,1e-6)
    loss=left.float().square().mean()+right.float().square().mean()+norm.float().square().mean()+raw.float().mean()
    loss.backward()
    assert all(t.grad is not None and t.grad.isfinite().all() for t in (u,v,pole,ctrl,link.r,link.phi,first,second,weight))
    torch.cuda.synchronize()
if __name__=="__main__":
    for size in (7,14):exercise(size)
    from alphabet.va_v103_context import context_rms
    from alphabet.va_v103_polar import polar_write
    from va_v12_optimizer import HoistedAdamW
    context=torch.randn(4,7,7,104,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    drive=torch.randn(4,7,7,128,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    params=torch.randn(4,7,7,32,5,device='cuda',requires_grad=True)
    loss=context_rms(context)[0].float().square().mean()+polar_write(drive,params).float().square().mean()
    loss.backward()
    assert all(x.grad.isfinite().all() for x in (drive,params,context))
    weights=[torch.nn.Parameter(torch.randn(37,device='cuda')) for _ in range(163)]
    opt=HoistedAdamW(weights,lr=torch.tensor(.001,device='cuda'),fused=True,capturable=True)
    for w in weights:w.grad=torch.ones_like(w)
    opt.step()
    torch.cuda.synchronize()
