import json
import torch
from alphabet.va_v103_polar import polar_write
from alphabet.va_v103_context import context_rms
from architecture import coefficients,polar_action
torch.manual_seed(501)
for n in (7,14):
    x=torch.randn(3,n,n,128,device='cuda',dtype=torch.bfloat16,requires_grad=True)
    p=torch.randn(3,n,n,32,5,device='cuda',requires_grad=True)
    y=polar_write(x,p)
    ref=polar_action(x,coefficients(p[...,1:]),2*p[...,0].sigmoid()).to(x.dtype)
    g=torch.randn_like(y)/y.numel()**.5
    ga=torch.autograd.grad(y,(x,p),g);gb=torch.autograd.grad(ref,(x,p),g)
    d=float((y-ref).abs().max())
    errs=[float((a.float()-b.float()).abs().max()) for a,b in zip(ga,gb)]
    print(json.dumps(dict(kind="polar_write",n=n,forward=d,adjoint=errs)),flush=True)
    assert d<=.015625 and errs[1]<1e-6 and errs[0]<.00025
    y,_=context_rms(x)
    ref=torch.nn.functional.rms_norm(x.float(),(128,),eps=1e-6).bfloat16()
    ga=torch.autograd.grad(y,x,g)[0];gb=torch.autograd.grad(ref,x,g)[0]
    d=float((y-ref).abs().max());err=float((ga-gb).abs().max())
    print(json.dumps(dict(kind="normalized_context",n=n,forward=d,adjoint=err)),flush=True)
    assert d<.016 and err<.00025
