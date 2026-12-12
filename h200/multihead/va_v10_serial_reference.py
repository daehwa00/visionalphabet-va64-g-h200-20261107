"""Direct FP64-reference comparison for the coalesced FP32 schedule."""
import json
from itertools import product
import torch
from va_v10_quadrature import serial
from va_v10_serial import early,late
import va_v10_verify as original

torch.manual_seed(941)
for n,crop,zero in product((7,14,28,56),(False,True),(False,True)):
    lanes=2;m=n//2 if crop else n
    u=torch.randn(1,n,n,2*lanes,device='cuda')*.31
    if zero:u.zero_()
    p=torch.randn(lanes,4,4,2,device='cuda')*.18
    p[:,:,:2]*=.89/p[:,:,:2].norm(dim=-1,keepdim=True)
    c=torch.tensor([[1.047,.524,.29,.1],[.9,.4,-.71,.1]],device='cuda')
    inv=torch.rand(m,m,lanes,4,device='cuda')*.6+.6
    measured=[v.detach().requires_grad_() for v in (u,p,c)]
    precise=[v.double().detach().requires_grad_() for v in (u,p,c)]
    actual=early(*measured,inv,crop)
    pair=torch.stack(precise[0].chunk(2,-1),-1)
    exact=serial(pair,*precise[1:],True,crop)*inv.double().unsqueeze(-1)
    re,im=exact.transpose(-3,-2).unbind(-1)
    order=[0,1,2,3] if crop else [0,2,1,3]
    expected=torch.cat((re[...,order,:],im[...,order,:]),-1)
    seed=torch.randn_like(actual)/actual.numel()
    gradients=torch.autograd.grad(actual,measured,seed)
    reference=torch.autograd.grad(expected,precise,seed.double())
    errors=[(actual.double()-expected).abs().max().item(),*((a.double()-b).abs().max().item() for a,b in zip(gradients,reference))]
    print(json.dumps(dict(kind='direct_fp64_reference',n=n,crop=crop,zero=zero,errors=errors)),flush=True)
    assert max(errors)<=1e-6

original.late_fused=lambda query,poles,controls,mode,bf16,promote:late(query.permute(0,2,3,1,4,5),poles,controls,bf16,promote)
original.late_cases()
