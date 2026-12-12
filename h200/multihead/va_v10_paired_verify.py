import json,torch
from itertools import product
from va_v10_serial import early,late,fused_early
from v8_backbone import _axis_poles
torch.manual_seed(977)
for kind,n,crop,bf16,zero in product(('early','collapse','late'),(7,14,28,56),(False,True),(False,True),(False,True)):
 if kind=='late' and (n>14 or crop):continue
 lanes=32;m=n//2 if crop else n
 u=torch.randn(8,n,n,4,2,2,device='cuda')*.22 if kind=='late' else torch.randn(8,n,n,lanes*2,device='cuda')*.22
 if zero:u.zero_()
 if kind!='late' and bf16:u=u.bfloat16()
 base=torch.randn(lanes,4,2,device='cuda')*.18;base[:,:2]*=.87/base[:,:2].norm(dim=-1,keepdim=True)
 ctrl=torch.tensor([1.047,.524,.29,.1],device='cuda').repeat(lanes,1)
 ep=torch.randn(lanes,62,device='cuda')*.1;ep[:,-4:]+=1
 inv=torch.rand(m,m,lanes,4,device='cuda')*.6+.6
 a=[v.detach().requires_grad_() for v in (u,base,ctrl,ep)];b=[v.detach().clone().requires_grad_() for v in (u,base,ctrl,ep)]
 def run(values,paired):
  u,base,c,e=values;p=_axis_poles(*base.unbind(-2))
  if kind=='late':return late(u,p,c,bf16,True,paired=paired)
  if kind=='early':return early(u,p,c,inv,crop,paired=paired)
  return fused_early(u,p,c,inv,e,crop,paired=paired)
 out=run(a,True);ref=run(b,False);seed=torch.randn_like(out)/out.numel()
 count=4 if kind=='collapse' else 3
 ga=torch.autograd.grad(out,a[:count],seed);gb=torch.autograd.grad(ref,b[:count],seed)
 error=(out.float()-ref.float()).abs().max().item();grad=max((x.float()-y.float()).abs().max().item() for x,y in zip(ga,gb))
 print(json.dumps(dict(kind=kind,n=n,crop=crop,bf16=bf16,zero=zero,forward=error,adjoint=grad)),flush=True)
 assert error<=1e-6 and grad<=1e-6
