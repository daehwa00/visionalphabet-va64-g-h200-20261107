import torch,json
from itertools import product
from va_v10_serial import late
from va_v10_normalized_serial import late_raw
from alphabet.softball_ref3x3_fast import normalize
from v8_backbone import _axis_poles
torch.manual_seed(991)
for n,bf16,zero in product((7,14),(False,True),(False,True)):
    u=torch.randn(4,n,n,128,device='cuda')*.7
    if zero:u.zero_()
    if bf16:u=u.bfloat16()
    base=torch.randn(256,4,2,device='cuda')*.18;base[:,:2]*=.87/base[:,:2].norm(dim=-1,keepdim=True)
    ctrl=torch.tensor([1.047,.524,.29,.1],device='cuda').repeat(256,1)
    a=[v.detach().requires_grad_() for v in (u,base,ctrl)];b=[v.detach().clone().requires_grad_() for v in (u,base,ctrl)]
    out=late_raw(a[0],_axis_poles(*a[1].unbind(-2)),a[2],True,paired=True)
    query=torch.stack(normalize(b[0]).chunk(2,-1),-1).unflatten(-2,(32,2))
    ref=late(query,_axis_poles(*b[1].unbind(-2)),b[2],bf16,True,paired=True)
    seed=torch.randn_like(out)/out.numel();ga=torch.autograd.grad(out,a,seed);gb=torch.autograd.grad(ref,b,seed)
    errors=[(out.float()-ref.float()).abs().max().item(),*((x.float()-y.float()).abs().max().item() for x,y in zip(ga,gb))]
    print(json.dumps(dict(n=n,bf16=bf16,zero=zero,errors=errors)),flush=True)
    assert errors[0]<=(.01 if bf16 else 1e-6) and max(errors[1:])<=1e-6
