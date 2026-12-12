import torch,json
from itertools import product
from va_v10_serial import early,late
from va_v10_quadrature import early_scan,late_fused
torch.manual_seed(817)
for mode,n,bf16,crop,zero in product(('early','late'),(7,14,28,56),(False,True),(False,True),(False,True)):
 if mode=='late' and (crop or n>14):continue
 lanes=16 if mode=='late' else 32
 u=torch.randn(1,n,n,2,2,2,device='cuda')*.22 if mode=='late' else torch.randn(1,n,n,2*lanes,device='cuda')*.22
 if zero:u.zero_()
 if mode=='early' and bf16:u=u.bfloat16()
 p=torch.randn(lanes,4,4,2,device='cuda')*.18
 p[:,:,:2]*=.89/p[:,:,:2].norm(dim=-1,keepdim=True)
 c=torch.tensor([1.047,.524,.3,.1],device='cuda').repeat(lanes,1)
 m=n//2 if crop else n;inv=torch.rand(m,m,lanes,4,device='cuda')*.6+.6
 a=[v.detach().requires_grad_() for v in (u,p,c)];b=[v.detach().clone().requires_grad_() for v in (u,p,c)]
 if mode=='early':
  out=early(*a,inv,crop)
  ref=early_scan(torch.stack(b[0].chunk(2,-1),-1).permute(0,3,1,2,4),*b[1:],inv,True,crop)
 else:
  out=late(*a,bf16,True)
  ref=late_fused(b[0].permute(0,3,1,2,4,5),*b[1:],True,bf16,True)
 seed=torch.randn_like(out)/out.numel()
 ga=torch.autograd.grad(out,a,seed);gb=torch.autograd.grad(ref,b,seed)
 f=(out.float()-ref.float()).abs().max().item();g=max((x.float()-y.float()).abs().max().item() for x,y in zip(ga,gb))
 print(json.dumps(dict(mode=mode,n=n,bf16=bf16,crop=crop,zero=zero,forward=f,adjoint=g)),flush=True)
 assert f<=(1e-6 if not bf16 else .01) and g<=(1e-6 if not bf16 else 5e-5)
