import torch,json
from itertools import product
from va_v10_serial import fused_early
from va_v10_quadrature import early_scan
torch.manual_seed(831)
for n,bf16,crop,zero in product((7,14,28,56),(False,True),(False,True),(False,True)):
 lanes=32;m=n//2 if crop else n
 u=torch.randn(1,n,n,2*lanes,device='cuda')*.22
 if zero:u.zero_()
 if bf16:u=u.bfloat16()
 p=torch.randn(lanes,4,4,2,device='cuda')*.18;p[:,:,:2]*=.89/p[:,:,:2].norm(dim=-1,keepdim=True)
 c=torch.tensor([1.047,.524,.3,.1],device='cuda').repeat(lanes,1)
 ep=torch.randn(lanes,62,device='cuda')*.1;ep[:,-4:]+=1
 inv=torch.rand(m,m,lanes,4,device='cuda')*.6+.6
 a=[v.detach().requires_grad_() for v in (u,p,c,ep)];b=[v.detach().clone().requires_grad_() for v in (u,p,c,ep)]
 out=fused_early(*a[:3],inv,a[3],crop)
 fields=early_scan(torch.stack(b[0].chunk(2,-1),-1).permute(0,3,1,2,4),*b[1:3],inv,True,crop).float()
 re,im=fields.chunk(2,-1);s=torch.complex(re,im).transpose(-1,-2)
 if not crop:s=s[...,[0,2,1,3]]
 e=b[3];comp=lambda v:torch.view_as_complex(v.reshape(lanes,-1,2).contiguous())
 anchor=comp(e[:,:8]);anti=comp(e[:,8:16]);vac=comp(e[:,16:18]).squeeze(-1);sq=comp(e[:,18:26]);mat=comp(e[:,26:58]).reshape(lanes,4,4)
 z=s*e[:,58:]+sq*s.conj();power=z.abs().square().mean(-1)
 result=(anchor.conj()*s+anti.conj()*s.conj()).sum(-1)+vac+(z.conj()*(mat@z.unsqueeze(-1)).squeeze(-1)).sum(-1)*(power+1e-6).rsqrt()
 ref=torch.cat((result.real,result.imag),-1).to(torch.float32 if crop else u.dtype)
 seed=torch.randn_like(out)/out.numel();ga=torch.autograd.grad(out,a,seed);gb=torch.autograd.grad(ref,b,seed)
 f=(out.float()-ref.float()).abs().max().item();gs=[(x.float()-y.float()).abs().max().item() for x,y in zip(ga,gb)]
 print(json.dumps(dict(n=n,bf16=bf16,crop=crop,zero=zero,forward=f,adjoints=gs)),flush=True)
 assert f<=(1e-6 if not bf16 else .003) and max(gs)<=(1e-6 if not bf16 else .0001)
