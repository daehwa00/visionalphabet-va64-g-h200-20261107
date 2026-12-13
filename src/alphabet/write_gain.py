"""Apply the reader gain and reduce its adjoint across both component planes."""
import torch,triton
import triton.language as tl
from torch import Tensor
from torch.library import wrap_triton,triton_op


@triton.jit
def _head_gain(x,logits,up,out,dlogits,rows,H:tl.constexpr,M:tl.constexpr,
               R:tl.constexpr,BACK:tl.constexpr):
    i=tl.program_id(0)*R+tl.arange(0,R)
    pos=(i//H*2*H+i%H)[:,None]*M+tl.arange(0,M)[None,:]
    mask=i<rows
    p=tl.sigmoid(tl.load(logits+i,mask,0.).to(tl.float32))
    factor=2.*p
    u=tl.load(x+pos,mask[:,None],0.).to(tl.float32)
    v=tl.load(x+pos+H*M,mask[:,None],0.).to(tl.float32)
    if BACK:
        a=tl.load(up+pos,mask[:,None],0.).to(tl.float32)
        b=tl.load(up+pos+H*M,mask[:,None],0.).to(tl.float32)
        df=tl.sum(a*u,1)+tl.sum(b*v,1)
        tl.store(dlogits+i,(df*2.)*p*(1.-p),mask)
        u=a
        v=b
    tl.store(out+pos,u*factor[:,None],mask[:,None])
    tl.store(out+pos+H*M,v*factor[:,None],mask[:,None])


@triton_op('alphabet_v14::head_gain',mutates_args=())
def head_gain(x:Tensor,p:Tensor)->Tensor:
    out=torch.empty_like(x)
    heads=p.shape[-1]
    modes=x.shape[-1]//(2*heads)
    rows=p.numel()
    wrap_triton(_head_gain)[(triton.cdiv(rows,128),)](
        x,p,x,out,p,rows,heads,modes,128,False,enable_fp_fusion=False)
    return out


@triton_op('alphabet_v14::head_gain_adj',mutates_args=())
def head_gain_adj(x:Tensor,p:Tensor,g:Tensor)->tuple[Tensor,Tensor]:
    dx,dp=torch.empty_like(x),torch.empty_like(p)
    heads=p.shape[-1]
    modes=x.shape[-1]//(2*heads)
    rows=p.numel()
    wrap_triton(_head_gain)[(triton.cdiv(rows,128),)](
        x,p,g.contiguous(),dx,dp,rows,heads,modes,128,True,enable_fp_fusion=False)
    return dx,dp


def save(ctx,inputs,output):ctx.save_for_backward(*inputs)
def backward(ctx,g):return head_gain_adj(*ctx.saved_tensors,g)
head_gain.register_autograd(backward,setup_context=save)
