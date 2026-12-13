"""Cartesian carrier rotation and its adjoint, one thread per pole."""
import torch
from torch import Tensor
from torch.library import triton_op,wrap_triton
import triton
import triton.language as tl


@triton.jit
def _rotate(R,I,T,X,Y,W,A,B,O,DR,DI,DT,DX,DY,DW,DA,DB,
            n,sr:tl.constexpr,si:tl.constexpr,BACK:tl.constexpr):
    i=tl.program_id(0)*32+tl.arange(0,32)
    valid=i<n
    r=tl.load(R+i*sr,valid,0.)
    j=tl.load(I+i*si,valid,0.)
    t=tl.load(T+i*2,valid,0.)
    u=tl.load(T+i*2+1,valid,0.)
    x=tl.load(X+i,valid,0.)
    y=tl.load(Y+i,valid,0.)
    w=tl.load(W+i,valid,0.)
    a=tl.load(A+i,valid,0.)
    b=tl.load(B+i,valid,0.)
    z=tl.full((32,),0.,tl.float32)
    phase=(-t,-u,t,z,t-u,u,u-t,z,z)
    gains=(x,y,x,a,w,y,w,b,z)
    dr=z
    di=z
    dg=()
    dp=()
    for k in tl.static_range(9):
        c=tl.cos(phase[k])
        s=tl.sin(phase[k])
        re=r*c-j*s
        im=r*s+j*c
        p=O+i*18+k*2
        if BACK:
            gr=tl.load(p,valid,0.)
            gi=tl.load(p+1,valid,0.)
            dg=dg+(gr*re+gi*im,)
            ar=gr*gains[k]
            ai=gi*gains[k]
            dr+=ar*c+ai*s
            di+=ai*c-ar*s
            dp=dp+(ai*re-ar*im,)
        else:
            tl.store(p,re*gains[k],valid)
            tl.store(p+1,im*gains[k],valid)
    if BACK:
        tl.store(DR+i,dr,valid)
        tl.store(DI+i,di,valid)
        tl.store(DT+2*i,dp[2]-dp[0]+dp[4]-dp[6],valid)
        tl.store(DT+2*i+1,dp[5]-dp[1]+dp[6]-dp[4],valid)
        tl.store(DX+i,dg[0]+dg[2],valid)
        tl.store(DY+i,dg[1]+dg[5],valid)
        tl.store(DW+i,dg[4]+dg[6],valid)
        tl.store(DA+i,dg[3],valid)
        tl.store(DB+i,dg[7],valid)


@triton_op("alphabet_v15::rotate",mutates_args=())
def rotate(r:Tensor,i:Tensor,t:Tensor,x:Tensor,y:Tensor,w:Tensor,a:Tensor,b:Tensor)->Tensor:
    o=r.new_empty((r.numel(),9,2))
    wrap_triton(_rotate)[(triton.cdiv(r.numel(),32),)](
        r,i,t,x,y,w,a,b,o,r,i,t,x,y,w,a,b,r.numel(),r.stride(0),i.stride(0),False,
        num_warps=1,enable_fp_fusion=False)
    return o


@triton_op("alphabet_v15::rotate_grad",mutates_args=())
def rotate_grad(r:Tensor,i:Tensor,t:Tensor,x:Tensor,y:Tensor,w:Tensor,a:Tensor,b:Tensor,g:Tensor)->tuple[Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor,Tensor]:
    grads=tuple(v.new_empty(v.shape) for v in (r,i,t,x,y,w,a,b))
    wrap_triton(_rotate)[(triton.cdiv(r.numel(),32),)](
        r,i,t,x,y,w,a,b,g.contiguous(),*grads,r.numel(),r.stride(0),i.stride(0),True,
        num_warps=1,enable_fp_fusion=False)
    return grads


def save(ctx,inputs,output):ctx.save_for_backward(*inputs)
def backward(ctx,g):return rotate_grad(*ctx.saved_tensors,g)
rotate.register_autograd(backward,setup_context=save)
