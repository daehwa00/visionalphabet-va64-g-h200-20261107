"""Reader and context normalization over a shared BF16 input row."""
import torch
import triton
import triton.language as tl
from torch.library import wrap_triton, triton_op
from torch import Tensor
from .tiled_swiglu_rmsnorm import _vec_sms


@triton.jit
def _dual_norm(x,w,y,z,inv,rows,W:tl.constexpr,C:tl.constexpr,R:tl.constexpr,eps:tl.constexpr):
    row=(tl.num_programs(0)-1-tl.program_id(0))*R+tl.arange(0,R)
    col=tl.arange(0,C)
    idx=row[:,None]*W+col[None,:]
    mask=(row[:,None]<rows)&(col[None,:]<W)
    a=tl.load(x+idx,mask,0.).to(tl.float32)
    scale=tl.load(w+col,col<W,0.).to(tl.float32)
    energy=tl.sum(a*a,1)/W
    u=tl.rsqrt(energy+eps)
    v=tl.rsqrt(energy+1.e-6)
    tl.store(inv+row,u,row<rows)
    tl.store(inv+rows+row,v,row<rows)
    tl.store(y+idx,(a*u[:,None])*scale[None,:],mask)
    tl.store(z+idx,a*v[:,None],mask)


@triton.jit
def _dual_vjp(x,w,inv,dy,dz,skip,dx,partial,rows,W:tl.constexpr,C:tl.constexpr,R:tl.constexpr):
    pid=tl.program_id(0)
    col=tl.arange(0,C)
    scale=tl.load(w+col,col<W,0.).to(tl.float32)
    dw=tl.full((R,C),0.,tl.float32)
    for start in range(pid*R,rows,tl.num_programs(0)*R):
        row=start+tl.arange(0,R)
        idx=row[:,None]*W+col[None,:]
        mask=(row[:,None]<rows)&(col[None,:]<W)
        a=tl.load(x+idx,mask,0.).to(tl.float32)
        g=tl.load(dy+idx,mask,0.).to(tl.float32)
        h=tl.load(dz+idx,mask,0.).to(tl.float32)
        s=tl.load(skip+idx,mask,0.).to(tl.float32)
        u=tl.load(inv+row,row<rows,0.)
        v=tl.load(inv+rows+row,row<rows,0.)
        b=a*u[:,None]
        c=a*v[:,None]
        dw+=g*b
        scaled=g*scale[None,:]
        ga=(scaled-(b/W)*tl.sum(b*scaled,1)[:,None])*u[:,None]
        gb=(h-(c/W)*tl.sum(c*h,1)[:,None])*v[:,None]
        ga=ga.to(tl.bfloat16).to(tl.float32)
        gb=gb.to(tl.bfloat16).to(tl.float32)
        d=(s+gb).to(tl.bfloat16).to(tl.float32)+ga
        tl.store(dx+idx,d,mask)
    tl.store(partial+pid*W+col,tl.sum(dw,0),col<W)


@triton_op('alphabet_v14::dual_norm',mutates_args=())
def dual_norm(x:Tensor,w:Tensor,eps:float)->tuple[Tensor,Tensor,Tensor]:
    width=x.shape[-1]
    rows=x.numel()//width
    y,z=torch.empty_like(x),torch.empty_like(x)
    inv=x.new_empty((2,rows),dtype=torch.float32)
    wrap_triton(_dual_norm)[(triton.cdiv(rows,8),)](
        x,w,y,z,inv,rows,width,triton.next_power_of_2(width),8,eps,enable_fp_fusion=False)
    return y,z,inv


@triton_op('alphabet_v14::dual_vjp',mutates_args=())
def dual_vjp(x:Tensor,w:Tensor,inv:Tensor,dy:Tensor,dz:Tensor,skip:Tensor)->tuple[Tensor,Tensor]:
    width=x.shape[-1]
    rows=x.numel()//width
    cols=triton.next_power_of_2(width)
    # Halve the reduction tile with the warp count so each thread
    # still owns at most eight elements on wider feature maps.
    warps=2 if cols>=128 else 4
    tile=max(1,min(16,256*warps//cols))
    ctas=min(_vec_sms(x.device.index)*8,triton.cdiv(rows,tile))
    dx=torch.empty_like(x)
    partial=x.new_empty((ctas,width),dtype=torch.float32)
    wrap_triton(_dual_vjp)[(ctas,)](
        x,w,inv,dy.contiguous(),dz.contiguous(),skip.contiguous(),dx,partial,rows,width,
        cols,tile,num_warps=warps,enable_fp_fusion=False)
    return dx,partial.sum(0).to(w.dtype)


class ReaderInput(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,eps):
        y,z,inv=dual_norm(x,weight,eps)
        ctx.save_for_backward(x,weight,inv)
        return x.view_as(x),y,z

    @staticmethod
    def backward(ctx,skip,dy,dz):
        dx,dw=dual_vjp(*ctx.saved_tensors,dy,dz,skip)
        return dx,dw,None
