"""BF16 residual addition and channel RMS normalization with one row read."""
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton
from .tiled_swiglu_rmsnorm import channel_rmsnorm_vjp, _launch_rms_bwd, _row_pitch


@triton.jit
def _residual_rms(a,b,w,x,y,inv,rows,width:tl.constexpr,eps:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    row=(tl.num_programs(0)-1-tl.program_id(0))*R+tl.arange(0,R)
    col=tl.arange(0,C)
    offset=row[:,None]*width+col[None,:]
    mask=(row[:,None]<rows)&(col[None,:]<width)
    v=(tl.load(a+offset,mask,0).to(tl.float32)+tl.load(b+offset,mask,0).to(tl.float32)).to(tl.bfloat16)
    vf=v.to(tl.float32)
    r=tl.rsqrt(tl.sum(vf*vf,1)/width+eps)
    scale=tl.load(w+col,col<width,0).to(tl.float32)
    tl.store(x+offset,v,mask)
    tl.store(y+offset,vf*r[:,None]*scale[None,:],mask)
    tl.store(inv+row,r,row<rows)


@triton_op("alphabet_v103::residual_rms",mutates_args=())
def residual_rms(a:Tensor,b:Tensor,w:Tensor,eps:float)->tuple[Tensor,Tensor,Tensor]:
    x,y=torch.empty_like(a),torch.empty_like(a)
    inv=a.new_empty((*a.shape[:-1],1),dtype=torch.float32)
    width=a.shape[-1];rows=a.numel()//width
    wrap_triton(_residual_rms)[(triton.cdiv(rows,8),)](a,b,w,x,y,inv,rows,width,eps,8,triton.next_power_of_2(width),enable_fp_fusion=False)
    return x,y,inv


def save(ctx,inputs,output):
    x,_,inv=output
    ctx.save_for_backward(x,inputs[2],inv)
    ctx.mark_non_differentiable(inv)


@triton_op("alphabet_v103::residual_rms_bwd",mutates_args=())
def residual_rms_bwd(x:Tensor,w:Tensor,inv:Tensor,dy:Tensor,residual:Tensor)->tuple[Tensor,Tensor]:
    return _launch_rms_bwd(x,w,inv,dy,True,True,residual)


def backward(ctx,residual,dy,unused):
    x,w,inv=ctx.saved_tensors
    if _row_pitch(dy) and _row_pitch(residual):
        grad,dw=residual_rms_bwd(x,w,inv,dy,residual)
        return grad,grad,dw,None
    dx,dw=channel_rmsnorm_vjp(x,w,inv,dy,need_dx=True,need_dw=True)
    grad=dx+residual
    return grad,grad,dw,None


residual_rms.register_autograd(backward,setup_context=save)
