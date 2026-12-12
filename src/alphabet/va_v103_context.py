"""Round normalized convolution inputs at the existing BF16 autocast boundary."""
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op,wrap_triton


@triton.jit
def _context_kernel(x,dy,y,inv,rows,C:tl.constexpr,R:tl.constexpr,W:tl.constexpr,BACK:tl.constexpr):
    r=tl.program_id(0)*R+tl.arange(0,R);c=tl.arange(0,C)
    idx=r[:,None]*W+c[None,:];mask=(r[:,None]<rows)&(c[None,:]<W)
    val=tl.load(x+idx,mask,0).to(tl.float32)
    if BACK:
        s=tl.load(inv+r,r<rows,0)
        g=tl.load(dy+idx,mask,0).to(tl.float32)
        z=val*s[:,None]
        dot=tl.sum(z*g,1)
        result=(g-(z/W)*dot[:,None])*s[:,None]
    else:
        s=tl.rsqrt(tl.sum(val*val,1)/W+1e-6)
        tl.store(inv+r,s,r<rows)
        result=val*s[:,None]
    tl.store(y+idx,result,mask)


@triton_op("alphabet_v103::context_rms",mutates_args=())
def context_rms(x:Tensor)->tuple[Tensor,Tensor]:
    y=torch.empty_like(x,dtype=torch.bfloat16)
    inv=x.new_empty(x.shape[:-1],dtype=torch.float32)
    width=x.shape[-1];rows=inv.numel()
    wrap_triton(_context_kernel)[(triton.cdiv(rows,8),)](x,x,y,inv,rows,triton.next_power_of_2(width),8,width,False,enable_fp_fusion=False)
    return y,inv


@triton_op("alphabet_v103::context_rms_backward",mutates_args=())
def context_bwd(x:Tensor,g:Tensor,s:Tensor)->Tensor:
    y=torch.empty_like(x)
    width=x.shape[-1];rows=s.numel()
    wrap_triton(_context_kernel)[(triton.cdiv(rows,8),)](x,g.contiguous(),y,s,rows,triton.next_power_of_2(width),8,width,True,enable_fp_fusion=False)
    return y


def setup(ctx,inputs,output):
    ctx.save_for_backward(inputs[0],output[1])
    ctx.mark_non_differentiable(output[1])


def backward(ctx,g,_):
    x,s=ctx.saved_tensors
    return context_bwd(x,g,s)


context_rms.register_autograd(backward,setup_context=setup)


def normalize_for_convolution(x,width):
    if (x.is_cuda and x.is_contiguous() and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda")==torch.bfloat16):
        return context_rms(x)[0]
    return torch.nn.functional.rms_norm(x.float(),(width,),eps=1e-6)
