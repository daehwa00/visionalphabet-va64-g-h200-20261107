"""Paired dense projections with a BF16 SwiGLU epilogue and exact replay."""
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op, wrap_triton


@triton.jit
def _gated_product(x, w, dy, wo, out, rows, width:tl.constexpr, hidden:tl.constexpr,
                   BACK:tl.constexpr, BM:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr,
                   WIDE:tl.constexpr=False):
    # Sweep adjacent hidden tiles together, reverse row order for the adjoint.
    rid = tl.program_id(0) // tl.cdiv(hidden, BN)
    if BACK:
        rid = tl.num_programs(0) // tl.cdiv(hidden, BN) - 1 - rid
    if WIDE:
        rid = rid.to(tl.int64)
    row = rid * BM + tl.arange(0,BM)
    col = (tl.program_id(0) % tl.cdiv(hidden, BN))*BN + tl.arange(0,BN)
    a = tl.full((BM,BN),0,tl.float32)
    b = tl.full((BM,BN),0,tl.float32)
    if BACK:
        d = tl.full((BM,BN),0,tl.float32)
    for start in range(0,width,BK):
        k = start + tl.arange(0,BK)
        valid=(row[:,None]<rows)&(k[None,:]<width)
        offset=row[:,None]*width+k[None,:]
        xx=tl.load(x+offset,valid,0)
        mask=(k[:,None]<width)&(col[None,:]<hidden)
        v=tl.load(w+col[None,:]*width+k[:,None],mask,0)
        g=tl.load(w+(col[None,:]+hidden)*width+k[:,None],mask,0)
        a=tl.dot(xx,v,a)
        b=tl.dot(xx,g,b)
        if BACK:
            delta=tl.load(dy+offset,valid,0)
            if hidden % 8 and width % 8 == 0:
                o=tl.load(wo+col[None,:]*width+k[:,None],mask,0)
            else:
                o=tl.load(wo+k[:,None]*hidden+col[None,:],mask,0)
            d=tl.dot(delta,o,d)
    mask=(row[:,None]<rows)&(col[None,:]<hidden)
    value=a.to(tl.bfloat16).to(tl.float32)
    gate=b.to(tl.bfloat16).to(tl.float32)
    sigmoid=1.0/(1.0+tl.exp(-gate))
    activation=(gate*sigmoid).to(tl.bfloat16).to(tl.float32)
    if BACK:
        off=row[:,None]*(2*hidden)+col[None,:]
        grad=d.to(tl.bfloat16).to(tl.float32)
        gate_grad=(grad*value).to(tl.bfloat16).to(tl.float32)
        derivative=sigmoid*(1+gate*(1-sigmoid))
        tl.store(out+off,grad*activation,mask)
        tl.store(out+off+hidden,gate_grad*derivative,mask)
    else:
        tl.store(out+row[:,None]*hidden+col[None,:],value*activation,mask)


def _product(x, w, dy, wo, backward):
    width=x.shape[-1]
    hidden=w.shape[0]//2
    rows=x.numel()//width
    # A short forward projection fits in one tile. For multiple
    # columns limit the K tail and the lifetime of the accumulators.
    # A 16-byte row alignment lets the adjoint load the output
    # projection with the same K-contiguous layout as the two gates.
    if backward and hidden % 8 and width % 8 == 0:
        wo=wo.T.contiguous()
    if not backward and hidden % 8 and width % 8 == 0:
        bm,bn,bk,warps=128,32,32,4
    elif hidden <= 128 and not backward:
        bm,bn,bk,warps=64,128,32,4
    elif hidden <= 128 and width % 64 == 0:
        bm,bn,bk,warps=64,64,64,4
    else:
        bm,bn,bk,warps=64,64,32,4
    wide=rows*max(width,2*hidden)>=2**31
    out=x.new_empty((*x.shape[:-1],hidden*(2 if backward else 1)))
    wrap_triton(_gated_product)[(triton.cdiv(rows,bm)*triton.cdiv(hidden,bn),)](
        x,w,dy,wo,out,rows,width,hidden,backward,bm,bn,bk,wide,
        num_warps=warps,num_stages=2,enable_fp_fusion=False)
    return out


@triton_op("alphabet_v14::gate_forward",mutates_args=())
def gate_forward(x:Tensor,w:Tensor)->Tensor:
    return _product(x,w,x,w,False)


@triton_op("alphabet_v14::gate_reverse",mutates_args=())
def gate_reverse(x:Tensor,w:Tensor,dy:Tensor,wo:Tensor)->Tensor:
    return _product(x,w,dy,wo,True)


class ReplaySwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, wo, skip):
        y=gate_forward(x,w)
        ctx.save_for_backward(x,w,wo,y)
        if skip is not None:
            from .project_swiglu import residual_projection
            return residual_projection(y,wo,skip)
        return torch.nn.functional.linear(y,wo)

    @staticmethod
    def backward(ctx, grad):
        x,w,wo,y=ctx.saved_tensors
        dy=grad.contiguous()
        dj=gate_reverse(x,w,dy,wo)
        dgate=dj.view(-1,dj.shape[-1])
        dx=(dgate @ w).view_as(x)
        dw=dgate.T @ x.view(-1,x.shape[-1])
        dwo=dy.view(-1,dy.shape[-1]).T @ y.view(-1,y.shape[-1])
        return dx,dw,dwo,grad if ctx.needs_input_grad[3] else None


def project(x, w, wo, skip=None):
    # Keep the original GEMM reduction order for tail rows, odd gates,
    # and small matrices with fewer than four full 128-row tiles.
    hidden = wo.shape[1]
    rows = x.numel() // x.shape[-1]
    if hidden % 2 or rows % 4 or rows < 4 * 128:
        from .tiled_swiglu_rmsnorm import _off_swiglu
        out = torch.nn.functional.linear(_off_swiglu(torch.nn.functional.linear(x, w)), wo)
        return out if skip is None else out + skip
    return ReplaySwiGLU.apply(x, w, wo, skip)
