"""BF16 projection epilogues with explicit activation rounding."""
import triton
import triton.language as tl
import torch
from torch import Tensor
from torch.library import triton_op,wrap_triton

@triton.jit
def _project(x,w,grad,down,output,joint,rows,D:tl.constexpr,H:tl.constexpr,P:tl.constexpr,
             M:tl.constexpr,N:tl.constexpr,K:tl.constexpr,BACK:tl.constexpr,SAVE:tl.constexpr):
    row=tl.program_id(0)*M+tl.arange(0,M)
    col=tl.program_id(1)*N+tl.arange(0,N)
    v=tl.full((M,N),0.,tl.float32)
    g=tl.full((M,N),0.,tl.float32)
    if BACK:
        dy=tl.full((M,N),0.,tl.float32)
    for start in range(0,D,K):
        k=start+tl.arange(0,K)
        mask=(k[:,None]<D)&(col[None,:]<H)
        if not BACK or not SAVE:
            a=tl.load(x+row[:,None]*D+k[None,:],(row[:,None]<rows)&(k[None,:]<D),0.)
            ptr=w+col[None,:]*D+k[:,None]
            b=tl.load(ptr,mask,0.)
            c=tl.load(ptr+H*D,mask,0.)
            g=tl.dot(a,c,g)
            v=tl.dot(a,b,v)
        if BACK:
            dout=tl.load(grad+row[:,None]*D+k[None,:],(row[:,None]<rows)&(k[None,:]<D),0.)
            wt=tl.load(down+k[:,None]*H+col[None,:],mask,0.)
            dy=tl.dot(dout,wt,dy)
    mask=(row[:,None]<rows)&(col[None,:]<H)
    dest=row[:,None]*P+col[None,:]
    if BACK and SAVE:
        value=tl.load(joint+dest,mask,0.).to(tl.float32)
        gate=tl.load(joint+dest+H,mask,0.).to(tl.float32)
    else:
        value=v.to(tl.bfloat16).to(tl.float32)
        gate=g.to(tl.bfloat16).to(tl.float32)
        if SAVE:
            tl.store(joint+dest,value,mask)
            tl.store(joint+dest+H,gate,mask)
    if BACK:
        dr=dy.to(tl.bfloat16).to(tl.float32)
    sigmoid=1./(1.+tl.exp(-gate))
    act=(gate*sigmoid).to(tl.bfloat16).to(tl.float32)
    if BACK:
        derivative=sigmoid*(1+gate*(1-sigmoid))
        gg=(dr*value).to(tl.bfloat16).to(tl.float32)
        tl.store(output+dest,dr*act,mask)
        tl.store(output+dest+H,gg*derivative,mask)
        if P>2*H:
            pad=tl.arange(0,8)
            tl.store(output+row[:,None]*P+2*H+pad[None,:],0.,
                     (row[:,None]<rows)&(pad[None,:]<P-2*H)&(tl.program_id(1)==0))
    else:
        tl.store(output+row[:,None]*H+col[None,:],value*act,mask)


@triton_op('alphabet_v14::project_swiglu',mutates_args=())
def project_swiglu(x:Tensor,w:Tensor,h:int)->tuple[Tensor,Tensor]:
    d=x.shape[-1]
    rows=x.numel()//d
    pitch=w.shape[0]
    out=x.new_empty((*x.shape[:-1],h))
    save=keep_joint(rows,d,pitch)
    joint=x.new_empty((rows,pitch) if save else (0,))
    m,n,k,warps,stages=forward_tile(d,h)
    wrap_triton(_project)[(triton.cdiv(rows,m),triton.cdiv(h,n))](
        x,w,x,w,out,joint,rows,d,h,pitch,m,n,k,False,save,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return out,joint


@triton_op('alphabet_v14::project_swiglu_vjp',mutates_args=())
def project_vjp(dy:Tensor,w:Tensor,x:Tensor,up:Tensor,joint:Tensor)->Tensor:
    d,h=w.shape
    rows=dy.numel()//d
    pitch=up.shape[0]
    dj=x.new_empty((*x.shape[:-1],pitch))
    save=keep_joint(rows,d,pitch)
    m,n,k,warps,stages=backward_tile(d,h,save)
    wrap_triton(_project)[(triton.cdiv(rows,m),triton.cdiv(h,n))](
        x,up,dy,w,dj,joint,rows,d,h,pitch,m,n,k,True,save,
        num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return dj


@triton.jit
def _residual_projection(x,w,skip,out,rows,D:tl.constexpr,H:tl.constexpr,
                         M:tl.constexpr,N:tl.constexpr,K:tl.constexpr):
    row=(tl.num_programs(0)-1-tl.program_id(0))*M+tl.arange(0,M)
    col=tl.program_id(1)*N+tl.arange(0,N)
    dot=tl.full((M,N),0.,tl.float32)
    for start in range(0,H,K):
        k=start+tl.arange(0,K)
        a=tl.load(x+row[:,None]*H+k[None,:],(row[:,None]<rows)&(k[None,:]<H),0.)
        b=tl.load(w+col[None,:]*H+k[:,None],(k[:,None]<H)&(col[None,:]<D),0.)
        dot=tl.dot(a,b,dot)
    mask=(row[:,None]<rows)&(col[None,:]<D)
    idx=row[:,None]*D+col[None,:]
    s=tl.load(skip+idx,mask,0.).to(tl.float32)
    tl.store(out+idx,dot.to(tl.bfloat16).to(tl.float32)+s,mask)


@triton_op('alphabet_v14::residual_projection',mutates_args=())
def residual_projection(x:Tensor,w:Tensor,skip:Tensor)->Tensor:
    d,h=w.shape
    rows=skip.numel()//d
    out=torch.empty_like(skip)
    m,n,k=64,64,32
    wrap_triton(_residual_projection)[(triton.cdiv(rows,m),triton.cdiv(d,n))](
        x,w,skip,out,rows,d,h,m,n,k,num_warps=4,num_stages=2,enable_fp_fusion=False)
    return out


class SwiGLUProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,v,skip):
        d,h=v.shape
        act,joint=project_swiglu(x,w,h)
        ctx.save_for_backward(x,w,v,act,joint)
        return residual_projection(act,v,skip)

    @staticmethod
    def backward(ctx,grad):
        x,w,v,act,joint=ctx.saved_tensors
        d,h=v.shape
        g=grad.contiguous()
        dj=project_vjp(g,v,x,w,joint)
        dv=g.view(-1,d).T@act.view(-1,h)
        flat=dj.view(-1,w.shape[0])
        dw=flat.T@x.view(-1,d)
        dx=(flat@w).view_as(x)
        return dx,dw,dv,grad


def projected(x,w,v,skip):
    pad=(-w.shape[0])%8
    weight=torch.nn.functional.pad(w,(0,0,0,pad)) if pad else w
    return SwiGLUProjection.apply(x,weight.bfloat16(),v.bfloat16(),skip)


def forward_tile(d,h):
    return (64,64,64,4,2) if d%64==0 else (64,64,32,4,2)


def keep_joint(rows,d,pitch):
    # Limit recomputation to short reductions with a large activation footprint.
    return d>96 or rows*pitch*2 < 16*1024*1024


def backward_tile(d,h,save):
    if not save:
        return 32,128,32,4,2
    return 64,64,32,4,2
