"""Local BF16 polar write with FP32 frame construction and analytical adjoint."""
import torch
import triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op,wrap_triton

@triton.jit
def _prod(ar,ai,br,bi):
    return ar*br-ai*bi,ai*br+ar*bi

@triton.jit
def _polar_write(u,coeff_ptr,g,out,dparam,N:tl.constexpr,BACK:tl.constexpr,B:tl.constexpr):
    h=tl.program_id(0)*B+tl.arange(0,B)
    mask=h<N
    off=h//32*128+(h%32)*2
    ar=tl.load(u+off,mask,0).to(tl.float32)
    ai=tl.load(u+off+64,mask,0).to(tl.float32)
    br=tl.load(u+off+1,mask,0).to(tl.float32)
    bi=tl.load(u+off+65,mask,0).to(tl.float32)
    f=tl.load(coeff_ptr+5*h,mask,0).to(tl.float32)
    p=tl.load(coeff_ptr+5*h+1,mask,0).to(tl.float32)
    t=tl.load(coeff_ptr+5*h+2,mask,0).to(tl.float32)
    a=tl.load(coeff_ptr+5*h+3,mask,0).to(tl.float32)
    b=tl.load(coeff_ptr+5*h+4,mask,0).to(tl.float32)
    sig=tl.sigmoid(f); gain=2*sig
    cp,sp=tl.cos(p),tl.sin(p)
    ct,st=tl.cos(t),tl.sin(t)
    ca,sa=tl.cos(a),tl.sin(a)
    cb,sb=tl.cos(b),tl.sin(b)
    a0,a1=_prod(cp,sp,ct*ca,ct*sa)
    b0,b1=_prod(cp,sp,st*cb,st*sb)
    c0,c1=_prod(cp,sp,-st*cb,st*sb)
    d0,d1=_prod(cp,sp,ct*ca,-ct*sa)
    au,av=_prod(a0,a1,ar,ai);bu,bv=_prod(b0,b1,br,bi)
    cu,cv=_prod(c0,c1,ar,ai);du,dv=_prod(d0,d1,br,bi)
    ur,ui=au+bu,av+bv;vr,vi=cu+du,cv+dv
    if BACK:
        gr=tl.load(g+off,mask,0).to(tl.float32)
        gi=tl.load(g+off+64,mask,0).to(tl.float32)
        hr=tl.load(g+off+1,mask,0).to(tl.float32)
        hi=tl.load(g+off+65,mask,0).to(tl.float32)
        tl.store(dparam+5*h,(gr*ur+gi*ui+hr*vr+hi*vi)*gain*(1-sig),mask)
        gr,gi,hr,hi=gr*gain,gi*gain,hr*gain,hi*gain
        tl.store(dparam+5*h+1,gi*ur-gr*ui+hi*vr-hr*vi,mask)
        tl.store(dparam+5*h+3,gi*au-gr*av-hi*du+hr*dv,mask)
        tl.store(dparam+5*h+4,gi*bu-gr*bv-hi*cu+hr*cv,mask)
        e0,e1=_prod(cp,sp,-st*ca,-st*sa)
        f0,f1=_prod(cp,sp,ct*cb,ct*sb)
        j0,j1=_prod(cp,sp,-ct*cb,ct*sb)
        k0,k1=_prod(cp,sp,-st*ca,st*sa)
        er,ei=_prod(e0,e1,ar,ai);fr,fi=_prod(f0,f1,br,bi)
        jr,ji=_prod(j0,j1,ar,ai);kr,ki=_prod(k0,k1,br,bi)
        tl.store(dparam+5*h+2,gr*(er+fr)+gi*(ei+fi)+hr*(jr+kr)+hi*(ji+ki),mask)
        x,y=_prod(a0,-a1,gr,gi);v,w=_prod(c0,-c1,hr,hi)
        ur,ui=x+v,y+w
        x,y=_prod(b0,-b1,gr,gi);v,w=_prod(d0,-d1,hr,hi)
        vr,vi=x+v,y+w
    else:
        ur,ui,vr,vi=ur*gain,ui*gain,vr*gain,vi*gain
    tl.store(out+off,ur,mask);tl.store(out+off+64,ui,mask)
    tl.store(out+off+1,vr,mask);tl.store(out+off+65,vi,mask)

@triton_op("alphabet_v103::polar_write",mutates_args=())
def polar_write(u:Tensor,p:Tensor)->Tensor:
    out=torch.empty_like(u)
    n=u.numel()//4
    wrap_triton(_polar_write)[(triton.cdiv(n,128),)](u,p,u,out,p,n,False,128,num_warps=4,enable_fp_fusion=False)
    return out

@triton_op("alphabet_v103::polar_write_vjp",mutates_args=())
def polar_vjp(u:Tensor,p:Tensor,g:Tensor)->tuple[Tensor,Tensor]:
    out,dp=torch.empty_like(u),torch.empty_like(p)
    n=u.numel()//4
    wrap_triton(_polar_write)[(triton.cdiv(n,128),)](u,p,g.contiguous(),out,dp,n,True,128,num_warps=4,enable_fp_fusion=False)
    return out,dp

def save(ctx,inputs,output):ctx.save_for_backward(*inputs)
def backward(ctx,g):return polar_vjp(*ctx.saved_tensors,g)
polar_write.register_autograd(backward,setup_context=save)
