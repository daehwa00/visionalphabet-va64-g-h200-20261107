"""Pass 10 scan with Cartesian inter-block state handoff."""
import ctypes
import os
from functools import lru_cache

import torch
from torch import Tensor, nn
from va_v10_normalized_serial import alloc, normalizer
from va_v10_serial import launch, partial_rows, storage


def coefficients(r):
    t=r.double()
    s=t.square()
    return ((1-s)/(1+s)).to(r.dtype),(2*t/(1+s)).to(r.dtype)


class CoherentCarry(nn.Module):
    def __init__(self,modes):
        super().__init__()
        self.r=nn.Parameter(torch.zeros(modes))
        self.phi=nn.Parameter(torch.linspace(-.35,.35,modes))

    def weights(self):
        return torch.stack((*coefficients(self.r),self.phi.cos(),self.phi.sin()),-1)


@lru_cache(None)
def link_kernel():
    fn=ctypes.CDLL(os.environ["ALPHABET_V10_SERIAL_LIBRARY"]).alphabet_v103_link
    fn.argtypes=[ctypes.c_void_p]*9+[ctypes.c_int]*3+[ctypes.c_void_p]
    return fn


def link(u,z,w,q,s,fields=None,direct=None,gz=None,partial=None):
    tensors=(u,z,w,q,s,fields,direct,gz,partial)
    rc=link_kernel()(*(None if v is None else v.data_ptr() for v in tensors),
                     s.numel(),q.size(3),u.dtype==torch.bfloat16,torch.cuda.current_stream(u.device).cuda_stream)
    if rc: raise RuntimeError(f"Cartesian link CUDA status {rc}")


def buffers(u,export):
    q,s=alloc(u)
    out,x,_=storage(q,True,u.dtype==torch.bfloat16,False,paired=True)
    next_state=q.new_empty(q.shape if export else (0,))
    return out,next_state,x,q,s


@torch.library.custom_op("alphabet_v103::scan",mutates_args=(),device_types="cuda")
def scan(u:Tensor,p:Tensor,c:Tensor,z:Tensor,w:Tensor,promote:bool,export:bool)->tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
    out,nxt,x,q,s=buffers(u,export)
    bf=u.dtype==torch.bfloat16
    if z.numel():
        link(u,z,w,q,s)
    else:
        rc=normalizer()(u.data_ptr(),q.data_ptr(),s.data_ptr(),s.numel(),q.size(3),bf,torch.cuda.current_stream(u.device).cuda_stream)
        if rc: raise RuntimeError(f"Normalization status {rc}")
    launch(q,p,c,s,out,x,nxt,None,None,None,None,None,None,True,bf,False,promote,paired=True,packed=True,export=export)
    return out,nxt,x,q,s


@scan.register_fake
def fake(u,p,c,z,w,promote,export):
    return buffers(u,export)


def gradients(u,p,c,z,w,q):
    gz=torch.empty_like(z)
    return torch.empty_like(u),torch.zeros_like(p),torch.zeros_like(c),gz,torch.empty_like(w)


@torch.library.custom_op("alphabet_v103::vjp",mutates_args=(),device_types="cuda")
def vjp(u:Tensor,p:Tensor,c:Tensor,z:Tensor,w:Tensor,x:Tensor,q:Tensor,s:Tensor,up:Tensor,gu:Tensor,promote:bool,export:bool)->tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
    gd,gp,gc,gz,gw=gradients(u,p,c,z,w,q)
    b,n,_,heads=q.shape[:4]
    lanes=p.shape[0]
    fields=q.new_empty((4,b,n,n,heads,4))
    partial=q.new_empty((14,4,partial_rows(b,n,lanes),lanes))
    dx=q.new_empty((4,b,n,n,lanes,2))
    compact=export
    seed=gu.contiguous() if export else None
    launch(q,p,c,s,None,x,None,up.contiguous(),gd,gp,gc,partial,dx,True,u.dtype==torch.bfloat16,False,promote,
           gep=seed,field_grad=fields,paired=True,packed=True,export=export,linked=bool(z.numel()),uniform=compact)
    if z.numel():
        parts=q.new_empty(((b*n*n+7)//8,2*heads,4))
        link(u,z,w,q,s,fields,gd,gz,parts)
        gw=parts.sum(0)
    return gd,gp,gc,gz,gw


@vjp.register_fake
def fake_vjp(u,p,c,z,w,x,q,s,up,gu,promote,export):
    return gradients(u,p,c,z,w,q)


def save(ctx,inputs,output):
    u,p,c,z,w,promote,export=inputs
    ctx.save_for_backward(u,p,c,z,w,*output[2:])
    ctx.flags=promote,export
    ctx.mark_non_differentiable(*output[2:])


def backward(ctx,up,gu,*unused):
    return (*vjp(*ctx.saved_tensors,up,gu,*ctx.flags),None,None)


scan.register_autograd(backward,setup_context=save)
