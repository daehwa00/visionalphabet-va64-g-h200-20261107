"""Coalesced serial schedule for the associative axial operator."""
import ctypes
import os
from functools import lru_cache
import torch
from torch import Tensor

def line_lanes(extent):
    # Match the compact float2 scan tape chosen in va_v10_serial.cu.
    return 64 if extent * 64 * 8 <= 16 * 1024 else 32


@lru_cache(None)
def entry():
    library=ctypes.CDLL(os.environ['ALPHABET_V10_SERIAL_LIBRARY'])
    function=library.alphabet_v10_serial
    function.argtypes=[ctypes.c_void_p]*17+[ctypes.c_int]*7+[ctypes.c_void_p]
    function.restype=ctypes.c_int
    config=getattr(library,'alphabet_v10_serial_config',None)
    if config is not None:
        config.argtypes=[ctypes.c_int];config.restype=ctypes.c_int
        status=config(int(os.environ.get('VA_V10_CARVEOUT','75')))
        if status:raise RuntimeError(f'Serial CUDA configuration returned {status}')
    return function

def partial_rows(batch, extent, lanes, crop=False):
    lines = batch * extent
    return lines // 4 if lanes % 32 == 0 and lines % 4 == 0 and (not crop or extent % 2 == 0) else lines


def storage(u,late,bf16,crop,cache_y=False,paired=False,packed=False):
    b,n=u.shape[:2]; lanes=(u.shape[3]//4 if packed else u.shape[3])*8 if late else u.shape[-1]//2
    x=torch.empty((2 if paired else 4,b,n,n,lanes,2),device=u.device,dtype=torch.float32)
    y=torch.empty((0,) if late and n<=14 and not cache_y else (4,b,n,n//2 if crop else n,lanes,2),device=u.device,dtype=torch.float32)
    if late:
        out=torch.empty((4,b,n,n,4,lanes//4),device=u.device,dtype=torch.bfloat16 if bf16 else torch.float32)
    else:
        m=n//2 if crop else n
        out=u.new_empty((b,m,m,4,lanes*2))
    return out,x,y

def launch(u,p,c,inv,out,x,y,up,gd,gp,gc,partial,dx,late,bf16,crop,promote,ep=None,gep=None,epartial=None,field_grad=None,paired=False,packed=False,export=False,linked=False):
    ptr=[v.data_ptr() if v is not None else None for v in (u,p,c,inv,out,x,y,up,gd,gp,gc,partial,dx,ep,gep,epartial,field_grad)]
    status=entry()(*ptr,u.shape[0],u.shape[1],p.shape[0],int(late)+2*int(packed)+4*int(export)+8*int(linked),bf16,int(crop)+2*int(paired),promote,torch.cuda.current_stream(u.device).cuda_stream)
    if status:raise RuntimeError(f'Serial CUDA launch returned {status}')

@torch.library.custom_op('alphabet_v10::serial_axes',mutates_args=(),device_types='cuda')
def serial_axes(u:Tensor,p:Tensor,c:Tensor,inv:Tensor,late:bool,bf16:bool,crop:bool,promote:bool,cache_y:bool,global_late:bool,paired:bool,packed:bool)->tuple[Tensor,Tensor,Tensor]:
    out,x,y=storage(u,late,bf16,crop,cache_y,paired,packed)
    launch(u,p,c,inv,out,x,y,None,None,None,None,None,None,late,bf16,crop,promote,paired=paired,packed=packed)
    return out,x,y

@serial_axes.register_fake
def fake(u,p,c,inv,late,bf16,crop,promote,cache_y,global_late,paired,packed):return storage(u,late,bf16,crop,cache_y,paired,packed)

@torch.library.custom_op('alphabet_v10::serial_adjoint',mutates_args=(),device_types='cuda')
def adjoint(u:Tensor,p:Tensor,c:Tensor,inv:Tensor,x:Tensor,y:Tensor,up:Tensor,late:bool,bf16:bool,crop:bool,promote:bool,cache_y:bool,global_late:bool,paired:bool,packed:bool)->tuple[Tensor,Tensor,Tensor]:
    query_reduce=late
    gd=torch.empty_like(u);gp=torch.zeros_like(p);gc=torch.zeros_like(c)
    partial=torch.empty((14,4,partial_rows(u.shape[0], u.shape[1], p.shape[0],crop),p.shape[0]),device=u.device,dtype=torch.float32)
    dx=torch.empty((4,*x.shape[1:]),device=u.device,dtype=torch.float32)
    fields=torch.empty((4,*u.shape[:3],p.shape[0]//8,4),device=u.device,dtype=torch.float32) if query_reduce else None
    launch(u,p,c,inv,None,x,y,up.contiguous(),gd,gp,gc,partial,dx,late,bf16,crop,promote,field_grad=fields,paired=paired,packed=packed)
    return gd.to(u.dtype),gp,gc

@adjoint.register_fake
def fake_adjoint(u,p,c,inv,x,y,up,late,bf16,crop,promote,cache_y,global_late,paired,packed):return torch.empty_like(u),torch.empty_like(p),torch.empty_like(c)

def setup(ctx,inputs,output):
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:4],*output[1:]);ctx.flags=inputs[4:]
    ctx.mark_non_differentiable(*output[1:])

def backward(ctx,up,*unused):return (*adjoint(*ctx.saved_tensors,up,*ctx.flags),None,None,None,None,None,None,None,None,None)
serial_axes.register_autograd(backward,setup_context=setup)

def bounded_batch(u,p,apply,dim=1):
    # Bound all four-direction, two-component offsets before the native ABI.
    limit = (2**31-1) // (8 * u.shape[1]**2 * p.shape[0])
    if u.shape[0] <= limit:
        return apply(u)
    return torch.cat([apply(chunk) for chunk in u.split(limit)], dim=dim)


def early(u,p,c,inv,crop,paired=False):
    return bounded_batch(u,p,lambda u: serial_axes(u.contiguous(),p,c,inv.contiguous(),False,u.dtype==torch.bfloat16,crop,False,False,False,paired,False)[0],dim=0)
def late(u,p,c,bf16,promote,paired=False):
    return bounded_batch(u,p,lambda u: serial_axes(u.contiguous(),p,c,p.new_empty(0),True,bf16,False,promote,False,True,paired,False)[0])

# A new operator namespace keeps cached graphs for the old dense tape
# from imposing their shape assertions on the compact replay layout.
def fused_storage(u,crop,paired=False):
    b,n,_,width=u.shape
    lanes=width//2
    x=u.new_empty((2 if paired else 4,b,n,n,lanes,2),dtype=torch.float32)
    # The vertical readout saves only selected rows on a crop. Dense
    # checkpointed lines reserve half a tape for rounded readout inputs
    # and another quarter for the full-precision segment boundaries.
    native=u.dtype==torch.bfloat16 and n%2==0 and lanes==line_lanes(n)
    rows=n//2 if native and crop else n
    planes=3 if native and paired and not crop and n%4==0 else 4
    y=u.new_empty((planes,b,rows,n//2 if crop else n,lanes,2),dtype=torch.float32)
    m=u.shape[1]//2 if crop else u.shape[1]
    out=u.new_empty((u.shape[0],m,m,u.shape[-1]),dtype=torch.float32 if crop else u.dtype)
    return out,x,y

@torch.library.custom_op('alphabet_v16::serial_early_collapse',mutates_args=(),device_types='cuda')
def early_collapse(u:Tensor,p:Tensor,c:Tensor,inv:Tensor,ep:Tensor,crop:bool,paired:bool)->tuple[Tensor,Tensor,Tensor]:
    if ep.shape != (p.shape[0], 50) or not ep.is_contiguous():
        raise ValueError("Expected 50 contiguous VA-Lite coefficients per lane")
    out,x,y=fused_storage(u,crop,paired)
    launch(u,p,c,inv,out,x,y,None,None,None,None,None,None,False,u.dtype==torch.bfloat16,crop,False,ep,paired=paired)
    return out,x,y

@early_collapse.register_fake
def fake_collapse(u,p,c,inv,ep,crop,paired):return fused_storage(u,crop,paired)

@torch.library.custom_op('alphabet_v16::serial_early_collapse_adjoint',mutates_args=(),device_types='cuda')
def collapse_adjoint(u:Tensor,p:Tensor,c:Tensor,inv:Tensor,ep:Tensor,x:Tensor,y:Tensor,up:Tensor,crop:bool,paired:bool)->tuple[Tensor,Tensor,Tensor,Tensor]:
    gd=torch.empty_like(u);gp=torch.zeros_like(p);gc=torch.zeros_like(c);ge=torch.empty_like(ep)
    b,n=u.shape[:2];m=n//2 if crop else n;lanes=p.shape[0]
    partial=torch.empty((14,4,partial_rows(b, n, lanes,crop),lanes),device=u.device,dtype=torch.float32)
    # A folded vertical scan hands off only two streams to the horizontal scan.
    folded=(paired and u.dtype==torch.bfloat16 and n>=28 and n%2==0 and lanes==line_lanes(n)
            and (b*n)%(8 if crop else 4)==0)
    dx=torch.empty((2 if folded else 4,*x.shape[1:]),device=u.device,dtype=torch.float32)
    eg=torch.empty((50,b,m,lanes),device=u.device,dtype=torch.float32)
    fields=u.new_empty((b,m,m,4,lanes*2))
    launch(u,p,c,inv,None,x,y,up.contiguous(),gd,gp,gc,partial,dx,False,u.dtype==torch.bfloat16,crop,False,ep,ge,eg,fields,paired=paired)
    return gd.to(u.dtype),gp,gc,ge

@collapse_adjoint.register_fake
def fake_collapse_adjoint(u,p,c,inv,ep,x,y,up,crop,paired):return torch.empty_like(u),torch.empty_like(p),torch.empty_like(c),torch.empty_like(ep)

def collapse_setup(ctx,inputs,output):
    # Saved replay tapes have no differentiable output slots.
    ctx.set_materialize_grads(False)
    ctx.save_for_backward(*inputs[:5],*output[1:]);ctx.crop=inputs[5];ctx.paired=inputs[6];ctx.mark_non_differentiable(*output[1:])

def collapse_backward(ctx,up,*unused):
    gd,gp,gc,ge=collapse_adjoint(*ctx.saved_tensors,up,ctx.crop,ctx.paired)
    return gd,gp,gc,None,ge,None,None
early_collapse.register_autograd(collapse_backward,setup_context=collapse_setup)

def fused_early(u,p,c,inv,ep,crop,paired=False):
    return bounded_batch(u,p,lambda u: early_collapse(u.contiguous(),p,c,inv.contiguous(),ep,crop,paired)[0],dim=0)
