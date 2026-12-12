"""Associative affine scan dispatch and differentiable CPU reference."""
import ctypes
import os
from functools import lru_cache

import torch
from torch import Tensor


@lru_cache(maxsize=1)
def _entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V10_LIBRARY"])
    entry = library.alphabet_v10_scan
    entry.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*6 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _launch(drive,poles,controls,active,crop,*outputs):
    batch,n,_,lanes,_ = drive.shape
    dtype = {torch.float32: 0, torch.float64: 1, torch.bfloat16: 2}[drive.dtype]
    with torch.cuda.device(drive.device):
        stream = torch.cuda.current_stream(drive.device).cuda_stream
        tensors = tuple(v.contiguous() if v is not None else None for v in (drive,poles,controls,*outputs))
        pointers = [v.data_ptr() if v is not None else None for v in tensors]
        status = _entry()(*pointers,batch,n,lanes,active,crop,dtype,stream)
    if status:
        raise RuntimeError(f"Associative CUDA scan returned error {status}")


def _output(drive,crop):
    n = drive.shape[1] // 2 if crop else drive.shape[1]
    return drive.new_empty((drive.shape[0],n,n,drive.shape[-2],4,2))


@torch.library.custom_op("alphabet_v10::associative_scan", mutates_args=(), device_types="cuda")
def scan(drive: Tensor, poles: Tensor, controls: Tensor, active: bool, crop: bool) -> Tensor:
    out = _output(drive,crop)
    _launch(drive,poles,controls,active,crop,out,None,None,None,None)
    return out


@scan.register_fake
def _fake(drive,poles,controls,active,crop):
    return _output(drive,crop)


def _gradient_storage(drive,poles,controls,allocate):
    dtype = torch.float32 if drive.dtype == torch.bfloat16 else drive.dtype
    return tuple(allocate(x.shape,device=x.device,dtype=dtype) for x in (drive,poles,controls))


@torch.library.custom_op("alphabet_v10::associative_adjoint", mutates_args=(), device_types="cuda")
def _adjoint(drive: Tensor, poles: Tensor, controls: Tensor, upstream: Tensor,
             active: bool, crop: bool) -> tuple[Tensor,Tensor,Tensor]:
    grads = _gradient_storage(drive,poles,controls,torch.zeros)
    _launch(drive,poles,controls,active,crop,None,upstream,*grads)
    return grads[0].to(drive.dtype),grads[1],grads[2]


@_adjoint.register_fake
def _fake_adjoint(drive,poles,controls,upstream,active,crop):
    return tuple(torch.empty_like(x,memory_format=torch.contiguous_format) for x in (drive,poles,controls))


def _save(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:3])
    ctx.flags = inputs[3:]


def _backward(ctx,upstream):
    return (*_adjoint(*ctx.saved_tensors,upstream,*ctx.flags),None,None)


scan.register_autograd(_backward,setup_context=_save)


@lru_cache(maxsize=1)
def _early_entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V10_LIBRARY"])
    entry = library.alphabet_v10_early
    entry.argtypes = [ctypes.c_void_p]*9 + [ctypes.c_int]*6 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _early_launch(drive,poles,controls,inverse,active,crop,upstream,out,*grads):
    batch,lanes,n,_,_ = drive.shape
    dtype = 2 if drive.dtype == torch.bfloat16 else 0
    with torch.cuda.device(drive.device):
        stream=torch.cuda.current_stream(drive.device).cuda_stream
        tensors=tuple(x.contiguous() if x is not None else None
                      for x in (drive,poles,controls,inverse,upstream,out,*grads))
        ptr=[x.data_ptr() if x is not None else None for x in tensors]
        status=_early_entry()(*ptr,batch,n,lanes,active,crop,dtype,stream)
    if status:
        raise RuntimeError(f"Associative Early scan returned error {status}")


def _early_output(drive,crop):
    n=drive.shape[2]//2 if crop else drive.shape[2]
    return drive.new_empty((drive.shape[0],n,n,4,2*drive.shape[1]))


@torch.library.custom_op("alphabet_v10::early_scan",mutates_args=(),device_types="cuda")
def early_scan(drive: Tensor,poles: Tensor,controls: Tensor,inverse: Tensor,
               active: bool,crop: bool) -> Tensor:
    out=_early_output(drive,crop)
    _early_launch(drive,poles,controls,inverse,active,crop,None,out,None,None,None)
    return out


@early_scan.register_fake
def _fake_early(drive,poles,controls,inverse,active,crop):
    return _early_output(drive,crop)


@torch.library.custom_op("alphabet_v10::early_adjoint",mutates_args=(),device_types="cuda")
def _early_adjoint(drive: Tensor,poles: Tensor,controls: Tensor,inverse: Tensor,
                   upstream: Tensor,active: bool,crop: bool) -> tuple[Tensor,Tensor,Tensor]:
    grads=_gradient_storage(drive,poles,controls,torch.zeros)
    _early_launch(drive,poles,controls,inverse,active,crop,upstream,None,*grads)
    return grads[0].to(drive.dtype),grads[1],grads[2]


@_early_adjoint.register_fake
def _fake_early_adjoint(drive,poles,controls,inverse,upstream,active,crop):
    return _fake_adjoint(drive,poles,controls,upstream,active,crop)


def _save_early(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:4])
    ctx.flags=inputs[4:]


def _backward_early(ctx,upstream):
    return (*_early_adjoint(*ctx.saved_tensors,upstream,*ctx.flags),None,None,None)


early_scan.register_autograd(_backward_early,setup_context=_save_early)


def multiply(a,b):
    ar,ai = a.unbind(-1)
    br,bi = b.unbind(-1)
    return torch.stack((ar*br-ai*bi,ar*bi+ai*br),-1)


def coupling(u,controls):
    t1,t2,phi,_=controls.unbind(-1)
    v=multiply(torch.stack((phi.cos(),phi.sin()),-1),u)
    r2=v.square().sum(-1); den=r2+.01
    h=.5*r2/den*(t1-t2); m=t2+h
    scale=torch.sinc(h/torch.pi)*(t1-t2)/den
    outer=v[...,None]*v[...,None,:]
    eye=torch.eye(2,device=u.device,dtype=u.dtype)
    safe=torch.where(r2>.01,r2,1.)
    kc=torch.where(r2>.01,((t2+2*h).cos()-t2.cos())/safe,-m.sin()*scale)
    kd=torch.where(r2>.01,((t2+2*h).sin()-t2.sin())/safe,m.cos()*scale)
    C=t2.cos()[...,None,None]*eye+kc[...,None,None]*outer
    D=t2.sin()[...,None,None]*eye+kd[...,None,None]*outer
    return C,D

def matrix(u,alpha,controls,active):
    ar,ai=alpha.unbind(-1)
    base=torch.stack((ar,-ai,ai,ar),-1).unflatten(-1,(2,2))
    return coupling(u,controls)[0]@base


def serial(drive,poles,controls,active,crop):
    result = []
    for q in range(4):
        flip = tuple(axis for flag,axis in ((1,2),(2,1)) if q&flag)
        source = drive.flip(flip)
        x,y,wx,wy = poles[:,q].unbind(-2)

        def sweep(value, alpha, weight, axis):
            a = matrix(value,alpha,controls,active).unbind(axis)
            c = (coupling(value,controls)[1] @ multiply(weight,value).unsqueeze(-1)).squeeze(-1).unbind(axis)
            state = torch.zeros_like(c[0])
            steps = []
            for at,ct in zip(a,c,strict=True):
                state = (at @ state.unsqueeze(-1)).squeeze(-1) + ct
                steps.append(state)
            return torch.stack(steps,axis)

        plane = sweep(sweep(source,x,wx,2),y,wy,1)
        if crop:
            plane = plane[:,1::2,1::2]
        result.append(plane.flip(flip))
    return torch.stack(result,-2)


@lru_cache(maxsize=1)
def _late_entry():
    library = ctypes.CDLL(os.environ["ALPHABET_V10_LIBRARY"])
    entry = library.alphabet_v10_late
    entry.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def _late_launch(query, poles, controls, mode, bf16, promote, outputs):
    batch, heads, n, _, _, _ = query.shape
    with torch.cuda.device(query.device):
        stream = torch.cuda.current_stream(query.device).cuda_stream
        tensors = tuple(v.contiguous() if v is not None else None
                        for v in (query, poles, controls, *outputs))
        pointers = [v.data_ptr() if v is not None else None for v in tensors]
        status = _late_entry()(*pointers, batch, n, heads, mode, bf16, promote, stream)
    if status:
        raise RuntimeError(f"Fused Late CUDA launch returned error {status}")


def _late_output(query, bf16):
    return query.new_empty((4, query.shape[0], query.shape[2], query.shape[3], 4, query.shape[1]*2),
                           dtype=torch.bfloat16 if bf16 else torch.float32)


@torch.library.custom_op("alphabet_v10::late_fused", mutates_args=(), device_types="cuda")
def late_fused(query: Tensor, poles: Tensor, controls: Tensor,
               mode: int, bf16: bool, promote: bool) -> Tensor:
    output = _late_output(query, bf16)
    _late_launch(query, poles, controls, mode, bf16, promote, (output, None, None, None, None))
    return output


@late_fused.register_fake
def _fake_late(query, poles, controls, mode, bf16, promote):
    return _late_output(query, bf16)


@torch.library.custom_op("alphabet_v10::late_fused_adjoint", mutates_args=(), device_types="cuda")
def _late_adjoint(
    query: Tensor, poles: Tensor, controls: Tensor, upstream: Tensor, mode: int, bf16: bool, promote: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    grads = tuple(torch.zeros_like(v, memory_format=torch.contiguous_format)
                  for v in (query, poles, controls))
    _late_launch(query, poles, controls, mode, bf16, promote, (None, upstream, *grads))
    return grads


@_late_adjoint.register_fake
def _fake_late_adjoint(query, poles, controls, upstream, mode, bf16, promote):
    return tuple(torch.empty_like(v, memory_format=torch.contiguous_format) for v in (query, poles, controls))


def _save_late(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:3])
    ctx.options = inputs[3:]


def _backward_late(ctx, upstream):
    return (*_late_adjoint(*ctx.saved_tensors, upstream, *ctx.options), None, None, None)


late_fused.register_autograd(_backward_late, setup_context=_save_late)
