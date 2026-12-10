"""Torch bindings and reference for the two-axis feedback scan."""

import ctypes
from functools import lru_cache
import os

import torch
from torch import Tensor

AXIAL_VARIANTS = ("V8.2-Axial-Static", "V8.2-Axial-Feedback")

@lru_cache(maxsize=2)
def _entry(late):
    library = ctypes.CDLL(os.environ["ALPHABET_AXIAL_LIBRARY"])
    entry = library.alphabet_axial_late if late else library.alphabet_axial_early
    entry.argtypes = ([ctypes.c_void_p] * (10 if late else 13) +
                      [ctypes.c_int] * (6 if late else 8) + [ctypes.c_void_p])
    entry.restype = ctypes.c_int
    return entry


def _launch(late, inputs, outputs, scalars):
    source = inputs[0]
    batch, n, _, heads = source.shape[:4]
    backward = outputs[1] is not None
    horizontal = source.new_empty((batch, 2, n, n, heads * (8 if late else 1), 2))
    grad_horizontal = torch.zeros_like(horizontal) if backward else None
    with torch.cuda.device(source.device):
        stream = torch.cuda.current_stream(source.device).cuda_stream
        buffers = [v.contiguous() if v is not None else None
                   for v in (*inputs, *outputs, horizontal, grad_horizontal)]
        addresses = [v.data_ptr() if v is not None else None for v in buffers]
        result = _entry(late)(*addresses,batch,n,heads,*scalars,stream)
    if result:
        raise RuntimeError(f"Axial scan returned CUDA error {result}")


def _early_shape(drive, crop, energy):
    b,n,_,lanes,_ = drive.shape
    m = n//2 if crop else n
    return (b,lanes,4) if energy else (b,m,m,lanes*2)


@torch.library.custom_op("alphabet_axial::early", mutates_args=(), device_types="cuda")
def early(drive:Tensor,poles:Tensor,controls:Tensor,coeff:Tensor,inverse:Tensor,
          mode:int,crop:bool,bf16:bool,compressed:bool=True,energy:bool=False) -> Tensor:
    shape = _early_shape(drive,crop,energy)
    out = drive.new_zeros(shape) if energy else drive.new_empty(shape)
    _launch(False,(drive,poles,controls,coeff,inverse),(out,None,None,None,None,None),
            (mode,crop,bf16,compressed,energy))
    return out


@early.register_fake
def _early_fake(drive,poles,controls,coeff,inverse,mode,crop,bf16,compressed=True,energy=False):
    return drive.new_empty(_early_shape(drive,crop,energy))


@torch.library.custom_op("alphabet_axial::early_adjoint", mutates_args=(), device_types="cuda")
def _early_adjoint(drive:Tensor,poles:Tensor,controls:Tensor,coeff:Tensor,inverse:Tensor,up:Tensor,
                  mode:int,crop:bool,bf16:bool,compressed:bool,energy:bool) -> tuple[Tensor,Tensor,Tensor,Tensor]:
    grads = tuple(torch.zeros_like(t,memory_format=torch.contiguous_format) for t in (drive,poles,controls,coeff))
    _launch(False,(drive,poles,controls,coeff,inverse),(None,up,*grads),(mode,crop,bf16,compressed,energy))
    return grads


@_early_adjoint.register_fake
def _early_adjoint_fake(drive,poles,controls,coeff,inverse,up,mode,crop,bf16,compressed,energy):
    return tuple(torch.empty_like(t,memory_format=torch.contiguous_format) for t in (drive,poles,controls,coeff))


def _save_early(ctx, inputs, output):
    ctx.save_for_backward(*inputs[:5])
    ctx.options = inputs[5:]


def _backward_early(ctx, upstream):
    return (*_early_adjoint(*ctx.saved_tensors,upstream,*ctx.options),None,None,None,None,None,None)


early.register_autograd(_backward_early,setup_context=_save_early)


@torch.library.custom_op("alphabet_axial::late", mutates_args=(), device_types="cuda")
def late(query:Tensor,poles:Tensor,controls:Tensor,mode:int,bf16:bool,promote:bool) -> Tensor:
    out=_late_fake(query,poles,controls,mode,bf16,promote)
    _launch(True,(query,poles,controls),(out,None,None,None,None),(mode,bf16,promote))
    return out


@late.register_fake
def _late_fake(query,poles,controls,mode,bf16,promote):
    return query.new_empty((4,*query.shape[:3],4,query.shape[3]*2),
                           dtype=torch.bfloat16 if bf16 else torch.float32)


@torch.library.custom_op("alphabet_axial::late_adjoint",mutates_args=(),device_types="cuda")
def _late_adjoint(query:Tensor,poles:Tensor,controls:Tensor,up:Tensor,mode:int,bf16:bool,promote:bool) -> tuple[Tensor,Tensor,Tensor]:
    grads=tuple(torch.zeros_like(t,memory_format=torch.contiguous_format) for t in (query,poles,controls))
    _launch(True,(query,poles,controls),(None,up,*grads),(mode,bf16,promote))
    return grads


@_late_adjoint.register_fake
def _late_adjoint_fake(query,poles,controls,up,mode,bf16,promote):
    return tuple(torch.empty_like(t,memory_format=torch.contiguous_format) for t in (query,poles,controls))


def _save_late(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:3])
    ctx.options=inputs[3:]


def _backward_late(ctx,upstream):
    return (*_late_adjoint(*ctx.saved_tensors,upstream,*ctx.options),None,None,None)


late.register_autograd(_backward_late,setup_context=_save_late)


def axis_poles(ax, ay, wx, wy):
    conjugate=ax.new_tensor((1,-1))
    return torch.stack(tuple(torch.stack((ax*sx,ay*sy,wx*sx,wy*sy),1)
                             for sx,sy in ((1,1),(conjugate,1),(1,conjugate),(conjugate,conjugate))),1)


def reference_states(drive,poles,controls,mode,crop=False,observe=None):
    source=torch.view_as_complex(drive.contiguous())
    axes=torch.view_as_complex(poles.contiguous())
    b,d,phi,tau=controls.unbind(-1)
    query=torch.polar(torch.ones_like(phi),phi)*source/(1+source.abs().square()).sqrt()

    def scan(values, fixed_query, decay, weight, dim, reverse, direction):
        if reverse:
            values=values.flip((dim,))
            fixed_query=fixed_query.flip((dim,))
        state=torch.zeros_like(values.select(dim,0))
        seq=[]
        for u,v in zip(values.unbind(dim),fixed_query.unbind(dim),strict=True):
            p=decay*state
            if mode:
                m=p/(p.abs().square()+tau.square()).sqrt()
                c=(v.conj()*m).real
                write=(1+b*c)*u+d*tau*c*m
                if observe is not None:
                    observe(dim, direction, m, write-u)
                u=write
            state=p+weight*u
            seq.append(state)
        result=torch.stack(seq,dim)
        return result.flip((dim,)) if reverse else result

    horizontal=[]
    for q in range(2):
        ax,_,wx,_=axes[:,q].unbind(-1)
        horizontal.append(scan(source,query,ax,wx,2,bool(q),q))
    output=[]
    for q in range(4):
        _,ay,_,wy=axes[:,q].unbind(-1)
        result=scan(horizontal[q&1],query,ay,wy,1,bool(q&2),q)
        if crop:
            n=source.shape[1]
            offset=0 if n%2==0 else 1
            y=offset if q&2 else 1
            x=offset if q&1 else 1
            result=result[:,y::2,x::2]
        output.append(result)
    return torch.view_as_real(torch.stack(output,-1))
