"""Compare autocast forward and gradients with the Pass 3 CUDA kernels."""

import argparse
import ctypes
from itertools import product
import json

import torch

import v8_fused


def inputs(n, late, active, device):
    lanes = 16 if late else 3
    poles = torch.randn(lanes, 4, 3, 2, device=device) * .15
    poles[..., :2, :] *= .8 / poles[..., :2, :].norm(dim=-1, keepdim=True)
    controls = torch.tensor((*active, .23, 1.), device=device).repeat(lanes, 1)
    if late:
        source = torch.randn(2,n,n,2,2,2,device=device) * .26
        poles[...,2,0] = 1.
        poles[...,2,1] = 0.
        return source,poles,controls
    source = torch.randn(2,n,n,lanes,2,device=device) * .33
    coeff = torch.randn(lanes,62,device=device) * .1
    coeff[:,-4:] += 1.
    return source,poles,controls,coeff


def reference(library, late, args, inverse, crop, y, seed):
    source = args[0]
    batch,n,_,lanes = source.shape[:4]
    mode = 2
    fn = library.alphabet_v8_late if late else library.alphabet_v8_early
    fn.argtypes = [ctypes.c_void_p]*(9 if late else 11)+[ctypes.c_int]*(6 if late else 7)+[ctypes.c_void_p]
    fn.restype = ctypes.c_int
    front = args if late else (*args,inverse)
    stream = torch.cuda.current_stream(source.device).cuda_stream
    out = y.new_empty(y.shape,dtype=y.dtype if late else torch.float32)
    grads = tuple(torch.zeros_like(x) for x in args)
    def call(args_in, buffers, scalars):
        ptr = [a.data_ptr() if a is not None else None for a in (*args_in,*buffers)]
        assert fn(*ptr,*scalars,stream)==0

    if late:
        scalars = (batch,n,lanes,mode,True,True)
        scratch = torch.empty((4,batch,n,n,lanes,2,2),device=source.device)
        call(front,(out,None,None,None,None,None),scalars)
        call(front,(None,seed,*grads,scratch),scalars)
    else:
        scalars = (batch,n,lanes,mode,crop,True,True)
        call(front,(out,None,None,None,None,None),scalars)
        call(front,(None,seed.float(),*grads),scalars)
    return out.to(y.dtype),*grads


def verify(baseline):
    torch.manual_seed(501)
    device = torch.device("cuda:0")
    library = ctypes.CDLL(baseline)
    shapes = ((False,56,False),(False,56,True),(False,28,False),(False,28,True),
              (False,14,True),(True,14,False),(True,7,False))
    for (late,n,crop), active in product(shapes,((0.,0.),(.70,.35),(1.35,.45))):
        args = tuple(v.requires_grad_() for v in inputs(n,late,active,device))
        m = n//2 if crop else n
        inverse = .4 + torch.rand(m,m,3,4,device=device)
        y = v8_fused.late_fused(*args,2,True,True) if late else v8_fused.early_fused(*args,inverse,2,crop,True)
        seed = (torch.randn(y.shape,device=device) / y.numel()).to(y.dtype)
        candidate = (y,*torch.autograd.grad(y,args,seed))
        expected = reference(library,late,args,inverse,crop,y,seed)
        errors=[(a.float()-b.float()).abs().max().item() for a,b in zip(candidate,expected,strict=True)]
        print(json.dumps(dict(late=late,size=n,crop=crop,controls=active,errors=errors)),flush=True)
        assert errors[0]<=1e-5 and max(errors[1:])<=5e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("pass3_library")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify(args.pass3_library)
