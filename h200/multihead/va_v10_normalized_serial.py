"""Cache normalized drive and fuse its adjoint with the directional reduction."""
import ctypes,os
from functools import lru_cache
import torch
from torch import Tensor
from va_v10_serial import storage,launch,partial_rows,bounded_batch
@lru_cache(None)
def normalizer():
 f=ctypes.CDLL(os.environ['ALPHABET_V10_SERIAL_LIBRARY']).alphabet_v10_normalize
 f.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*3+[ctypes.c_void_p];f.restype=ctypes.c_int
 return f
def alloc(u):
 b,n=u.shape[:2];heads=u.shape[-1]//4
 return torch.empty((b,n,n,heads,2,2),device=u.device),torch.empty((b,n,n,heads),device=u.device)
@torch.library.custom_op('alphabet_v10::normalized_replay',mutates_args=(),device_types='cuda')
def forward(u:Tensor,p:Tensor,c:Tensor,promote:bool,paired:bool)->tuple[Tensor,Tensor,Tensor,Tensor,Tensor]:
 q,scale=alloc(u);bf16=u.dtype==torch.bfloat16
 status=normalizer()(u.data_ptr(),q.data_ptr(),scale.data_ptr(),scale.numel(),q.shape[3],bf16,torch.cuda.current_stream().cuda_stream)
 if status:raise RuntimeError(f'Normalization returned {status}')
 out,x,y=storage(q,True,bf16,False,False,paired)
 launch(q,p,c,scale,out,x,y,None,None,None,None,None,None,True,bf16,False,promote,paired=paired,packed=True)
 return out,x,y,q,scale
@forward.register_fake
def fake(u,p,c,promote,paired):
 q,scale=alloc(u);out,x,y=storage(q,True,u.dtype==torch.bfloat16,False,False,paired)
 return out,x,y,q,scale
@torch.library.custom_op('alphabet_v10::normalized_replay_adjoint',mutates_args=(),device_types='cuda')
def adjoint(p:Tensor,c:Tensor,x:Tensor,y:Tensor,q:Tensor,scale:Tensor,up:Tensor,bf16:bool,promote:bool,paired:bool)->tuple[Tensor,Tensor,Tensor]:
 b,n=q.shape[:2];heads=q.shape[3];lanes=p.shape[0]
 gd=torch.empty((b,n,n,heads*4),device=q.device,dtype=torch.bfloat16 if bf16 else torch.float32)
 gp=torch.zeros_like(p);gc=torch.zeros_like(c)
 partial=torch.empty((14,4,partial_rows(b, n, lanes),lanes),device=q.device)
 folded=paired and promote and bf16 and lanes==256 and n<=14 and (b*n)%4==0
 dx=torch.empty((2 if folded else 4,b,n,n,lanes,2),device=q.device)
 fields=torch.empty((2 if folded and n%2==0 else 4,b,n,n,heads,4),device=q.device)
 launch(q,p,c,scale,None,x,y,up.contiguous(),gd,gp,gc,partial,dx,True,bf16,False,promote,field_grad=fields,paired=paired,packed=True)
 return gd,gp,gc
@adjoint.register_fake
def fake_adjoint(p,c,x,y,q,scale,up,bf16,promote,paired):
 return torch.empty((*q.shape[:3],q.shape[3]*4),device=q.device,dtype=torch.bfloat16 if bf16 else torch.float32),torch.empty_like(p),torch.empty_like(c)
def setup(ctx,inputs,output):
 ctx.set_materialize_grads(False)
 u,p,c,promote,paired=inputs;ctx.save_for_backward(p,c,*output[1:]);ctx.flags=(u.dtype==torch.bfloat16,promote,paired);ctx.mark_non_differentiable(*output[1:])
def backward(ctx,up,*unused):return (*adjoint(*ctx.saved_tensors,up,*ctx.flags),None,None)
forward.register_autograd(backward,setup_context=setup)
def late_raw(u,p,c,promote,paired=False):
 return bounded_batch(u,p,lambda u: forward(u.contiguous(),p,c,promote,paired)[0])
