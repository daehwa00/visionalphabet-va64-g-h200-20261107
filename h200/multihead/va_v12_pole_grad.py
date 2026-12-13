"""Split-K pole weight adjoint with FP32 partials and BF16 operands."""
import torch,triton
import triton.language as tl
from torch import Tensor
@triton.jit
def weight_partial(X,D,P,ROWS:tl.constexpr,SPLIT:tl.constexpr,TILES:tl.constexpr):
 part=tl.program_id(0);group=tl.program_id(1);channel=tl.arange(0,64);k=tl.arange(0,32)
 accum=tl.full((64,64),0,tl.float32)
 for start in range(SPLIT//32):
  row=part*SPLIT+start*32+k
  a=tl.load(X+group*ROWS*64+row[None,:]*64+channel[:,None],row[None,:]<ROWS,0).to(tl.bfloat16)
  b=tl.load(D+group*ROWS*64+row[:,None]*64+channel[None,:],row[:,None]<ROWS,0).to(tl.bfloat16)
  accum=tl.dot(a,b,accum)
 at=(group*TILES+part)*4096+channel[:,None]*64+channel[None,:]
 tl.store(P+at,accum)
@triton.jit
def weight_reduce(P,W,TILES:tl.constexpr,BLOCK:tl.constexpr):
 group=tl.program_id(1);column=tl.program_id(0)*64+tl.arange(0,64);part=tl.arange(0,BLOCK)
 # Keep the tile reduction bounded as the batch grows.
 value=tl.full((BLOCK,64),0.,tl.float32)
 for start in range(0,TILES,BLOCK):
  idx=part+start
  value+=tl.load(P+(group*TILES+idx[:,None])*4096+column[None,:],idx[:,None]<TILES,0)
 tl.store(W+group*4096+column,tl.sum(value,axis=0))
@torch.library.custom_op('alphabet_v12::pole_weight_adjoint',mutates_args=(),device_types='cuda')
def weight_grad(x:Tensor,dy:Tensor)->Tensor:
 x=x.contiguous();dy=dy.contiguous();rows=x.shape[1]
 split=2048 if rows>=131072 else 512 if rows>=32768 else 128
 tiles=triton.cdiv(rows,split);partial=torch.empty((4,tiles,64,64),device=x.device,dtype=torch.float32);out=torch.empty((4,64,64),device=x.device,dtype=torch.float32)
 weight_partial[(tiles,4)](x,dy,partial,rows,split,tiles,num_warps=4,num_stages=2)
 weight_reduce[(64,4)](partial,out,tiles,min(256,triton.next_power_of_2(tiles)),num_warps=4)
 return out
@weight_grad.register_fake
def fake(x,dy):return torch.empty((4,64,64),device=x.device,dtype=torch.float32)
