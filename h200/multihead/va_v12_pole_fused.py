"""Joint pole input and weight adjoints with shared BF16 operand loads."""
import torch,triton
import triton.language as tl
from torch import Tensor
from va_v12_pole_grad import weight_reduce

@triton.jit
def joint_partial(X,D,W,Y,P,ROWS:tl.constexpr,SPLIT:tl.constexpr,TILES:tl.constexpr,BLOCK:tl.constexpr=32):
 # Visit all four paths of a row tile together, from the producer tail.
 part=TILES-1-tl.program_id(1);group=3-tl.program_id(0);channel=tl.arange(0,64);k=tl.arange(0,BLOCK)
 if 4*ROWS*64 >= 2**31:
  group=group.to(tl.int64)
  part=part.to(tl.int64)
 matrix=tl.load(W+group*4096+channel[None,:]*64+channel[:,None])
 accum=tl.full((64,64),0,tl.float32)
 for start in range(SPLIT//BLOCK):
  row=part*SPLIT+start*BLOCK+k
  source=tl.load(X+group*ROWS*64+row[None,:]*64+channel[:,None],row[None,:]<ROWS,0).to(tl.bfloat16)
  grad=tl.load(D+group*ROWS*64+row[:,None]*64+channel[None,:],row[:,None]<ROWS,0)
  rounded=grad.to(tl.bfloat16)
  accum=tl.dot(source,rounded,accum)
  value=tl.dot(rounded,matrix,out_dtype=tl.float32)+grad.to(tl.float32)
  tl.store(Y+group*ROWS*64+row[:,None]*64+channel[None,:],value,row[:,None]<ROWS)
 at=(group*TILES+part)*4096+channel[:,None]*64+channel[None,:]
 tl.store(P+at,accum)

@torch.library.custom_op('alphabet_v12::pole_joint_adjoint_contiguous',mutates_args=(),device_types='cuda')
def joint_grad(x:Tensor,dy:Tensor,weight:Tensor)->tuple[Tensor,Tensor]:
 x=x.contiguous();dy=dy.contiguous();weight=weight.contiguous();rows=x.shape[1]
 from alphabet.va_tile_selection import choose
 sms=torch.cuda.get_device_properties(x.device).multi_processor_count
 # Keep at least one wave of four-group work where possible. Bound
 # workspace by rejecting splits far below the useful occupancy range.
 plans=[s for s in (2048,1024,512,256) if 4*triton.cdiv(rows,s)>=sms]
 plans=(plans or [256])[:2]
 block,warps=(64,4) if rows<131072 else (128,8)
 dx=torch.empty_like(x,dtype=torch.bfloat16);dw=torch.empty((4,64,64),device=x.device,dtype=torch.float32)
 def launch(split):
  tiles=triton.cdiv(rows,split)
  partial=torch.empty((4,tiles,64,64),device=x.device,dtype=torch.float32)
  joint_partial[(4,tiles)](x,dy,weight,dx,partial,rows,split,tiles,block,num_warps=warps,num_stages=2)
  weight_reduce[(64,4)](partial,dw,tiles,min(256,triton.next_power_of_2(tiles)),num_warps=4)
 launch(choose("pole_joint",(x,dy,weight),plans,launch))
 return dx,dw

@joint_grad.register_fake
def fake(x,dy,weight):
 return torch.empty(x.shape,device=x.device,dtype=torch.bfloat16),torch.empty((4,64,64),device=weight.device,dtype=torch.float32)
