"""One reversible permutation between parameter and polynomial readout layouts."""
import torch,triton
import triton.language as tl
from torch import Tensor
from torch.library import triton_op,wrap_triton


@triton.jit
def _move(P,O,src,dst,BACK:tl.constexpr):
    if BACK:
        tl.store(P+src,tl.load(O+dst))
    else:
        tl.store(O+dst,tl.load(P+src))


@triton.jit
def _layout(A,B,X,Y,O,BACK:tl.constexpr):
    # Parameter contract: four directions and four channels of 32 poles.
    # One warp owns a single channel and direction for all poles.
    k=tl.program_id(0)
    p=tl.arange(0,32)
    out=k*32+p
    u=k//4*128+p*4+k%4
    _move(A,O,u,out,BACK)
    _move(B,O,u,out+512,BACK)
    for j in tl.static_range(4):
        src=(p*4+k%4)*16+k//4+j*4
        _move(X,O,src,out+1024+j*512,BACK)
        _move(Y,O,src,out+3072+j*512,BACK)


@triton_op("alphabet_lite::readout_pack",mutates_args=())
def pack(a:Tensor,b:Tensor,x:Tensor,y:Tensor)->Tensor:
    o=a.new_empty((40,128))
    wrap_triton(_layout)[(16,)](a,b,x,y,o,False,num_warps=1)
    return o


@triton_op("alphabet_lite::readout_unpack",mutates_args=())
def unpack(g:Tensor)->tuple[Tensor,Tensor,Tensor,Tensor]:
    shapes=((4,128),)*2+((128,4,4),)*2
    vals=tuple(g.new_empty(shape) for shape in shapes)
    wrap_triton(_layout)[(16,)](*vals,g.contiguous(),True,num_warps=1)
    return vals


def backward(ctx,g):return unpack(g)
pack.register_autograd(backward)
