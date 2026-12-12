"""Pole residual with contiguous adjoint output for the serial scan."""
import torch
class ContiguousPoleMix(torch.autograd.Function):
 @staticmethod
 def forward(ctx,paths,weight,tile,fp32_output):
  from alphabet.grouped_pole_gemm import grouped_pole_residual
  source=paths.reshape(4,-1,64);rounded=weight.bfloat16()
  ctx.save_for_backward(source,rounded);ctx.tile=tile or source.shape[1];ctx.path_shape=paths.shape
  return grouped_pole_residual(source,rounded,False,fp32_output).reshape_as(paths)
 @staticmethod
 def backward(ctx,grad):
  from alphabet.grouped_pole_gemm import grouped_pole_residual
  source,weight=ctx.saved_tensors;dy=grad.reshape_as(source);block=ctx.tile
  a=source.reshape(-1,block,64).transpose(1,2);b=dy.reshape(-1,block,64).bfloat16()
  partials=torch.bmm(a,b,out_dtype=torch.float32);dw=partials.reshape(4,-1,64,64).sum(1)
  dx=grouped_pole_residual(dy,weight.transpose(1,2),False)
  return dx.reshape(ctx.path_shape),dw,None,None
