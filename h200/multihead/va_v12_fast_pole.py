from va_v12_pole_mixer import ContiguousPoleMix
from va_v12_pole_grad import weight_grad
class FastPoleMix(ContiguousPoleMix):
 @staticmethod
 def backward(ctx,grad):
  from alphabet.grouped_pole_gemm import grouped_pole_residual
  source,weight=ctx.saved_tensors;dy=grad.reshape_as(source)
  if source.shape[1] in (25088,100352) or source.shape[1]>=131072:
   from va_v12_pole_fused import joint_grad
   dx,dw=joint_grad(source,dy,weight)
  else:
   dw=weight_grad(source,dy)
   dx=grouped_pole_residual(dy,weight.transpose(1,2),False)
  return dx.reshape(ctx.path_shape),dw,None,None
