"""AdamW with unchanged FP32 states and hoisted double-precision bias corrections."""
import ctypes,os
from functools import lru_cache
import torch

@lru_cache(None)
def library():
 lib=ctypes.CDLL(os.environ['ALPHABET_V12_OPT_LIBRARY'])
 fn=lib.alphabet_v12_adamw
 fn.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p]+[ctypes.c_double]*4+[ctypes.c_void_p,ctypes.c_void_p]
 fn.restype=ctypes.c_int
 return lib

class HoistedAdamW(torch.optim.AdamW):
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs);self._factor_workspace={}

 def load_state_dict(self,state_dict):
  result=super().load_state_dict(state_dict)
  self._factor_workspace.clear()
  return result

 @torch.no_grad()
 def step(self,closure=None):
  if closure is not None or getattr(self,'grad_scale',None) is not None or getattr(self,'found_inf',None) is not None:
   return super().step(closure)
  for group in self.param_groups:
   if group.get('amsgrad') or group.get('maximize') or group.get('differentiable') or not isinstance(group['lr'],torch.Tensor):return super().step()
   if group['lr'].dtype!=torch.float32 or group['lr'].numel()!=1:return super().step()
   for p in group['params']:
    if p.grad is None:continue
    if p.device.type!='cuda' or p.device!=group['lr'].device or p.dtype!=torch.float32 or p.grad.dtype!=torch.float32 or p.grad.is_sparse or not p.numel() or not torch._prims_common.is_non_overlapping_and_dense(p):return super().step()
    state=self.state[p]
    if 'step' in state and (state['step'].device!=p.device or state['step'].dtype!=torch.float32 or any(state[k].stride()!=p.stride() or state[k].dtype!=torch.float32 or state[k].device!=p.device for k in ('exp_avg','exp_avg_sq'))):return super().step()
  for group in self.param_groups:
   selected=[p for p in group['params'] if p.grad is not None]
   if not selected:continue
   device=selected[0].device
   if device not in self._factor_workspace:
    capacity=getattr(library(),'alphabet_v12_adamw_capacity',None)
    if capacity is not None:capacity.argtypes=[];capacity.restype=ctypes.c_int
    count=capacity() if capacity else 32
    workspace=next((self.state[p]['factor_workspace'] for p in selected if 'factor_workspace' in self.state[p]),None)
    if workspace is None or workspace.numel()<count*4:workspace=torch.empty(count,4,device=device,dtype=torch.float32)
    self.state[selected[0]]['factor_workspace']=workspace
    self._factor_workspace[device]=workspace
   pointers=[];sizes=[];temporary=[]
   for p in selected:
    state=self.state[p]
    if 'step' not in state:
     state['step']=torch.zeros((),device=device,dtype=torch.float32)
     state['exp_avg']=torch.zeros_like(p,memory_format=torch.preserve_format)
     state['exp_avg_sq']=torch.zeros_like(p,memory_format=torch.preserve_format)
    grad=p.grad
    if grad.stride()!=p.stride():
     grad=torch.empty_strided(p.shape,p.stride(),device=device,dtype=p.dtype);grad.copy_(p.grad);temporary.append(grad)
    pointers.extend(t.data_ptr() for t in (p,grad,state['exp_avg'],state['exp_avg_sq'],state['step']));sizes.append(p.numel())
   ptr=(ctypes.c_size_t*len(pointers))(*pointers);shape=(ctypes.c_int64*len(sizes))(*sizes)
   rc=library().alphabet_v12_adamw(ptr,shape,len(selected),group['lr'].data_ptr(),*group['betas'],group['weight_decay'],group['eps'],self._factor_workspace[device].data_ptr(),torch.cuda.current_stream(device).cuda_stream)
   if rc:raise RuntimeError(f'AdamW CUDA returned {rc}')
  return None
