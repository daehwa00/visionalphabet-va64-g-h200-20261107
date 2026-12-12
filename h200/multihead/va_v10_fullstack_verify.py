"""Check the exact common-path packing and batched weight-adjoint changes."""
import json
import torch
from architecture import polar_action,Polar
torch.manual_seed(953)
for dtype in (torch.float32,torch.bfloat16):
    drive=torch.randn(2,14,14,128,device='cuda',dtype=dtype).requires_grad_()
    gain=torch.rand(2,14,14,32,device='cuda').requires_grad_()
    values=[torch.randn_like(gain).requires_grad_() for _ in range(8)]
    frame=tuple(zip(values[::2],values[1::2]))
    a=polar_action(drive,frame,gain).to(dtype)
    b=Polar._write(drive,gain,frame)
    seed=torch.randn_like(a)/a.numel()
    ga=torch.autograd.grad(a,(drive,gain,*values),seed,retain_graph=True)
    gb=torch.autograd.grad(b,(drive,gain,*values),seed)
    errors=[(a.float()-b.float()).abs().max().item(),*((x.float()-y.float()).abs().max().item() for x,y in zip(ga,gb))]
    print(json.dumps(dict(kind='write_gain',dtype=str(dtype),errors=errors)),flush=True)
    assert max(errors)<=1e-6

for rows in (128*7*7,128*14*14):
    block=32
    source=torch.randn(4,rows,64,device='cuda',dtype=torch.bfloat16)
    grad=torch.randn(4,rows,64,device='cuda')/rows
    expected=torch.stack([torch.bmm(source[g].reshape(-1,block,64).transpose(1,2),grad[g].reshape(-1,block,64).bfloat16(),out_dtype=torch.float32).sum(0) for g in range(4)])
    actual=torch.bmm(source.reshape(-1,block,64).transpose(1,2),grad.reshape(-1,block,64).bfloat16(),out_dtype=torch.float32).reshape(4,-1,64,64).sum(1)
    error=(actual-expected).abs().max().item()
    print(json.dumps(dict(kind='grouped_weight_adjoint',rows=rows,error=error)),flush=True)
    assert error<=1e-6
