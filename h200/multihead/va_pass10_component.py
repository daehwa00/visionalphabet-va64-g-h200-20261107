"""Compare the packed polynomial contraction with the float64 implementation."""
import json, os, torch
from alphabet.bdg_nambu_readout import _pack, _reference
from alphabet.bdg_nambu_readout_fast import readout

def test(pixels, dtype):
    torch.manual_seed(925)
    sizes=[(32,4,4)]*2+[(4,128)]*2+[(128,4,4)]*2+[(4,128)]*3
    source=(torch.randn(4,pixels,4,64,device="cuda",dtype=dtype)*.1).requires_grad_()
    params=[(torch.randn(shape,device="cuda")*.05).requires_grad_() for shape in sizes]
    refsrc=source.detach().double().requires_grad_()
    refparams=[p.detach().double().requires_grad_() for p in params]
    native = dtype == torch.bfloat16 and os.getenv("VA_PASS10_NATIVE")=="1"
    mode = "polynomial_native" if native else "polynomial"
    actual=readout(source,_pack(params[:2], params[2:6], (), params[6:],False),1e-6,False,True,mode)
    packed=refsrc.movedim(0,-1).reshape(pixels,4,256)
    expected=_reference(packed,refparams[:2],refparams[2:6],(),refparams[6:],1e-6,False,"polynomial")
    seed=torch.randn_like(actual)/actual.numel()
    ga=torch.autograd.grad(actual,[source,*params],seed)
    gb=torch.autograd.grad(expected,[refsrc,*refparams],seed.double())
    f=(actual.double()-expected).abs().max().item()
    g=max((a.double()-b).abs().max().item() for a,b in zip(ga,gb,strict=True))
    print(json.dumps(dict(pixels=pixels,dtype=str(dtype),forward=f,adjoint=g)))
    assert f < (1e-4 if native else 1e-6) and g < 1e-6

for pixels in (49,196,8193):
    for dtype in (torch.float32,torch.bfloat16): test(pixels,dtype)
