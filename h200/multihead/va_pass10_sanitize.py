"""Exercise native recurrence and polynomial readout with trained channel widths."""
import torch
from va_v10_normalized_serial import late_raw
from va_v10_serial import fused_early
from v8_backbone import _axis_poles
from alphabet.bdg_nambu_readout_fast import readout
from va_v12_fast_pole import FastPoleMix


def exercise(n):
    lanes = 256
    device = "cuda"
    values = torch.randn(lanes, 4, 2, device=device) * .2
    poles = _axis_poles(*values.unbind(-2)).requires_grad_()
    controls = torch.tensor([.7, .35, .19, .1], device=device).repeat(lanes, 1).requires_grad_()
    x = torch.randn(4, n, n, 128, device=device, dtype=torch.bfloat16).requires_grad_()
    paths = late_raw(x, poles, controls, True, paired=True)
    weight = torch.randn(4,64,64,device=device).mul_(.02).requires_grad_()
    mixed = FastPoleMix.apply(paths, weight, 0, False)
    obs = torch.randn(60, 128, device=device).mul_(.04).requires_grad_()
    readout(mixed, obs, 1e-6, False, True, "polynomial_native").sum().backward()
    assert all(t.grad.isfinite().all() for t in (x,poles,controls,weight,obs))


if __name__ == "__main__":
    torch.manual_seed(701)
    for extent in (7, 14):
        exercise(extent)
    for n, crop in ((14,False), (14,True), (28,True), (28,False), (56,True), (56,False)):
        lanes = 32 if n==56 else 64
        x = torch.randn(4,n,n,2*lanes, device="cuda",dtype=torch.bfloat16).requires_grad_()
        z = torch.randn(lanes,4,2,device="cuda") * .2
        poles = _axis_poles(*z.unbind(-2)).requires_grad_()
        c = torch.tensor([.7,.35,.19,.1],device="cuda").repeat(lanes,1).requires_grad_()
        m = n // 2 if crop else n
        inv = torch.ones(m,m,lanes,4,device="cuda")
        ep = torch.randn(lanes,62,device="cuda").mul_(.04).requires_grad_()
        fused_early(x,poles,c,inv,ep,crop,paired=True).float().mean().backward()
        assert all(t.grad.isfinite().all() for t in (x,poles,c,ep))
    field = torch.rand(4,8193,4,64,device="cuda",dtype=torch.bfloat16).requires_grad_()
    weights = torch.rand(60,128,device="cuda").mul_(.02).requires_grad_()
    readout(field,weights,1e-6,False,True,"polynomial_native").mean().backward()
    assert weights.grad.isfinite().all()
    # Exercise the actual joint schedule, including its split-K reduction.
    from va_v12_pole_fused import joint_grad
    x = torch.rand(4,25088,64,device="cuda",dtype=torch.bfloat16)
    upstream = torch.rand_like(x)
    w = torch.rand(4,64,64,device="cuda",dtype=torch.bfloat16)
    dx,dw = joint_grad(x,upstream,w)
    assert dx.isfinite().all() and dw.isfinite().all()
    torch.cuda.synchronize()
