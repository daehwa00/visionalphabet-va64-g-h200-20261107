"""Compare the fused wavefront epilogues with independent FP64 observation VJPs."""
import argparse
import json
import math

import torch

from v8_fused import early_fused, late_fused
from v8_wavefront import wavefront


def make_poles(n, lanes, radius, device):
    poles = torch.randn(lanes, 4, 3, 2, device=device) * .15
    poles[..., :2, :] *= radius / poles[..., :2, :].norm(dim=-1, keepdim=True)
    controls = torch.tensor([.35, .15, .23, 1.], device=device).repeat(lanes, 1)
    return poles, controls


def early_reference(drive, poles, control, coeff, inverse, mode, crop):
    raw = wavefront(drive, poles, control, mode, crop)
    value = torch.view_as_complex(raw) * inverse
    a, anti, vac, squeeze, matrix, scale = coeff.split((8, 8, 2, 8, 32, 4), -1)
    a, anti, squeeze, matrix = (torch.view_as_complex(t.reshape(*t.shape[:-1], -1, 2).contiguous())
                                for t in (a, anti, squeeze, matrix))
    vac = torch.view_as_complex(vac.contiguous())
    z = scale * value + squeeze * value.conj()
    quadratic = (z.conj() * torch.einsum("mqr,bhwmr->bhwmq", matrix.unflatten(-1, (4, 4)), z)).sum(-1)
    inv = (z.abs().square().mean(-1) + 1e-6).rsqrt()
    result = (a.conj() * value + anti.conj() * value.conj()).sum(-1) + vac + quadratic * inv
    return torch.cat((result.real, result.imag), -1)


def early(n, mode, crop, device):
    lanes = 2
    u = torch.randn(1,n,n,lanes,2, device=device) * .33
    p, c = make_poles(n,lanes,.75,device)
    if mode == 3:
        c[:, 2].zero_()
    w = torch.randn(lanes,62,device=device) * .1
    w[:, -4:] += 1
    m = n//2 if crop else n
    inv = .4 + torch.rand(m,m,lanes,4,device=device)
    inputs = tuple(v.requires_grad_() for v in (u,p,c,w))
    ref_inputs = tuple(v.detach().double().requires_grad_() for v in inputs)
    y = early_fused(*inputs,inv,mode,crop,False)
    target = early_reference(*ref_inputs,inv.double(),min(mode, 2),crop)
    seed = torch.randn_like(y) / y.numel()
    full = early_fused(*inputs,inv,mode,crop,False,False)
    fp32 = torch.autograd.grad(full,inputs,seed)
    adjoint = torch.autograd.grad(y, inputs, seed)
    compression_delta = max((a - b).abs().max().item() for a,b in zip(fp32,adjoint))
    expected = torch.autograd.grad(target, ref_inputs, seed.double())
    if mode == 3:
        expected[2][:, 2].zero_()
        assert not fp32[2][:, 2].count_nonzero() and not adjoint[2][:, 2].count_nonzero()
    errors = [(v.double() - r).abs().max().item() for v, r in zip((y,*adjoint),(target,*expected))]
    exact = max((a.double()-b).abs().max().item() for a,b in zip(fp32,expected))
    print(json.dumps(dict(kind="early",n=n,crop=crop,mode=mode,forward=errors[0],
                          adjoint=errors[1:], compression=n>=28, compression_delta=compression_delta, fp32_adjoint=exact)), flush=True)
    assert errors[0] <= 1e-5 and exact <= 1e-5 and compression_delta <= 5e-4


def late_reference(query, poles, controls, mode):
    qa, qb = torch.view_as_complex(query.contiguous()).unbind(-1)
    x = torch.stack((qa.conj(),qb.conj(),qa,qa.abs().square(),qa*qb.conj(),
                     qb,qa.conj()*qb,qb.abs().square()), -1) * .5
    lanes = qa.shape[-1] * 8
    raw = wavefront(torch.view_as_real(x.flatten(-2)), poles, controls, mode, False)
    fields = torch.view_as_complex(raw).unflatten(3, (-1,8)).transpose(-1,-2)
    matrix = torch.cat((torch.zeros_like(fields[...,:1]),fields), -1).unflatten(-1,(3,3))
    v = torch.stack((torch.ones_like(qa),qa,qb), -1) / math.sqrt(2)
    observed = 2 * (matrix @ v[..., None, :, None]).squeeze(-1) - (v.abs().square().sum(-1,True)*v)[...,None,:]
    observed = torch.cat((observed,fields[...,4:5]),-1).permute(5,0,1,2,4,3)[..., [0,2,1,3], :]
    return torch.cat((observed.real,observed.imag),-1)


def late(n, mode, device):
    heads = 2
    query = torch.randn(1,n,n,heads,2,2,device=device) * .26
    p,c = make_poles(n,heads*8,.75,device)
    if mode == 3:
        c[:, 2].zero_()
    p[...,2,0].fill_(1)
    p[...,2,1].zero_()
    inputs = tuple(v.requires_grad_() for v in (query,p,c))
    ref_inputs = tuple(v.detach().double().requires_grad_() for v in inputs)
    y = late_fused(*inputs,mode,False,False)
    target = late_reference(*ref_inputs,min(mode, 2))
    seed = torch.randn_like(y) / y.numel()
    adjoint = torch.autograd.grad(y,inputs,seed)
    expected = torch.autograd.grad(target,ref_inputs,seed.double())
    if mode == 3:
        expected[2][:, 2].zero_()
        assert not adjoint[2][:, 2].count_nonzero()
    errors = [(v.double()-r).abs().max().item() for v,r in zip((y,*adjoint),(target,*expected))]
    print(json.dumps(dict(kind="late",n=n,mode=mode,forward=errors[0],adjoint=errors[1:])), flush=True)
    assert max(errors) <= 1e-5


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--zero-phase", action="store_true")
    options = parser.parse_args()
    torch.manual_seed(501)
    device = torch.device("cuda:0")
    for mode in ((3,) if options.zero_phase else range(3)):
        for n,crop in ((56,False),(56,True),(28,False),(28,True),(14,True)):
            early(n,mode,crop,device)
        for n in (14,7):
            late(n,mode,device)
