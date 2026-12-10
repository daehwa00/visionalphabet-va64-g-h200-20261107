"""Independent FP64 checks for the axis-parallel recurrence and observations."""
import argparse
from itertools import product
import json

import torch

from architecture import SCALED
import recipe
from v8_axial import AXIAL_VARIANTS, axis_poles, early, late, reference_states
import v8_fused_verify as observations

def parity():
    torch.manual_seed(501)
    device=torch.device("cuda:0")
    observations.early_fused=early
    observations.late_fused=late
    observations.wavefront=reference_states
    radii=observations.make_poles
    failures=[]
    for cap,active in product((.5,1.),(False,True)):
        def make_poles(n,lanes,radius,device):
            base,control=radii(n,lanes,radius,device)
            ax,ay,wx=base[:,0].unbind(-2)
            wy=base[:,2,2]
            poles=axis_poles(ax,ay,wx,wy)
            control[:,0]=.7*cap if active else 0
            control[:,1]=(.15 if cap==.5 else .35) if active else 0
            return poles,control
        observations.make_poles=make_poles
        print(json.dumps(dict(b_max=cap,d_max=cap/2,active=active)),flush=True)
        for n,crop in product((56,28,14,7),(False,True)):
            try:
                observations.early(n,2,crop,device)
            except AssertionError:
                failures.append(("early",n,crop,cap,active))
        for n in (14,7):
            try:
                observations.late(n,2,device)
            except AssertionError:
                failures.append(("late",n,cap,active))
    print(json.dumps(dict(cases=40,failures=failures)),flush=True)
    assert not failures

def recurrence():
    # A single unit anchor exposes one directional state per lane.
    torch.manual_seed(937)
    device=torch.device("cuda:0")
    lanes=4
    for n,crop,upper,active in product((56,28,14,7),(False,True),(False,True),(False,True)):
        drive=torch.randn(1,n,n,lanes,2,device=device)*.25
        poles=torch.randn(lanes,4,2,device=device)*.1
        poles[:,:2]*=.8 / poles[:,:2].norm(dim=-1,keepdim=True)
        axes=axis_poles(*poles.unbind(1))
        b,d=(.70,.35) if upper else (.35,.15)
        control=torch.tensor((b if active else 0.,d if active else 0.,.23,1.),device=device).repeat(lanes,1)
        inputs=tuple(x.requires_grad_() for x in (drive,axes,control))
        reference_inputs=tuple(x.detach().double().requires_grad_() for x in inputs)
        coeff=torch.zeros(lanes,62,device=device)
        coeff[torch.arange(lanes,device=device),torch.arange(lanes,device=device)*2]=1
        m=n//2 if crop else n
        inverse=torch.ones(m,m,lanes,4,device=device)
        raw=reference_states(*reference_inputs,2,crop)
        selected=raw.diagonal(dim1=-3,dim2=-2).transpose(-1,-2)
        target=torch.cat(selected.unbind(-1),-1)
        actual=early(*inputs,coeff,inverse,2,crop,False,False)
        rounded=early(*inputs,coeff,inverse,2,crop,False,True)
        seed=torch.randn_like(actual)/actual.numel()
        exact_g=torch.autograd.grad(target,reference_inputs,seed.double())
        actual_g=torch.autograd.grad(actual,inputs,seed)
        rounded_g=torch.autograd.grad(rounded,inputs,seed)
        f=(actual.double()-target).abs().max().item()
        g=max((x.double()-y).abs().max().item() for x,y in zip(actual_g,exact_g,strict=True))
        replay=max((x-y).abs().max().item() for x,y in zip(actual_g,rounded_g,strict=True))
        print(json.dumps(dict(kind="recurrence",n=n,crop=crop,upper_caps=upper,active=active,
                              forward=f,fp32_adjoint=g,compression_delta=replay)),flush=True)
        assert f<=1e-5 and g<=1e-5 and replay<=5e-4


def origin(device):
    torch.manual_seed(812)
    source=torch.randn(2,3,224,224,device=device).contiguous(memory_format=torch.channels_last)
    with torch.no_grad():
        expected=recipe.build(SCALED,device,classes=1000).train()(source)[0]
        for variant in AXIAL_VARIANTS:
            current=recipe.build(variant,device,classes=1000).train()(source)[0]
            exact=torch.equal(current.view(torch.int32),expected.view(torch.int32))
            error=(current-expected).abs().max().item()
            print(json.dumps(dict(variant=variant,device=str(device),bitwise=exact,abs_max=error)),flush=True)
            assert exact if device.type=="cpu" else error<=1e-5

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=("parity","origin-cpu","origin-gpu"))
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.case=="parity":
        parity()
        recurrence()
    else:
        origin(torch.device("cpu" if args.case=="origin-cpu" else "cuda:0"))
