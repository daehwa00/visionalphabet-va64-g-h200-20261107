"""Numerical, stability and matched CUDA Graph checks for Quadrature Coupling."""
import argparse
import json
from itertools import product
from math import atanh, sqrt
from statistics import median

import torch
from torch._dynamo.utils import counters
from torchvision import datasets, transforms

import recipe
from architecture import SCALED, early_blocks, late_blocks
from v8_backbone import V10_VARIANTS
from v8_model_verify import gradients
from va_v10_quadrature import early_scan, late_fused, matrix, scan, serial


def observe(states):
    real,imag=states.unbind(-1)
    power=(real.square()+imag.square()).mean(-1)
    coherent=(real[...,0]+imag[...,1])+(real[...,2]-imag[...,3])
    return coherent + .25*power*(power+1.0).rsqrt()


def standalone():
    torch.manual_seed(501)
    device="cuda"
    cases=product((7,14,28,56),(False,True),(False,True),(False,True))
    for n,crop,active,bf16 in cases:
        u=torch.randn(1,n,n,2,2,device=device,dtype=torch.float64)*.31
        directions=torch.randn(2,4,4,2,device=device,dtype=torch.float64)
        directions[...,:2,:] *= .89/directions[...,:2,:].norm(dim=-1,keepdim=True)
        directions[...,2:,:] *= .18
        values=[[1.0471975512,.5235987756,.29,.1],[.9,.4,-.71,.1]]
        if not active: u.zero_()
        control=torch.tensor(values,device=device,dtype=torch.float64)
        dtype=torch.bfloat16 if bf16 else torch.float32
        q=u.to(dtype)
        p=directions.float()
        c=control.float()
        precise=tuple(x.double().requires_grad_() for x in (q,p,c))
        exact=serial(*precise,True,crop)
        active_mode=True
        explicit=tuple(x.float().requires_grad_() for x in (q,p,c))
        actual=scan(*explicit,active_mode,crop)
        scale=actual.numel()
        seed=torch.randn_like(actual)/scale
        expectation=torch.autograd.grad(exact,precise,seed.double())
        actual_grad=torch.autograd.grad(actual,explicit,seed)
        forward=(actual.double()-exact).abs().max().item()
        adjoint=max((a.double()-b).abs().max().item() for a,b in zip(actual_grad,expectation,strict=True))
        # Active and zero controls both use the differentiable path.
        model_out=scan(*explicit,active_mode,crop)
        reference_out=serial(*precise,active_mode,crop)
        observed=observe(model_out)
        ref_observe=observe(reference_out)
        obs_seed=torch.randn_like(observed)/observed.numel()
        vjp=torch.autograd.grad(observed,explicit,obs_seed)
        ref_vjp=torch.autograd.grad(ref_observe,precise,obs_seed.double())
        fused_forward=(observed.double()-ref_observe).abs().max().item()
        fused_adj=max((a.double()-b).abs().max().item() for a,b in zip(vjp,ref_vjp,strict=True))
        compression=0.
        bf16_forward=0.
        bf64_round_delta=0.
        if bf16:
            packed=tuple(x.detach().requires_grad_() for x in (q,p,c))
            rounded=scan(*packed,active_mode,crop)
            rounded_grad=torch.autograd.grad(rounded,packed,seed.bfloat16())
            bf16_forward=(rounded.float()-actual.bfloat16().float()).abs().max().item()
            bf64_round_delta=(rounded.float()-exact.bfloat16().float()).abs().max().item()
            baseline=torch.autograd.grad(scan(*explicit,active_mode,crop),explicit,seed.bfloat16().float())
            compression=max((a.float()-b.float()).abs().max().item() for a,b in zip(rounded_grad,baseline,strict=True))
        cuda64=tuple(t.detach().requires_grad_() for t in precise)
        out64=scan(*cuda64,True,crop)
        grad64=torch.autograd.grad(out64,cuda64,seed.double())
        error64=max((a-b).abs().max().item() for a,b in zip((out64,*grad64),(exact,*expectation),strict=True))
        m=n//2 if crop else n
        inverse=torch.rand(m,m,2,4,device=device)*.6+.6
        p0=tuple(x.detach().requires_grad_() for x in (q,p,c))
        fields=early_scan(p0[0].permute(0,3,1,2,4),*p0[1:],inverse,True,crop)
        normed=exact.detach()*inverse.double().unsqueeze(-1)
        order=[0,1,2,3] if crop else [0,2,1,3]
        nr,ni=normed.transpose(-3,-2).unbind(-1)
        target_fields=torch.cat((nr[...,order,:],ni[...,order,:]),-1)
        packing=(fields.float()-target_fields.to(fields.dtype).float()).abs().max().item()
        spectra=[]
        if active:
            for amp in (1.,100.):
                z=u.detach() if amp==1. else u.detach()/u.detach().norm(dim=-1,keepdim=True)*amp
                for alpha in directions[...,:2,:].unbind(-2):
                    for pole in alpha.unbind(1):
                        a=matrix(z,pole,control,True)
                        spectra.append(torch.linalg.matrix_norm(a,2).max().item())
        sigma=max(spectra,default=.89)
        print(json.dumps(dict(n=n,crop=crop,active=active,bf16=bf16,forward=forward,adjoint=adjoint,
                              observation=fused_forward,observation_adjoint=fused_adj,bf16_forward=bf16_forward,
                              bf16_delta=compression,bf16_vs_fp64_rounded=bf64_round_delta,
                              fp64_cuda=error64,early_packed=packing,sigma=sigma)),flush=True)
        assert max(forward,adjoint)<=1e-6 and error64<=1e-14
        assert bf16_forward<=1e-5 and compression<=5e-4 and sigma<1.
        if not bf16:
            assert packing<=1e-6


def late_cases():
    torch.manual_seed(761)
    device="cuda"
    for n,active,bf16 in product((7,14),(False,True),(False,True)):
        q=(torch.randn(1,n,n,2,2,2,device=device)*.22).requires_grad_()
        poles=torch.randn(16,4,4,2,device=device)
        poles*=.87/poles.norm(dim=-1,keepdim=True)
        poles.requires_grad_()
        c=torch.tensor([.7,.35,.27,1.] if active else [0.,0.,0.,1.],device=device).repeat(16,1).requires_grad_()
        args=(q,poles,c)
        q64,p64,c64=(v.detach().double().requires_grad_() for v in args)
        qa,qb=torch.view_as_complex(q64).unbind(-1)
        sources=torch.stack((qa.conj(),qb.conj(),qa,qa.abs().square().to(qa.dtype),qa*qb.conj(),
                             qb,qa.conj()*qb,qb.abs().square().to(qb.dtype)),-1)*.5
        unit=torch.zeros_like(p64)
        unit[...,0]=1.
        pp=p64
        raw=serial(torch.view_as_real(sources.flatten(-2)),pp,c64,True,False)
        raw=torch.view_as_complex(raw).unflatten(3,(2,8)).transpose(-1,-2)
        moments=torch.cat((torch.zeros_like(raw[...,:1]),raw),-1).unflatten(-1,(3,3))
        v=torch.stack((torch.ones_like(qa),qa,qb),-1)/sqrt(2)
        norm=v.abs().square().sum(-1,keepdim=True)
        if bf16:
            def rr(x): return x.bfloat16().double()
            def rc(x): return torch.complex(rr(x.real),rr(x.imag))
            z=rc(moments)
            vv=rc(v)[...,None,None,:]
            real=rr(rr(z.real*vv.real)-rr(z.imag*vv.imag))
            imag=rr(rr(z.real*vv.imag)+rr(z.imag*vv.real))
            aggregate=torch.complex(real.sum(-1),imag.sum(-1))
            result=2*aggregate-rc(rc(v)*rr(norm))[...,None,:]
            tail=rc(raw[...,4:5])
        else:
            result=2*(moments@v[...,None,:,None]).squeeze(-1)-(norm*v)[...,None,:]
            tail=raw[...,4:5]
        result=torch.cat((result,tail),-1).permute(5,0,1,2,4,3)[...,[0,2,1,3],:]
        expected=torch.cat((result.real,result.imag),-1)
        y=late_fused(q.permute(0,3,1,2,4,5),poles,c,True,bf16,True)
        seed=(torch.randn_like(y)/y.numel()).to(y.dtype)
        ref_grad=torch.autograd.grad(expected,(q64,p64,c64),seed.double())
        measured=torch.autograd.grad(y,args,seed)
        err=(y.float()-expected.to(y.dtype).float()).abs().max().item()
        grad=max((a.double()-b).abs().max().item() for a,b in zip(measured,ref_grad,strict=True))
        print(json.dumps(dict(kind="late_fused",n=n,active=active,bf16=bf16,forward=err,adjoint=grad)),flush=True)
        if not bf16:
            assert max(err,grad)<=1e-6
        else:
            assert grad<=5e-4


def controls(model,b,d,phase):
    blocks=[(tag,block) for tag,block,*_ in early_blocks(model)]+list(late_blocks(model))
    with torch.no_grad():
        for _,block in blocks:
            c=block.v8_controls
            c.b_raw.fill_(torch.logit(torch.tensor(b/torch.pi)).item())
            c.d_raw.fill_(torch.logit(torch.tensor(d/torch.pi)).item())
            c.phi.fill_(phase)
    return blocks


def stability(root, variant=V10_VARIANTS[0]):
    device="cuda"
    transform=transforms.Compose((transforms.Resize(256,transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),transforms.ToTensor(),
            transforms.Normalize((.485,.456,.406),(.229,.224,.225))))
    dataset=datasets.ImageFolder(root,transform=transform)
    subset=[dataset[i] for i in torch.linspace(0,len(dataset)-1,32).long().tolist()]
    images=torch.stack([x for x,_ in subset]).to(device,memory_format=torch.channels_last)
    all_labels=torch.tensor([y for _,y in subset],device=device)
    for b,d in ((1.0471975512,.5235987756),(.9,.45),(1.4,.7)):
        norms=[]
        for gain,torque in ((d,d),(b,d)):
            model=recipe.build(variant,device,classes=1000).train()
            peaks={}
            def hook(tag):
                def record(module,args,value):
                    value=value[0] if isinstance(value,tuple) else value
                    peaks[tag]=max(peaks.get(tag,0.),value.detach().abs().amax().item())
                return record
            handles=[block.register_forward_hook(hook(tag)) for tag,block in controls(model,gain,torque,.23)]
            for x,y in zip(images.split(4),all_labels.split(4),strict=True):
                logits=model(x)[0]
                assert logits.isfinite().all()
                (torch.nn.functional.cross_entropy(logits.float(),y,reduction="sum")/32).backward()
            for handle in handles:
                handle.remove()
            assert len(peaks)==14 and all(torch.isfinite(torch.tensor(v)) for v in peaks.values())
            grads=[p.grad for p in model.parameters() if p.grad is not None]
            assert all(g.isfinite().all() for g in grads)
            norms.append((sum(g.double().square().sum() for g in grads).sqrt().item(),peaks))
        ratio=norms[1][0]/norms[0][0]
        print(json.dumps(dict(b=b,d=d,images=32,ratio=ratio,open=norms[0],active=norms[1])),flush=True)
        assert ratio<=2.5


def replay(variant,profile_repeats=1):
    import os, sys
    from suite import capture

    torch.manual_seed(501)
    model=recipe.build(variant,"cuda",classes=1000).train()
    optimizer=recipe.build_optimizer(model)
    live={id(p) for p in model.parameters()}
    linked=[id(p) for group in optimizer.param_groups for p in group["params"]]
    raw=live==set(linked) and len(live)==len(linked)
    live_rms=any(type(m).__name__=="LivePolewiseComplexRMS" for m in model.modules())
    tracked=any(n.endswith("standardizer.ema_weight") for n in model.state_dict())
    averager_loaded=any(("model_"+"ema") in n.casefold() for n in sys.modules)
    assert raw and live_rms and tracked and not averager_loaded
    print(json.dumps(dict(raw_optimizer_links=len(linked),live_parameters=len(live),
                          live_pole_rms=live_rms,standardizer_tracking=tracked,
                          averager_loaded=averager_loaded)),flush=True)
    images=torch.randn(128,3,224,224,device="cuda").contiguous(memory_format=torch.channels_last)
    labels=torch.arange(128,device="cuda")
    weight,smoothing=recipe.graph_scalars("cuda")
    weight.fill_(1)
    smoothing.fill_(.05)
    batch=(images,labels,labels,weight,smoothing)
    torch.cuda.reset_peak_memory_stats()
    counters.clear()
    graph,elapsed=capture(model,optimizer,batch)
    try:
        for _ in range(5):
            graph(batch)
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(25)]
        for begin,end in events:
            begin.record()
            loss,norm=graph(batch)
            end.record()
        torch.cuda.synchronize()
        samples=[begin.elapsed_time(end) for begin,end in events]
        print(json.dumps(dict(variant=variant,ms=median(samples),samples=samples,
                              alloc=torch.cuda.max_memory_allocated()/2**30,reserve=torch.cuda.max_memory_reserved()/2**30,
                              captures=graph.capture_count,breaks=sum(counters["graph_break"].values()),
                              finite=bool(loss.isfinite() & norm.isfinite()),compile_s=elapsed)),flush=True)
        for series in range(2, int(os.getenv("VA_PASS10_REPEAT_SERIES", "1")) + 1):
            for _ in range(5):
                graph(batch)
            for begin, end in events:
                begin.record()
                loss, norm = graph(batch)
                end.record()
            torch.cuda.synchronize()
            repeat_ms = [begin.elapsed_time(end) for begin, end in events]
            print(json.dumps(dict(series=series, repeat_median_ms=median(repeat_ms),
                                  repeat_samples_ms=repeat_ms, finite=bool(loss.isfinite() & norm.isfinite()))), flush=True)
        from torch.profiler import profile,ProfilerActivity
        traces=[]
        for _ in range(profile_repeats):
            start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
                start.record()
                graph(batch)
                end.record()
                torch.cuda.synchronize()
            events=[(event.name,event.time_range.elapsed_us()/1000) for event in trace.events()
                    if event.device_type==torch.autograd.DeviceType.CUDA]
            traces.append((sum(value for _,value in events),start.elapsed_time(end),events))
        total,profile_wall,events=min(traces,key=lambda measured: measured[0])
        print(json.dumps(dict(total_kernel_ms=total,profile_wall_ms=profile_wall,
                              trace_attempts_ms=[row[:2] for row in traces],scans=events)),flush=True)
    finally:
        graph.graph.reset()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=("standalone","stability","gradient","replay","energy"))
    parser.add_argument("--variant",default=V10_VARIANTS[0])
    parser.add_argument("--profile-repeats",type=int,default=1)
    parser.add_argument("--dataset",default="/home/qai/data/ImageNet100_ext4/train")
    options=parser.parse_args()
    torch.set_num_threads(1)
    if options.case=="standalone":
        standalone()
        late_cases()
    elif options.case in ("energy"):
        import runpy
        runpy.run_module("va_v10_"+options.case)
    elif options.case=="stability":
        stability(options.dataset, options.variant)
    elif options.case=="gradient":
        build=recipe.build
        recipe.build=lambda variant,device,classes=1000:build(variant,device,classes=classes)
        gradients(options.variant,torch.device("cuda:0"),True)
    else:
        replay(options.variant,options.profile_repeats)
