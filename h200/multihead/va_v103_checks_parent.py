"""Precision, gradient and replay gates for spatial coupling."""
import ctypes
import json
import os
from math import acos, degrees
from statistics import median

import torch
from torch._dynamo.utils import counters

import recipe
import suite
from architecture import early_blocks, late_blocks
from v8_backbone import COHERENT_CARRY
import v8_backbone


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values), allow_nan=False), flush=True)


def coefficients(drive, controls):
    drive, controls = drive.contiguous(), controls.contiguous()
    assert drive.dtype == controls.dtype
    fun = ctypes.CDLL(os.environ["ALPHABET_V10_LIBRARY"]).alphabet_v10_coefficients
    fun.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*2 + [ctypes.c_void_p]
    fun.restype = ctypes.c_int
    out = drive.new_empty((*drive.shape[:-1],2,2,2))
    status = fun(drive.data_ptr(),controls.data_ptr(),out.data_ptr(),drive.numel()//2,
                 int(drive.dtype==torch.float64),torch.cuda.current_stream().cuda_stream)
    if status:
        raise RuntimeError(f"Quadrature coefficient diagnostic failed with status {status}")
    return out.unbind(-3)


def carry_identity():
    from va_coherent_carry import coefficients
    for dtype,threshold in ((torch.float32,1e-7),(torch.float64,1e-15)):
        r = torch.cat((torch.linspace(-10,10,150003,device="cuda",dtype=dtype),
                       torch.logspace(-7,4,150001,device="cuda",dtype=dtype)))
        c,d = coefficients(r)
        # Accumulate energy in FP64 to isolate error in the returned coefficients.
        residual = float((c.double().square()+d.double().square()-1).abs().max())
        a,b = c.square(),d.square()
        # Subtract one from the larger term first. Sterbenz subtraction is
        # exact here, and split products recover the square roundoff.
        larger,smaller = torch.maximum(a,b),torch.minimum(a,b)
        def square_error(x,square):
            split=(4097 if x.dtype==torch.float32 else 134217729)*x
            high=split-(split-x)
            low=x-high
            return ((high.square()-square)+(2*high)*low)+low.square()

        low = square_error(c,a)+square_error(d,b)
        compensated = float(((larger-1)+smaller+low).abs().max())
        naive = float((a+b-1).abs().max())
        assert max(residual,compensated)<=threshold
        emit("carry_energy",dtype=str(dtype),residual=residual,compensated=compensated,
             naive_same_precision_arithmetic=naive,samples=len(r))


def carry_adjoint():
    from va_v10_quadrature import serial
    from va_coherent_carry import scan
    torch.manual_seed(408)
    for n in (7,14):
        drive=(torch.randn(2,n,n,128,device="cuda")*.16).requires_grad_()
        x,y,wx,wy=torch.randn(4,256,2,device="cuda").unbind(0)
        x,y=(.89*t/t.norm(dim=-1,keepdim=True) for t in (x,y))
        # Paired X uses shared horizontal entries in the two Y orientations.
        # Differentiate through the tying operation as in the model.
        independent=tuple(t.detach().requires_grad_() for t in (x,y,wx,wy))
        poles=v8_backbone._axis_poles(independent[0],independent[1],.14*independent[2],.14*independent[3])
        controls=torch.tensor([.72,.31,.13,.1],device="cuda").tile(256,1).requires_grad_()
        _,found,*_=scan(drive,poles,controls,drive.new_empty(0),drive.new_empty(0),False,True)
        u,c,*reference=(v.detach().double().requires_grad_() for v in (drive,controls,*independent))
        p=v8_backbone._axis_poles(reference[0],reference[1],.14*reference[2],.14*reference[3])
        q=torch.complex(*u.chunk(2,-1)).unflatten(-1,(32,2))
        a,b=(q/(1+q.abs().square().sum(-1,keepdim=True)).sqrt()).unbind(-1)
        moments=.5*torch.stack((a.conj(),b.conj(),a,a.abs().square().to(a.dtype),a*b.conj(),
                               b,a.conj()*b,b.abs().square().to(b.dtype)),-1)
        state=serial(torch.view_as_real(moments.flatten(-2)),p,c,True,False)
        expected=state.unflatten(-3,(32,8))[...,[2,5],:,:].mean(-2)
        seed=torch.randn_like(found)/found.numel()**.5
        ga=torch.autograd.grad(found,(drive,controls,*independent),seed)
        ge=torch.autograd.grad(expected,(u,c,*reference),seed.double())
        f=float((found.double()-expected).detach().abs().max())
        g=max(float((a.double()-b).abs().max()) for a,b in zip(ga,ge,strict=True))
        assert f<=1e-6 and g<=1e-6,(n,f,g)
        emit("carry_scan",n=n,forward=f,adjoint=g)


def forward_contract():
    from types import MethodType
    device=suite.configure_runtime()
    model=recipe.build(COHERENT_CARRY,device).eval()
    blocks=dict([(tag,block) for tag,block,*_ in early_blocks(model)]+list(late_blocks(model)))
    late=dict(late_blocks(model))
    assert len(blocks)==14 and len(late)==9
    links=[tag for tag,block in late.items() if hasattr(block,"coherent_carry")]
    assert links==["S3.2","S3.3","S3.4","S3.5","S3.6","S3.7","S4.2"]
    assert all(not hasattr(block.v8_controls,"second_phi") for block in blocks.values())
    assert all(block.path_collapse.norm_mode=="polynomial" for block in late.values())
    angles={}
    for tag,block in blocks.items():
        controller=block.v8_controls
        values=torch.pi*torch.stack((controller.b_raw,controller.d_raw),-1).sigmoid()
        extent=dict(S1=56,stage1=56,S2=28,stage2=28,stage3=14).get(tag,7 if tag.startswith("S4.") else 14)
        t=acos(2**(-1/extent)); expected=values.new_tensor([2*t,t])
        assert (values-expected).abs().max()<3e-7
        angles[tag]=(values*180/torch.pi).tolist()
    for tag in links:
        link=late[tag].coherent_carry
        assert not link.r.count_nonzero()
    x=torch.randn(4,3,224,224,device=device).contiguous(memory_format=torch.channels_last)
    parity={}
    with torch.inference_mode():
        backbone=model.backbone
        enabled=backbone._packed_apply_at
        disabled=MethodType(type(backbone)._packed_apply_at,backbone)
        for name,use_autocast in (("fp32",False),("bf16",True)):
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=use_autocast):
                backbone._packed_apply_at=enabled
                a=model(x)
                backbone._packed_apply_at=disabled
                b=model(x)
                rows=[float((y-z).abs().max()) for y,z in zip(a,b,strict=True)]
                assert max(rows)==0. and all(torch.isfinite(y).all() for y in a), rows
                parity[name]=rows
        backbone._packed_apply_at=enabled
    emit("initialization",blocks=angles,links=links,zero_link_errors=parity,
         params=sum(p.numel() for p in model.parameters()))


def compiled_gradients():
    device = suite.configure_runtime()
    model = recipe.build(COHERENT_CARRY, device).train()
    optimizer = recipe.build_optimizer(model)
    raw = [p for group in optimizer.param_groups for p in group["params"]]
    assert len(raw) == len(list(model.parameters())) and {id(p) for p in raw} == {id(p) for p in model.parameters()}
    assert optimizer.defaults["fused"] and optimizer.defaults["capturable"]
    assert sum(type(m).__name__ == "LivePolewiseComplexRMS" for m in model.modules()) == 1
    assert any(name.endswith("standardizer.ema_weight") for name in model.state_dict())
    counters.clear()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    for step in (1, 2):
        optimizer.zero_grad(set_to_none=True)
        source = torch.randn(2,3,224,224,device=device).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = compiled(source)[0]
            loss = torch.nn.functional.cross_entropy(output.float(), torch.tensor([0,1],device=device))
        loss.backward()
        bad, zero = [], []
        learned = [(name, p) for name,p in model.named_parameters() if p.requires_grad]
        for name, p in learned:
            if p.grad is None or not p.grad.isfinite().all():
                bad.append(name)
            elif not p.grad.count_nonzero():
                zero.append(name)
        breaks = sum(counters["graph_break"].values())
        links = {tag:dict(r=float(b.coherent_carry.r.grad.norm()),phi=float(b.coherent_carry.phi.grad.norm()))
                 for tag,b in late_blocks(model) if hasattr(b,"coherent_carry")}
        assert len(links)==7 and all(v["r"]>0 for v in links.values())
        if step==2:
            assert all(v["phi"]>0 for v in links.values())
        emit("compiled_gradient",link_gradients=links, step=step, live_tensors=len(learned), absent_or_nonfinite=bad, zero=zero,
             graph_breaks=breaks, loss=float(loss.detach()))
        assert loss.isfinite() and not bad and breaks == 0
        if step == 2:
            assert not zero, zero
        optimizer.step()
