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
from v8_backbone import TRIG_RESINIT, V12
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


def energy(seed):
    torch.manual_seed(seed)
    for dtype in (torch.float64, torch.float32):
        for amplitude in (.01,.1,.3,1.,100.):
            u = amplitude * torch.randn(65536,2,device="cuda",dtype=dtype)
            u[:256].zero_()
            controls = torch.rand(65536,4,device="cuda",dtype=dtype)*torch.pi
            c,d = coefficients(u,controls)
            identity = torch.eye(2,device="cuda",dtype=dtype)
            residual = float(torch.linalg.matrix_norm(c@c.mT+d@d.mT-identity).max())
            sigma = torch.rand_like(u[:,0]) + 1e-4
            rho = (-sigma).exp()
            contraction = float((torch.linalg.matrix_norm(c*rho[:,None,None],ord=2)-rho).max())
            emit("energy", seed=seed, dtype=str(dtype), amplitude=amplitude, residual=residual, contraction_excess=contraction)
            assert max(residual,contraction) <= (1e-14 if dtype==torch.float64 else 1e-6)


def replay():
    device = suite.configure_runtime()
    model = recipe.build(TRIG_RESINIT,device,classes=1000).train()
    optimizer = recipe.build_optimizer(model)
    raw_params = {id(p) for p in model.parameters()}
    grouped = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(grouped) == len(raw_params) and set(grouped) == raw_params
    assert not any("modelema" in type(m).__name__.lower() for m in model.modules())
    image = torch.randn(128,3,224,224,device=device).contiguous(memory_format=torch.channels_last)
    labels = torch.arange(128,device=device)
    weight,smooth = recipe.graph_scalars(device)
    weight.fill_(1)
    smooth.fill_(.05)
    batch = (image,labels,labels,weight,smooth)
    counters.clear()
    torch.cuda.reset_peak_memory_stats()
    graph,seconds = suite.capture(model,optimizer,batch)
    try:
        for _ in range(5):
            graph(batch)
        events = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(25)]
        for start,end in events:
            start.record()
            loss,norm = graph(batch)
            end.record()
        torch.cuda.synchronize()
        ms = median(a.elapsed_time(b) for a,b in events)
        breaks = sum(counters["graph_break"].values())
        assert breaks==0 and graph.capture_count==1 and loss.isfinite() and norm.isfinite()
        emit("replay", batch=128, median_ms=ms, img_s=128000/ms, graph_breaks=breaks,
             captures=graph.capture_count, compile_s=seconds, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
             peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    finally:
        graph.graph.reset()



def forward_contract():
    from unittest.mock import patch
    device=suite.configure_runtime()
    model=recipe.build(TRIG_RESINIT,device).eval()
    parent=recipe.build(V12,device).eval()
    # Compare the two scan branches at the same BF16 observable and
    # residual boundaries. These execution policies are variant-specific.
    for (_,source),(_,target) in zip(late_blocks(model),late_blocks(parent),strict=True):
        target.path_collapse.pass10_native_output=source.path_collapse.pass10_native_output
    from alphabet.memory_backbone import SwiGLU
    for source,target in zip((m for m in model.modules() if isinstance(m,SwiGLU)),
                             (m for m in parent.modules() if isinstance(m,SwiGLU)),strict=True):
        target.use_fused_residual=getattr(source,"use_fused_residual",False)
    for name,tensor in model.state_dict().items():
        assert torch.equal(tensor,parent.state_dict()[name]),name
    blocks=dict([(tag,block) for tag,block,*_ in early_blocks(model)]+list(late_blocks(model)))
    late=dict(late_blocks(model))
    assert len(blocks)==14 and len(late)==9
    assert all(not hasattr(block.v8_controls,"second_phi") for block in blocks.values())
    assert all(block.path_collapse.norm_mode=="polynomial" for block in late.values())
    sizes={"S1":56,"stage1":56,"S2":28,"stage2":28,"stage3":14}
    angles={}
    count={}
    active=None
    def observe(tag):
        def record(module,inputs,controls):
            nonlocal active
            active=tag
            extent=sizes.get(tag,14 if tag.startswith("S3.") else 7)
            theta2=acos(2**(-1/extent))
            expected=controls.new_tensor((2*theta2,theta2))
            assert (controls[:,:2]-expected).abs().max()<1e-7
            angles[tag]=dict(extent=extent,theta_degrees=[degrees(x) for x in controls[0,:2].tolist()])
        return record
    native=v8_backbone.serial_late_raw
    def counted(drive,poles,controls,*args,**kwargs):
        count[active]=count.get(active,0)+1
        return native(drive,poles,controls,*args,**kwargs)
    handles=[b.v8_controls.register_forward_hook(observe(tag)) for tag,b in blocks.items()]
    x=torch.randn(4,3,224,224,device=device).contiguous(memory_format=torch.channels_last)
    parity={}
    try:
        with torch.inference_mode():
            for name,enabled in (("fp32",False),("bf16",True)):
                count.clear()
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=enabled):
                    with patch.object(v8_backbone,"serial_late_raw",counted):
                        a=model(x)
                    assert count==dict.fromkeys(late,1),count
                    with patch.object(v8_backbone,"_rank_two_readout",
                                      lambda collapse,first,second:collapse.collapse_grouped(first)):
                        b=parent(x)
                rows=[float((y-z).abs().max()) for y,z in zip(a,b,strict=True)]
                assert max(rows)==0. and all(torch.isfinite(y).all() for y in a), (name,rows)
                parity[name]=rows
    finally:
        for h in handles:
            h.remove()
    emit("initialization",blocks=angles,late_scan_calls=count,parent_branch0_observed_output_errors=parity,
         params=sum(p.numel() for p in model.parameters()))


def compiled_gradients():
    device = suite.configure_runtime()
    model = recipe.build(TRIG_RESINIT, device, classes=1000).train()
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
        emit("compiled_gradient", step=step, live_tensors=len(learned), absent_or_nonfinite=bad, zero=zero,
             graph_breaks=breaks, loss=float(loss.detach()))
        assert loss.isfinite() and not bad and breaks == 0
        if step == 2:
            assert not zero, zero
        optimizer.step()


if __name__ == "__main__":
    import sys
    torch.set_num_threads(1)
    torch.manual_seed(501)
    action = sys.argv[1]
    if action == "numerics":
        for seed in range(725, 735):
            energy(seed)
        forward_contract()
    elif action == "production-energy":
        os.environ["ALPHABET_V10_LIBRARY"] = os.environ["ALPHABET_V10_SERIAL_LIBRARY"]
        for seed in range(725, 735):
            energy(seed)
    elif action == "gradients":
        compiled_gradients()
    elif action == "replay":
        replay()
    else:
        raise ValueError(action)
