"""Matched stability and replay measurements for the V8 candidates."""
import argparse
import json
from math import atanh, expm1, log
from statistics import median
from types import MethodType

import torch
from torch._dynamo.utils import counters
from torchvision import datasets, transforms

import recipe
from architecture import SCALED, early_blocks, late_blocks
from v8_model_verify import gradients

def stability(variant, root, training_caps=False):
    device = torch.device("cuda:0")
    transform = transforms.Compose((
        transforms.Resize(256, transforms.InterpolationMode.BICUBIC), transforms.CenterCrop(224),
        transforms.ToTensor(), transforms.Normalize((.485,.456,.406),(.229,.224,.225)),
    ))
    dataset = datasets.ImageFolder(root, transform=transform)
    pairs = [dataset[i] for i in torch.linspace(0,len(dataset)-1,32).long().tolist()]
    images = torch.stack([x for x,_ in pairs]).to(device, memory_format=torch.channels_last)
    labels = torch.tensor([y for _,y in pairs],device=device)
    ratios=[]
    cases=((.35,.15,.5,.25),(.70,.35,1.,.5),(1.05,.35,1.5,.5),(1.35,.45,1.5,.5))
    for b,d,cap_b,cap_d in (cases[1:2] if training_caps else cases):
        stats = []
        for cb,cd in ((0.,0.),(b,d)):
            model = recipe.build(variant,device).train()
            maxima = {}
            blocks = [(tag, block) for tag, block, *_ in early_blocks(model)] + list(late_blocks(model))
            handles = []
            with torch.no_grad():
                for tag, block in blocks:
                    c = block.v8_controls
                    c.b_max,c.d_max = cap_b,cap_d
                    if c.mode:
                        c.b_raw.fill_(atanh(cb/cap_b))
                        c.d_raw.fill_(atanh(cd/cap_d))
                        if hasattr(c, "phi"):
                            c.phi.fill_(.23)
                        c.tau_raw.fill_(log(expm1(.75)))
                    def record(module,args,value,tag=tag):
                        value = value[0] if isinstance(value,tuple) else value
                        maxima[tag] = max(maxima.get(tag,0),value.detach().abs().max().item())
                    handles.append(block.register_forward_hook(record))
            for x,y in zip(images.split(4),labels.split(4),strict=True):
                logits = model(x)[0]
                assert logits.isfinite().all()
                (torch.nn.functional.cross_entropy(logits.float(),y,reduction="sum")/32).backward()
            for handle in handles:
                handle.remove()
            assert len(maxima)==14
            grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
            assert all(g.isfinite().all() for g in grads)
            stats.append(dict(norm=sum(g.double().square().sum() for g in grads).sqrt().item(),maxima=maxima))
        ratio=stats[1]["norm"]/stats[0]["norm"]
        print(json.dumps(dict(variant=variant,b=b,d=d,b_max=cap_b,d_max=cap_d,ratio=ratio,open=stats[0],active=stats[1],images=32)),flush=True)
        ratios.append(ratio)
    assert all(ratio <= 2.5 for ratio in ratios)

def replay(variant, diagnostic=False, aggressive=False):
    from suite import capture
    device=torch.device("cuda:0")
    torch.manual_seed(501)
    model=recipe.build(variant,device,classes=1000).train()
    if diagnostic:
        donor = recipe.build(SCALED, "cpu", classes=1000)
        for (_, block, *_), (_, pinned, *_) in zip(early_blocks(model)[:2], early_blocks(donor)[:2], strict=True):
            block._forward_packed = MethodType(pinned._forward_packed.__func__, block)
            del block.v8_controls
    optimizer=recipe.build_optimizer(model)
    live = {id(parameter) for parameter in model.parameters()}
    linked = [id(parameter) for group in optimizer.param_groups for parameter in group["params"]]
    assert len(live) == len(linked) and live == set(linked)
    assert any(type(module).__name__ == "LivePolewiseComplexRMS" for module in model.modules())
    assert any(name.endswith("standardizer.ema_weight") for name in model.state_dict())
    print(json.dumps(dict(raw_optimizer_links=len(linked), live_parameters=len(live),
                          standardizer_tracking=True, live_pole_rms=True)), flush=True)
    images=torch.randn(128,3,224,224,device=device).contiguous(memory_format=torch.channels_last)
    targets=torch.arange(128,device=device)
    weight,smooth=recipe.graph_scalars(device)
    weight.fill_(1)
    smooth.fill_(.05)
    batch=(images,targets,targets,weight,smooth)
    torch.cuda.reset_peak_memory_stats()
    counters.clear()
    with torch._inductor.config.patch(aggressive_fusion=aggressive):
        graph,seconds=capture(model,optimizer,batch)
    try:
        for _ in range(5):
            graph(batch)
        events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(25)]
        for begin,end in events:
            begin.record()
            loss,norm=graph(batch)
            end.record()
        torch.cuda.synchronize()
        samples=[a.elapsed_time(b) for a,b in events]
        print(json.dumps(dict(variant=variant,ms=median(samples),samples=samples,alloc=torch.cuda.max_memory_allocated()/2**30,
            reserve=torch.cuda.max_memory_reserved()/2**30,captures=graph.capture_count,breaks=sum(counters["graph_break"].values()),
            finite=bool(torch.isfinite(loss)&torch.isfinite(norm)),compile_s=seconds)),flush=True)
        from torch.profiler import profile, ProfilerActivity
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
            graph(batch)
            torch.cuda.synchronize()
        all_kernels=[(e.name,e.time_range.elapsed_us()/1000) for e in trace.events() if e.device_type==torch.autograd.DeviceType.CUDA]
        print(json.dumps(dict(total_kernel_ms=sum(t for _,t in all_kernels),scans=all_kernels)),flush=True)
    finally:
        graph.graph.reset()

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("case",choices=("stability","replay","gradient"))
    parser.add_argument("variant")
    parser.add_argument("--dataset-root",default="/home/qai/data/ImageNet100_ext4/train")
    parser.add_argument("--training-caps", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--aggressive-fusion", action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.case=="stability":
        stability(args.variant,args.dataset_root,args.training_caps)
    elif args.case=="replay":
        replay(args.variant,args.diagnostic,args.aggressive_fusion)
    else:
        gradients(args.variant,torch.device("cuda:0"),True)
