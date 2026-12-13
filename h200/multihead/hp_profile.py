"""Measure independent, discarded graph replays after final RAW scoring."""
import re,subprocess,time,threading
import torch
from torch.profiler import profile,ProfilerActivity

def device_breakdown(trace,n,window):
    events=sorted((e.time_range.start/1000,e.time_range.end/1000,e.name) for e in trace.events()
        if e.device_type==torch.autograd.DeviceType.CUDA and e.time_range.end>e.time_range.start)
    if not events:
        return dict(unavailable='no CUDA activity returned')
    part={'early':0.,'late':0.,'other':0.}
    last='other'
    begin=frontier=events[0][0]
    active=0.
    for a,b,name in events:
        group='other'
        match=re.search(r'serial_(?:forward|backward|drive_reduce|export)<\s*(\d+)',name)
        if match:group='early' if int(match[1]) in (28,56) else 'late'
        elif 'serial_collapse' in name or 'vertical_readout' in name:group='early'
        elif 'serial_query_reduce' in name:group='late'
        elif 'serial_reduce' in name:group=last
        if group!='other':last=group
        part[group]+=(b-a)/n
        active+=max(0.,b-max(a,frontier))
        frontier=max(frontier,b)
    span=frontier-begin
    return dict(**part,activities=len(events),steps=n,active_ms=active/n,active_pct=active*100/span,
        gap_ms=(span-active)/n,span_ms=span/n,event_ms=window/n,overlap_ms=sum(part.values())-active/n)

def timed(step,n,check):
    stream=torch.cuda
    ev=lambda:stream.Event(enable_timing=True)
    pairs=[(ev(),ev()) for _ in range(n)]
    a,b=ev(),ev()
    stream.synchronize()
    t=time.perf_counter()
    a.record()
    for start,end in pairs:
        check()
        loss,norm=step(start,end)
    b.record()
    stream.synchronize()
    seconds=time.perf_counter()-t
    assert torch.isfinite(loss) and torch.isfinite(norm)
    gpu=a.elapsed_time(b)/n
    wait=sum(start.elapsed_time(end) for start,end in pairs)/n
    return dict(steps=n,step_ms=gpu,ips=2048000/gpu,wall_ms=1000*seconds/n,wait_ms=wait,wait_pct=100*wait/gpu)

def trace_step(step,n,check):
    torch.cuda.synchronize()
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as trace:
        a.record()
        for _ in range(n):
            check()
            step(None,None)
        b.record()
        torch.cuda.synchronize()
    return device_breakdown(trace,n,a.elapsed_time(b))

def start_smi():
    query='utilization.gpu,utilization.memory,power.draw,power.limit,clocks.current.sm,memory.used,memory.total'
    lines=[]
    def sample():
        t=time.monotonic()
        for i in range(10):
            time.sleep(max(0.,t+i-time.monotonic()))
            try:
                line=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu='+query,'--format=csv,noheader,nounits'],text=True,timeout=2)
                lines.append(line.strip())
            except (OSError,subprocess.SubprocessError):
                pass
    worker=threading.Thread(target=sample,daemon=True)
    worker.start()
    return worker,lines

def stop_smi(proc):
    worker,lines=proc
    worker.join(12)
    text='\n'.join(lines)
    keys='gpu_pct mem_pct power_w limit_w sm_mhz used_mib total_mib'.split()
    out=[]
    for line in text.splitlines()[:10]:
        values=line.split(',')
        if len(values)!=len(keys):continue
        row={}
        for k,v in zip(keys,values):
            try:row[k]=float(v)
            except ValueError:row[k]=None
        out.append(row)
    return out

def measure(model,opt,graph,train,device,recipe,data,check):
    import numpy as np
    model.train()
    torch.cuda.synchronize()
    state=list(model.parameters())+list(model.buffers())+[p.grad for p in model.parameters() if p.grad is not None]
    state.extend(t for s in opt.state.values() for t in s.values() if isinstance(t,torch.Tensor))
    saved=[(t,t.detach().clone()) for t in dict.fromkeys(state)]
    @torch.no_grad()
    def restore():
        for t,orig in saved:t.copy_(orig)
        torch.cuda.synchronize()
    result={}
    try:
        weight,smoothing=recipe.graph_scalars(device)
        smoothing.fill_(float(graph.batch[-1]))
        weight.fill_(1.)
        img=torch.empty((2048,3,224,224),device=device,memory_format=torch.channels_last).normal_()
        labels=torch.arange(2048,device=device)%1000
        def synthetic(a,b):
            if a is not None:a.record();b.record()
            return graph((img,labels,labels,weight,smoothing))
        for _ in range(5):synthetic(None,None)
        result['synthetic']=timed(synthetic,25,check)
        result['synthetic']['wait_ms']=result['synthetic']['wait_pct']=0.
        result['synthetic_trace']=trace_step(synthetic,3,check)
        restore()
        del img,labels
        train.sampler.generator.manual_seed(310501)
        batches=iter(data.device_batches(train,device,channels_last=True))
        decisions=np.random.default_rng(310503)
        perm=torch.Generator(device=device).manual_seed(310504)
        def real(a,b):
            if a is not None:a.record()
            x,y=next(batches)
            if b is not None:b.record()
            return graph(recipe.graph_batch(x,y,decisions,perm,True,weight,smoothing))
        for _ in range(12):
            check()
            real(None,None)
        proc=start_smi()
        try:
            result['real']=timed(real,40,check)
        finally:
            result['smi']=stop_smi(proc)
        result['real_trace']=trace_step(real,5,check)
        batches.close()
    finally:
        restore()
        model.eval()
    result['restored']=all(torch.equal(t,original) for t,original in saved)
    assert result['restored']
    return result
