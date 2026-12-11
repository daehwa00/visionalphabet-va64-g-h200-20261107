"""Run the matched two-stage H200 language-model comparison."""

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
from torch._dynamo.utils import counters
from torch.nn import functional as F

from h200.saturation.telemetry import AuditStopped, encode, redact
from scripts.lm_bench.train_lm import TokenStream

from .audit import audit
from .candidate import MODELS, build, load_manifest, logits, optimizer, parameter_counts
from .telemetry import RUN_ID, observer_for
from .tokenize import verify_manifest

SEED = 501
LENGTHS = (1024, 2048, 4096, 8192, 16384)
BENCH_LENGTHS = (2048, 4096, 8192)
BENCH_BATCHES = (16, 32)
TRAIN_LENGTH = 2048
VAL_TARGETS = 1_048_576
FINAL_TARGETS = 2_097_152
AUDIT_TARGETS = 131_072
GIB = 2**30


def publish(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(encode(data) + b"\n")
    tmp.replace(path)


def hardware():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one scheduler-assigned GPU")
    device = torch.device("cuda:0")
    info = torch.cuda.get_device_properties(device)
    if (info.major, info.minor) != (9, 0) or "H200 NVL" not in info.name or info.total_memory/GIB < 130:
        raise RuntimeError(f"Expected Whole H200 NVL, got {info.name}")
    return device, dict(device=info.name, compute_capability=[info.major, info.minor],
                        memory_gib=info.total_memory/GIB, torch_version=torch.__version__,
                        cuda_version=torch.version.cuda)


def checked_graphs():
    breaks = sum(counters["graph_break"].values())
    if breaks:
        raise RuntimeError(f"Observed {breaks} Dynamo graph breaks")
    return breaks


def prepare_model(name, size, selected, device, *, smoke=False):
    torch.manual_seed(SEED)
    model, config = build(name, size, selected, smoke=smoke)
    if name=="alphabet_lm" and device.type=="cuda":
        model.prepare_cuda()
    return model.to(device), config


def loss_for(model, x, y, targets=None):
    values = logits(model,x)
    return F.cross_entropy(values.reshape(-1, values.shape[-1])[:targets].float(), y.reshape(-1)[:targets])


def compile_loss(model, device):
    def run(x, y, targets):
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            return loss_for(model, x, y, targets)
    return torch.compile(run,backend="inductor" if device.type=="cuda" else "eager",fullgraph=True)


def synchronize(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def update(compiled, optim, params, x, y, microbatch, targets=None):
    optim.zero_grad(set_to_none=True)
    total = torch.zeros((),device=x.device)
    count = x.numel() if targets is None else targets
    remaining = count
    for left, right in zip(x.split(microbatch), y.split(microbatch), strict=True):
        active = min(remaining, left.numel())
        loss = compiled(left, right, None if active == left.numel() else active)
        fraction = active / count
        remaining -= active
        (fraction*loss).backward()
        total += loss.detach()*fraction
    norm = torch.nn.utils.clip_grad_norm_(params,1.,foreach=True,error_if_nonfinite=True)
    optim.step()
    measured = float(total),float(norm)
    if not all(math.isfinite(v) for v in measured):
        raise FloatingPointError("Nonfinite update")
    return measured


def training_batch(stream, targets, length):
    if targets % length == 0:
        return stream.take(targets // length, length)
    # Populate the one incomplete sequence without wrapping the ordered corpus.
    padding = (-targets) % length
    return tuple(F.pad(t.flatten(), (0, padding)).reshape(-1, length) for t in stream.take(1, targets))


@torch.inference_mode()
def evaluate(model, stream, length, targets, device, check_stop):
    if targets % length:
        raise ValueError("The fixed validation prefix must contain whole sequences")
    model.eval()
    total, used = 0., 0
    max_batch=max(1,4096//length)
    iterations = 0
    while used < targets:
        if iterations % 32 == 0:
            check_stop()
        count = min(max_batch,(targets-used)//length)
        x,y=map(lambda t:t.to(device),stream.take(count,length))
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            loss=float(loss_for(model,x,y))
        total+=loss*count*length
        used+=count*length
        iterations+=1
    mean=total/used
    if not math.isfinite(mean):
        raise FloatingPointError("Nonfinite validation loss")
    return dict(length=length,targets=used,ce=mean,ppl=math.exp(mean))


def checkpoint(path, model, optim, step, stream, contract, metadata):
    pending=path.with_suffix(".partial")
    payload=dict(model=model.state_dict(), optimizer=optim.state_dict(), step=step,
                 cursor=(stream.index,stream.position), contract=contract, metadata=metadata,
                 cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())
    torch.save(payload,pending)
    pending.replace(path)


def resume(path, model, optim, stream, contract, steps):
    if not path.exists():
        return 0
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if saved["contract"]!=contract or not 0 <= saved["step"] <= steps:
        raise RuntimeError("Checkpoint commit, data, or schedule mismatch")
    model.load_state_dict(saved["model"],strict=True)
    optim.load_state_dict(saved["optimizer"])
    stream.index,stream.position=saved["cursor"]
    torch.set_rng_state(saved["cpu_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"])
    return saved["step"]


def train(name, args, selected, device, observer, manifest_digest, *, smoke=False):
    report=lambda event,row:observer.report(event,dict(model=name,**row))
    length = 8 if smoke else TRAIN_LENGTH
    train_targets = 16 if smoke else args.tokens_per_update
    batch = train_targets//length
    microbatch = 2 if smoke else args.microbatch
    budget = 29 if smoke else args.train_tokens
    steps = math.ceil(budget / train_targets)
    warmup=min(150,steps)
    model,config=prepare_model(name,args.size,selected,device,smoke=smoke)
    opt=optimizer(model)
    params=tuple(model.parameters())
    stream=TokenStream(args.data,"train")
    root=args.output/name
    contract=dict(commit=os.environ.get("H200_LM_COMMIT"),candidate=selected,
                  corpus=manifest_digest,seed=SEED,length=length,tokens_per_update=train_targets,
                  microbatch=microbatch,steps=steps,train_tokens=budget)
    if not smoke:
        root.mkdir(exist_ok=True)
    path=root/"latest.pt"
    start=0 if smoke else resume(path,model,opt,stream,contract,steps)
    report("stage_started",dict(config=config,parameters=sum(p.numel() for p in params),
            start_step=start,steps=steps,length=length,batch=batch,microbatch=microbatch,
            tokens_per_update=train_targets,supervised_tokens=budget,
            activation_checkpointing=False,fused_adamw=device.type=="cuda"))
    counters.clear()
    compiled=compile_loss(model,device)
    summaries={}
    interval=1 if smoke else args.eval_every
    val_targets=32 if smoke else VAL_TARGETS
    if start==0:
        report("validation",dict(step=0,**evaluate(model,TokenStream(args.data,"validation"),
                     length,val_targets,device,observer.check_stop)))
    for step in range(start+1,steps+1):
        if step==start+1 or step%25==0:
            observer.check_stop()
        model.train()
        scale=step/warmup if step<=warmup else 0.1+0.9*(1+math.cos(
            math.pi*(step-warmup)/max(1,steps-warmup)))/2
        for group in opt.param_groups:
            group["lr"]=6e-4*scale
        consumed = min(step * train_targets, budget)
        targets = consumed - (step - 1) * train_targets
        pair = [value.to(device) for value in training_batch(stream, targets, length)]
        synchronize(device)
        begin=time.perf_counter()
        loss,norm=update(compiled,opt,params,*pair,microbatch,targets)
        synchronize(device)
        elapsed=time.perf_counter()-begin
        metrics=dict(step=step,tokens=consumed,loss=loss,grad_norm=norm,lr=6e-4*scale,
                     tokens_per_second=targets/elapsed,graph_breaks=checked_graphs(),
                     includes_compile=step==start+1)
        if step==start+1 or step==10 or step%25==0 or step==steps:
            report("train",metrics)
        if step%interval==0 or step==steps:
            report("validation",dict(step=step,**evaluate(model,TokenStream(args.data,"validation"),
                         length,val_targets,device,observer.check_stop)))
            if not smoke:
                checkpoint(path,model,opt,step,stream,contract,metrics)
    del compiled,opt
    torch._dynamo.reset()
    gc.collect()
    if device.type=="cuda":
        torch.cuda.empty_cache()
    lengths=(4,8,16,32,64) if smoke else LENGTHS
    for size in lengths:
        final=evaluate(model,TokenStream(args.data,"validation"),size,
                       64 if smoke else FINAL_TARGETS,device,observer.check_stop)
        summaries[size]=final
        report("length_extrapolation",dict(step=steps,**final))
    aud_stream=TokenStream(args.data,"validation")
    aud_count=2 if smoke else AUDIT_TARGETS//TRAIN_LENGTH
    def batches():
        for i in range(aud_count):
            if i%8==0:
                observer.check_stop()
            yield aud_stream.take(1,length)[0].to(device)

    audited=audit(model,name,batches(),report)
    report("stage_complete",dict(steps=steps,supervised_tokens=budget,audited_layers=len(audited)))
    if not smoke:
        publish(root/"evaluation.json",dict(model=name,length_extrapolation=summaries,audit=audited,contract=contract))
    return summaries


def benchmark(name,size,candidate,batch,length):
    device,_=hardware()
    selected=load_manifest(candidate,size)
    model,_=prepare_model(name,size,selected,device)
    opt=optimizer(model)
    params=tuple(model.parameters())
    counters.clear()
    torch.cuda.reset_peak_memory_stats()
    compiled=compile_loss(model,device)
    x=torch.randint(0,50257,(batch,length),device=device)
    y=torch.randint_like(x,50257)
    for _ in range(5):
        update(compiled,opt,params,x,y,batch)
    synchronize(device)
    elapsed=[]
    for _ in range(25):
        start=time.perf_counter()
        update(compiled,opt,params,x,y,batch)
        synchronize(device)
        elapsed.append(time.perf_counter()-start)
    median=statistics.median(elapsed)
    return dict(model=name,batch=batch,length=length,warmups=5,replays=25,median_ms=median*1000,
                tokens_per_second=batch*length/median,graph_breaks=checked_graphs(),
                peak_alloc_gib=torch.cuda.max_memory_allocated()/GIB,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/GIB,
                activation_checkpointing=False, arch="sm_90")


def run_benchmarks(args,observer):
    result=args.output/"benchmark-active.json"
    complete, ooms = [], []
    for name in MODELS:
        for length in BENCH_LENGTHS:
            for batch in BENCH_BATCHES:
                observer.check_stop()
                result.unlink(missing_ok=True)
                row=dict(model=name,batch=batch,length=length,activation_checkpointing=False,arch="sm_90")
                observer.report("benchmark_started",row)
                cmd=[sys.executable,"-m","h200.lm_suite.suite","--benchmark",name,args.size,
                     str(args.candidate),str(batch),str(length),str(result)]
                run=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
                if run.returncode:
                    if run.returncode==42:
                        ooms.append(row)
                        observer.report("benchmark_oom", dict(row, graph_breaks=0))
                        continue
                    raise RuntimeError(redact(run.stdout[-1800:]))
                measured=json.loads(result.read_text())
                complete.append(measured)
                observer.report("benchmark_complete",measured)
    result.unlink(missing_ok=True)
    publish(args.output/"benchmarks.json", dict(completed=complete, ooms=ooms))
    observer.report("stage0_complete", dict(completed=len(complete), ooms=len(ooms), requested=12))


def main():
    if sys.argv[1:2]==["--benchmark"]:
        name,size,candidate,batch,length,out=sys.argv[2:]
        try:
            row=benchmark(name,size,candidate,int(batch),int(length))
        except Exception as error:
            cause=error
            while cause:
                if isinstance(cause,torch.cuda.OutOfMemoryError):
                    checked_graphs()
                    raise SystemExit(42) from error
                cause=cause.__cause__
            raise
        publish(Path(out),row)
        return
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--size",choices=("125m","350m"),default="125m")
    p.add_argument("--train-tokens",type=int,default=1_000_000_000)
    p.add_argument("--tokens-per-update",type=int,choices=(131072,262144),default=262144)
    p.add_argument("--microbatch",type=int,default=8)
    p.add_argument("--eval-every",type=int,default=250)
    args=p.parse_args()
    args.output=args.output.resolve()
    args.data=args.data.resolve()
    output_roots = (Path("/app/output"), Path("/app/scratch") / RUN_ID / "output")
    if not any(args.output.is_relative_to(root) for root in output_roots) or not args.data.is_relative_to(Path("/app/scratch")):
        p.error("Use the pod output mount or dedicated scratch fallback for results and /app/scratch for data")
    if not 1_000_000_000<=args.train_tokens<=2_000_000_000 or args.eval_every<1:
        p.error("Invalid corpus budget or validation interval")
    batch=args.tokens_per_update//TRAIN_LENGTH
    if args.microbatch<1 or batch%args.microbatch:
        p.error("Microbatch must divide the logical update batch")
    args.output.mkdir(parents=True,exist_ok=True)
    path=args.output/"events.jsonl"
    observer = observer_for(path)
    try:
        observer.check_stop()
        device,info=hardware()
        torch.set_float32_matmul_precision("highest")
        selected=load_manifest(args.candidate,args.size)
        counts=parameter_counts(args.size,selected)
        if args.size == "125m" and counts != {"alphabet_lm": 123_361_536, "llama": 123_587_328}:
            raise RuntimeError(f"The 125M parameter contract changed: {counts}")
        if abs(counts["alphabet_lm"]/counts["llama"]-1) >= .05:
            raise RuntimeError("The candidate and Llama parameter counts differ by at least 5%")
        manifest=verify_manifest(args.data,args.train_tokens,lookahead=1)
        digest=hashlib.sha256(encode(manifest)).hexdigest()
        observer.report("started",dict(commit=os.environ["H200_LM_COMMIT"],candidate=selected,
                        preset=args.size,parameters=counts,**info))
        observer.report("dataset_verified",dict(revision=manifest["revision"],validation_tokens=10_000_000,
                        train_tokens=args.train_tokens,shard_manifest_sha256=digest))
        run_benchmarks(args,observer)
        for name in MODELS:
            observer.check_stop()
            train(name,args,selected,device,observer,digest)
        observer.report("suite_complete",dict(training_stages=2))
    except AuditStopped:
        observer.report("stopped",{})
    except Exception as error:
        observer.report("error",dict(error_type=type(error).__name__,message=redact(str(error))[:1400]))
        raise


if __name__=="__main__":
    main()
