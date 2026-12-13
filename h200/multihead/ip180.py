import sys,os,time,math,json,shutil,base64,zlib
from pathlib import Path
from urllib.request import urlopen,Request
import queue,threading
cfg=sys.argv[1]
clock=time.monotonic
root=Path('/app/data/ImageNet-2012')
out={'config':cfg,'revision':os.environ['VA_REVISION'],'epochs':[]}
q=queue.Queue()
stopped=threading.Event()
stop_url=os.environ.get('H200_KILL_SWITCH_URL','https://raw.githubusercontent.com/daehwa00/visionalphabet-va64-g-h200-20261107/h200/ip180/h200/multihead/STOP')
def poll_stop():
    try:
        separator='&' if '?' in stop_url else '?'
        req=Request(f'{stop_url}{separator}t={time.time_ns()}',headers={'Cache-Control':'no-cache'})
        with urlopen(req,timeout=5) as response:
            body=response.read(8193)
            if response.status==200 and len(body)<=8192 and any(line.strip()==b'STOP' for line in body.splitlines()):
                stopped.set()
    except Exception as exc:
        print('STOP check unavailable',type(exc).__name__,flush=True)

def observe_stop():
    while not stopped.wait(30):
        poll_stop()

def check_stop():
    if stopped.is_set():
        raise SystemExit('Requested stop')

def send():
    while True:
        try:
            with urlopen(Request(os.environ['HP_URL'],data=q.get(),headers={'Content-Type':'application/json'}),timeout=4) as response:
                response.read(10)
        except Exception:
            pass

def event(**kw):
    check_stop()
    Path('heartbeat').touch()
    if os.environ.get('HP_URL'):q.put(json.dumps(dict(config=cfg,at=int(time.time()),**kw),allow_nan=False).encode())

def receipt():
    data=json.dumps(out,separators=(',',':'),allow_nan=False).encode()
    print('HP30='+base64.b64encode(zlib.compress(data,9)).decode(),flush=True)

def run():
    import torch,numpy as np
    import suite,recipe as r,evaluation as ev,imagenet100_data_runtime as data
    from architecture import early_blocks,late_blocks
    from alphabet.image_layers import fold_terminal_rms_for_inference
    from torch.nn import functional as F
    device=suite.configure_runtime()
    p=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and 'H200 NVL' in p.name and p.total_memory>130*2**30
    assert '/pico/' in data.__file__
    torch.manual_seed(501)
    import hp_spills
    aot=hp_spills.native()
    out['parity']=json.loads(Path("parity.json").read_text())
    out['free_gib']=shutil.disk_usage('.').free/2**30
    r.BATCH=256
    r.PEAK_LR,wd,mag,r.MIXUP_ALPHA,r.CUTMIX_ALPHA=.0025*math.sqrt(r.BATCH/1024),.035,5,.2,0.
    r.TRAIN_IMAGES=ev.TRAIN_IMAGES=1281167
    r.VAL_IMAGES=ev.golden.VAL_IMAGES=50000
    r.STEPS=r.TRAIN_IMAGES//r.BATCH
    r.WARMUP,r.EPOCHS,r.MIX_PROB,r.SWITCH_PROB=2,16,.5,0.
    model=r.build('VA-V10-Nano12',device,classes=1000).train()
    opt=r.build_optimizer(model)
    calls=0
    def audit():
        nonlocal calls
        calls+=1
        if calls==2:
            assert not torch.cuda.is_current_stream_capturing()
            named=dict(model.named_parameters())
            missing=[k for k,p in named.items() if p.grad is None]
            assert not missing,missing
            norms=torch.stack(torch._foreach_norm([p.grad for p in named.values()],float('inf')))
            bad=[k for k,v in zip(named,norms.tolist()) if not math.isfinite(v) or v<=0]
            out['grad_check']=dict(backward=2,tensors=len(named),bad=bad)
            assert not bad,bad
    original_step=suite.make_step
    def checked_step(optimizer,params,runtime):
        step=original_step(optimizer,params,runtime)
        def checked(batch):
            result=step(batch)
            if calls<2:
                audit()
            return result
        return checked
    suite.make_step=checked_step
    for g in opt.param_groups:
        if g['name']=='standard':g['weight_decay']=wd
    params=sum(t.numel() for t in model.parameters())
    def controls():
        stats={}
        for tag,b,*_ in [*early_blocks(model),*late_blocks(model)]:
            c=b.v8_controls
            k=2*c.kappa_raw.detach().double().sigmoid()
            g=F.softplus(c.gamma_raw.detach().double())
            phi=c.phi.detach().double()
            stats[tag]=dict(k=k.tolist(),g=g.tolist(),phi=phi.tolist())
        return stats
    def axial(x):
        return float(abs(np.exp(2j*np.asarray(x)).mean()))
    init=controls()
    out['initial_R']={name:axial(v['phi']) for name,v in init.items()}
    assert len(init)==12 and max(out['initial_R'].values())<1e-6
    stages=[['S1'],['stage1','S2'],['stage2']+['S3.'+str(i) for i in range(1,6)],['stage3','S4.1','S4.2']]
    assert set(sum(stages,[]))==set(init)
    def audit_final():
        final=controls()
        result={}
        for i,names in enumerate(stages,1):
            def pool(key,src=final):
                return np.array(sum([src[n][key] for n in names],[]))
            def stats(x):
                return dict(mean=float(x.mean()),std=float(x.std()),min=float(x.min()),max=float(x.max()))
            k,g=pool('k'),pool('g')
            coupled=1/np.tan(np.arccos(1-k)/2)
            result[f'S{i}']=dict(blocks=names,heads=len(k),kappa=stats(k),above_one=int(sum(k>1)),fraction_gt_one=float((k>1).mean()),gain=stats(g),coupled=stats(coupled),gap=stats(g-coupled),mae=float(abs(g-coupled).mean()),initial_R=axial(pool('phi',init)),final_R=axial(pool('phi')))
        return result
    out['epsilon']=1e-4
    assert sum(len(v['k']) for v in init.values())==288
    assert len(list(model.parameters()))==364
    assert params==2701896 and len(list(early_blocks(model)))+len(list(late_blocks(model)))==12,params
    assert all(t.dtype==torch.float32 for t in model.parameters())
    assert {id(t) for t in model.parameters()}=={id(t) for g in opt.param_groups for t in g['params']}
    assert all(g['fused'] for g in opt.param_groups) and not any('model_ema' in n for n in sys.modules)
    workers=8
    gib=2**30
    out.update(gpu=p.name,vram=p.total_memory/gib,shm_free=shutil.disk_usage('/dev/shm').free/gib,
      workers=workers,params=params,batch=r.BATCH,peak=r.PEAK_LR,wd=wd,ra=mag,mix=r.MIXUP_ALPHA,cut=r.CUTMIX_ALPHA,
      optimizer=type(opt).__name__,steps=r.STEPS,torch=torch.__version__)
    event(stage='model',params=params)
    train,val=data.loaders(root,batch_size=r.BATCH,workers=workers,training_generator=torch.Generator().manual_seed(501),
        validation_batch_size=128,isolated_validation=True,val_persistent_workers=True,prefetch_factor=1,
        fast_gpu_augment=True,tensor_crop=True,compact_manifest=True,clean_loader_workers=True,
        randaugment_magnitude=mag,randaugment_num_ops=2,rrc_scale_min=.2,random_erasing_prob=0.,
        gpu_randaugment=True,chunk_training_batches=True)
    out.update(chunk=train.batch_size,train=len(train.dataset),val=len(val.dataset))
    assert train.persistent_workers and (len(train.dataset),len(val.dataset),len(train.dataset.classes))==(1281167,50000,1000)
    event(stage='loaded',chunk=train.batch_size)
    def score(logits,y):
        hits=logits.topk(5,1).indices.eq(y[:,None])
        assert len(y)==50000
        probs=logits.float().softmax(1)
        conf,pred=probs.max(1)
        bins=(conf*15).ceil().long().sub(1).clamp(0,14)
        ece=torch.zeros(15,device=conf.device).scatter_add_(0,bins,conf-pred.eq(y).float()).abs().sum()/len(y)
        return dict(n=len(y),ece15=float(ece),mean_true_prob=float(probs.gather(1,y[:,None]).mean()),top1=int(hits[:,0].sum())/500,top5=int(hits.any(1).sum())/500,ce=float(F.cross_entropy(logits,y)))
    @torch.no_grad()
    def final():
        ev.CLEAN_WORKERS=min(workers,16)
        def check(ds,split):
            assert len(ds)==1281167 and ds.classes==train.dataset.classes and split=='train'
        ev.check_manifest=check
        rms=ev.freeze_full_dataset_rms(model,root,device,lambda:event(stage='rms'),128)
        out['clean']=rms
        fold_terminal_rms_for_inference(model)
        z,y=ev.collect_validation(model,val,device,lambda:event(stage='fold'))
        out.update(folded=score(z,y))
    weight,ls=r.graph_scalars(device)
    ls.fill_(.05)
    graph=None
    for epoch in range(1,17):
        seed=501+10000*epoch
        train.sampler.generator.manual_seed(seed)
        torch.manual_seed(seed+1)
        decisions=np.random.default_rng(seed+2)
        perm=torch.Generator(device=device).manual_seed(seed+3)
        model.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        totals=torch.zeros(3,device=device)
        wait=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(r.STEPS)]
        end=[torch.cuda.Event(enable_timing=True) for _ in wait]
        compile_s=0.
        t=clock()
        batches=iter(data.device_batches(train,device,channels_last=True))
        for i,(a,b) in enumerate(wait):
            a.record()
            x,y=next(batches)
            b.record()
            lr=r.learning_rate((epoch-1)*r.STEPS+i)
            suite.update_lrs(opt,lr)
            batch=r.graph_batch(x,y,decisions,perm,True,weight,ls)
            if graph is None:
                event(stage='compile')
                hp_spills.start()
                suite.counters.clear()
                graph,compile_s=suite.capture(model,opt,batch)
                assert graph.capture_count==1 and not sum(suite.counters["graph_break"].values())
                suite.make_step=original_step
                assert calls>=2 and out['grad_check']['bad']==[]
                out['graph_breaks']=0
                gate=clock()
                out['sm90']=hp_spills.finish(aot)
                audit_s=clock()-gate
                out.update(compile_s=compile_s,captures=graph.capture_count,audit_s=audit_s)
                print('sm90 preflight',out['sm90'],flush=True)
                event(stage='model',params=params,grads=out['grad_check']['tensors'],captures=graph.capture_count,breaks=0,entries=out['sm90']['entries'],spills=0)
                check_stop()
                compile_s+=audit_s
            loss,norm=graph(batch)
            end[i].record()
            totals[0].add_(loss)
            totals[1].add_(norm)
            totals[2].copy_(torch.maximum(totals[2],norm))
            if i%100==0:
                assert torch.isfinite(totals).all(),(epoch,i)
                event(stage='train',epoch=epoch,step=i+1,loss=float(totals[0])/(i+1),free=shutil.disk_usage('/dev/shm').free/gib)
        assert next(batches,None) is None
        torch.cuda.synchronize()
        seconds=clock()-t-compile_s
        loss,grad,peak=totals.tolist()
        assert math.isfinite(loss+grad+peak)
        row=dict(epoch=epoch,lr=lr,seconds=seconds,ips=r.STEPS*r.BATCH/seconds,
            wait_pct=sum(a.elapsed_time(b) for a,b in wait)/10/seconds,loss=loss/r.STEPS,
            grad_mean=grad/r.STEPS,grad_max=peak,alloc=torch.cuda.max_memory_allocated()/gib,reserved=torch.cuda.max_memory_reserved()/gib)
        row['gpu_ms']=sum(wait[j][1].elapsed_time(end[j]) for j in range(100,r.STEPS))/(r.STEPS-100)
        row['gpu_ips']=256000/row['gpu_ms']
        out['graph_breaks']=sum(suite.counters['graph_break'].values())
        out['epochs'].append(row)
        if True:
            row.update(score(*ev.collect_validation(model,val,device,lambda:event(stage='validation',epoch=epoch))))
        event(stage='epoch',**row)
        print('epoch',epoch,round(seconds,1),row.get('top1'),flush=True)
    out["audit"]=audit_final()
    graph.graph.reset()
    del graph,batch,x,y
    opt.zero_grad(set_to_none=True)
    data.close_persistent_loader(train)
    torch.cuda.empty_cache()
    final()
    assert out['graph_breaks']==0 and lr==1e-6 and r.STEPS==5004
    out['complete']=True

if __name__=='__main__':
    threading.Thread(target=observe_stop,daemon=True).start()
    if os.environ.get('HP_URL'):threading.Thread(target=send,daemon=True).start()
    event(stage='start')
    try:
        poll_stop()
        check_stop()
        run()
    except SystemExit:
        if not stopped.is_set():
            raise
        out['stopped']=True
        print('Stopped at a safe batch boundary',flush=True)
    finally:
        receipt()
