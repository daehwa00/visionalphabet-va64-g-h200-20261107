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
stop_url=os.environ.get('H200_KILL_SWITCH_URL','https://raw.githubusercontent.com/daehwa00/visionalphabet-va64-g-h200-20261107/h200/liteH13/h200/multihead/STOP')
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
    q.put(json.dumps(dict(config=cfg,at=int(time.time()),**kw),allow_nan=False).encode())

def receipt():
    data=json.dumps(out,separators=(',',':'),allow_nan=False).encode()
    print('HP30='+base64.b64encode(zlib.compress(data,9)).decode(),flush=True)

def run():
    import torch,numpy as np
    import suite,recipe as r,evaluation as ev,imagenet100_data_runtime as data
    from architecture import early_blocks,late_blocks
    from v8_backbone import NANO,block_coefficients
    from alphabet.image_layers import fold_terminal_rms_for_inference
    from torch.nn import functional as F
    device=suite.configure_runtime()
    p=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and 'H200 NVL' in p.name and p.total_memory>130*2**30
    assert '/pico/' in data.__file__
    torch.manual_seed(501)
    spec=json.loads(Path(__file__).with_name('hp_trials.json').read_text())[cfg]
    out['recipe']=spec
    r.BATCH=2048
    r.PEAK_LR,wd,mag,r.MIXUP_ALPHA,r.CUTMIX_ALPHA=[spec[k] for k in ('peak','wd','mag','mix','cut')]
    last=spec['epochs']
    assert 20<=last<=30 and 0<spec['warmup']<=20
    assert (spec['switch']==0 or r.CUTMIX_ALPHA>0) and (spec['prob']==0 or r.MIXUP_ALPHA>0)
    r.TRAIN_IMAGES=ev.TRAIN_IMAGES=1281167
    r.VAL_IMAGES=ev.golden.VAL_IMAGES=50000
    r.STEPS=r.TRAIN_IMAGES//r.BATCH
    r.WARMUP,r.EPOCHS,r.MIX_PROB,r.SWITCH_PROB=spec['warmup'],600,spec['prob'],spec['switch']
    import hp_spills
    from va_nano_counts import count
    details=count(NANO,1000)
    assert details['parameters']==2714696
    out.update(model=NANO,channels=[64,96,128,160],hidden=[128,192,256,320],depth=[1,2,6,3],input_depth=[2,2,6,2])
    aot=hp_spills.native()
    model=r.build(NANO,device,classes=1000).train()
    assert [sum(b['D']==d for b in details['blocks'].values() if 'D' in b) for d in (64,96,128,160)]==out['depth']
    assert sum(t.numel() for t in model.parameters())==2714696
    removed={}
    for name,m in model.named_modules():
        if hasattr(m,'channel_cayley_raw'):
            m.register_buffer('lite_delta',m.channel_cayley_raw.new_zeros((32,4,4)),persistent=False)
        if hasattr(m,'bogoliubov_re'):
            m.register_buffer('lite_one',torch.ones_like(m.bogoliubov_re),persistent=False)
            m.register_buffer('lite_zero',torch.zeros_like(m.bogoliubov_re),persistent=False)
        for k in ('channel_cayley_raw','bogoliubov_re','bogoliubov_im'):
            if k in m._parameters:
                removed[name+'.'+k]=getattr(m,k).numel()
                delattr(m,k)
    out['removed']=removed
    assert len(removed)==31 and sum(v for k,v in removed.items() if k.endswith('channel_cayley_raw'))==3584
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
    assert params==2701896==2714696-sum(removed.values()) and len(list(early_blocks(model)))+len(list(late_blocks(model)))==12,params
    assert all(t.dtype==torch.float32 for t in model.parameters())
    assert {id(t) for t in model.parameters()}=={id(t) for g in opt.param_groups for t in g['params']}
    assert all(g['fused'] for g in opt.param_groups) and not any('model_ema' in n for n in sys.modules)
    workers=max(1,min(32,len(os.sched_getaffinity(0))-2))
    gib=2**30
    out.update(gpu=p.name,vram=p.total_memory/gib,shm_free=shutil.disk_usage('/dev/shm').free/gib,
      workers=workers,params=params,batch=r.BATCH,peak=r.PEAK_LR,wd=wd,ra=mag,mix=r.MIXUP_ALPHA,cut=r.CUTMIX_ALPHA,
      optimizer=type(opt).__name__,steps=r.STEPS,torch=torch.__version__)
    event(stage='model',params=params)
    train,val=data.loaders(root,batch_size=r.BATCH,workers=workers,training_generator=torch.Generator().manual_seed(501),
        validation_batch_size=128,isolated_validation=True,val_persistent_workers=True,prefetch_factor=2,
        fast_gpu_augment=True,tensor_crop=True,compact_manifest=True,clean_loader_workers=True,
        randaugment_magnitude=mag,randaugment_num_ops=2,rrc_scale_min=spec['rrc'],random_erasing_prob=spec['erase'],
        gpu_randaugment=True,chunk_training_batches=True)
    out.update(chunk=train.batch_size,train=len(train.dataset),val=len(val.dataset))
    assert train.persistent_workers and (len(train.dataset),len(val.dataset),len(train.dataset.classes))==(1281167,50000,1000)
    event(stage='loaded',chunk=train.batch_size)
    clean=ev.CompactImageFolder(root/'train',val.dataset.transform,val.dataset.loader,mapped=True)
    assert np.array_equal(clean.labels,train.dataset.labels)
    boundaries=np.searchsorted(clean.labels,np.arange(1001))
    rng=np.random.default_rng(501)
    indices=np.concatenate([rng.choice(np.arange(a,b),10,replace=False) for a,b in zip(boundaries[:-1],boundaries[1:])])
    probe=torch.utils.data.DataLoader(torch.utils.data.Subset(clean,indices.tolist()),batch_size=128,
        num_workers=4,multiprocessing_context=data.clean_worker_context(),pin_memory=True,persistent_workers=True,
        generator=torch.Generator().manual_seed(508),worker_init_fn=data.init_loader_worker)
    test_x,test_y=next(iter(probe))
    assert test_x.shape==(128,3,224,224) and test_y.shape==(128,)
    del test_x,test_y
    def score(logits,y):
        hits=logits.topk(5,1).indices.eq(y[:,None])
        p=logits.float().softmax(1)
        conf,pred=p.max(1)
        idx=(conf*15).ceil().long().sub(1).clamp(0,14)
        err=torch.zeros(15,device=p.device,dtype=torch.float64)
        err.scatter_add_(0,idx,(conf-pred.eq(y).float()).double())
        return dict(ece15=float(err.abs().sum()/len(y)),mean_true_probability=float(p.gather(1,y[:,None]).double().mean()),n=len(y),top1=int(hits[:,0].sum())*100/len(y),top5=int(hits.any(1).sum())*100/len(y),ce=float(F.cross_entropy(logits,y)))
    @torch.inference_mode()
    def clean_probe():
        model.eval()
        logits,targets=[],[]
        for x,y in data.device_batches(probe,device,channels_last=True):
            check_stop()
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits.append(model(x)[0])
            targets.append(y)
        z,y=torch.cat(logits),torch.cat(targets)
        assert z.dtype==torch.float32 and z.isfinite().all() and len(y)==10000
        return score(z,y)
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
    @torch.no_grad()
    def measure_raw(epoch):
        late=dict(late_blocks(model))
        axes=block_coefficients(late['S4.2'].pole_scan,(1,7,7,256))
        alpha=torch.cat([a[:,:8].flatten(0,1).norm(dim=-1) for a in axes])
        assert alpha.isfinite().all()
        out.update(alpha_gt98=float((alpha>.98).float().mean()),alpha_n=alpha.numel())
        layer=late['S4.1'].post_fusion
        original=layer._update
        squares=torch.zeros(2,dtype=torch.float64,device=device)
        def measure(x,n):
            y=original(x,n)
            squares[0].add_((y.float()-x.float()).square().sum(dtype=torch.float64))
            squares[1].add_(x.float().square().sum(dtype=torch.float64))
            return y
        layer._update=measure
        try:
            z,y=ev.collect_validation(model,val,device,lambda:event(stage='validation',epoch=epoch))
        finally:
            del layer._update
        out.update(swiglu=float((squares[0]/squares[1]).sqrt()))
        assert math.isfinite(out['swiglu']) and out['swiglu']>0
        res=score(z,y)
        out['epochs'][-1].update(res)
        train_score=clean_probe()
        diagnostics=dict(swiglu=out['swiglu'],alpha_gt98=out['alpha_gt98'],train=train_score,
            top1_gap=train_score['top1']-res['top1'],ce_gap=res['ce']-train_score['ce'])
        out.setdefault('diagnostics',{})[str(epoch)]=diagnostics
        return res
    weight,ls=r.graph_scalars(device)
    ls.fill_(spec['smooth'])
    graph=None
    for epoch in range(1,last+1):
        poll_stop()
        check_stop()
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
        compile_s=0.
        t=clock()
        batches=iter(data.device_batches(train,device,channels_last=True))
        for i,(a,b) in enumerate(wait):
            check_stop()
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
            totals[0].add_(loss)
            totals[1].add_(norm)
            totals[2].copy_(torch.maximum(totals[2],norm))
            if i%75==0:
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
        out['epochs'].append(row)
        if epoch in (10,20,last):
            row.update(measure_raw(epoch))
        elif epoch==10 or (cfg=='C' and epoch in (1,25)):
            row.update(score(*ev.collect_validation(model,val,device,lambda:event(stage='validation',epoch=epoch))))
        event(stage='epoch',**row)
        print('epoch',epoch,round(seconds,1),row.get('top1'),flush=True)
    if cfg=='C':
        import hp_profile
        event(stage='model',profile=1)
        with torch.random.fork_rng(devices=[device.index]):
            out['profile']=hp_profile.measure(model,opt,graph,train,device,r,data,check_stop)
    graph.graph.reset()
    del graph,batch,x,y
    opt.zero_grad(set_to_none=True)
    data.close_persistent_loader(train)
    torch.cuda.empty_cache()
    data.close_persistent_loader(probe)
    final()
    out['complete']=True

if __name__=='__main__':
    threading.Thread(target=observe_stop,daemon=True).start()
    threading.Thread(target=send,daemon=True).start()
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
