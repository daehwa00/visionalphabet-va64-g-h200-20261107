"""Independently qualify boundary changes, or certify a pinned selected source tree."""
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ["H200_AUDIT_ROOT"])
BASE="a97ef5b6c616854788d81ee0ce0ee05179587d2a"
ARCHIVE="4e4300472c7727afd1c91cf497d5d03069d24029"
COMMITS={"A":"d0101c13d212f8a5db8bf35d02f4ab02cb3115bd","B":"acb1cc63e40405d6a970268d6697bae005872a26","C":"5cbd66212bb15b78bcf33ee45a0d1be8fda13782"}
COMMITS["D"]="134958d2ea8720e686546c36c0a0896a68b53720"
EXTRA=("_residual_rms_f","_residual_rms_b","_wide_swiglu_forward_kernel")
PROFILE_TERMS=(*EXTRA,"rsqrt","cat","copy","clone","_view","swiglu","silu","triton_poi_fused_add","rmsnorm","addmm")
def run_source(root,tag,selected=()):
    src=root/("checkout-"+tag)
    ref=ARCHIVE if tag=="archive" else BASE
    if not src.exists():
        subprocess.run(["git","worktree","add","--detach",str(src),ref],check=True,stdout=subprocess.DEVNULL)
        for feature in (selected if tag=="selected" else ([tag] if tag in COMMITS else [])):
            revisions=[COMMITS[feature]]+(['5e582a78a1647decb4e86393dad2cf71d392e0e1'] if feature=="A" else [])
            for sha in revisions:
                data=subprocess.check_output(["git","-C",str(HERE.parents[1]),"diff",sha+"^",sha,"--","src","scripts"])
                assert data,tag
                subprocess.run(["git","apply","--whitespace=nowarn","-"],input=data,cwd=src,check=True)
    return src

def child(arch,b,tag,ref):
    import torch
    from final_asm import observe
    from bench import measure,GRAPH
    import alphabet
    from inspect import signature
    import imagenet100_data_runtime as loader_runtime
    assert Path(loader_runtime.__file__).resolve().parent==HERE.parent/'pico'
    assert {'prefetch_factor','chunk_training_batches'}<=set(signature(loader_runtime.loaders).parameters)
    from real_final_driver import configure
    from wave2 import compact
    configure(arch)
    root=Path(os.environ["WAVE4_CASE_ROOT"])
    source=Path(os.environ["WAVE4_EXPECT_SRC"])
    assert Path(alphabet.__file__).resolve().is_relative_to(source)
    if tag=="archive":
        from alphabet import scan_tuning,softball_lindblad_unified_flash as grouped
        scan_tuning.selected=lambda op,h,w,backward,device=None: op=="grouped" and backward and h*w<=64
        grouped.selected=scan_tuning.selected
    if not ref:observe(root)
    torch.set_num_threads(1);torch._dynamo.config.recompile_limit=40
    os.environ.update(VALIDATION_ARCH=arch,H200_ARM=f"wave4-{arch}-{tag}-{b}",
        SAVE_BASELINE_REFERENCE=str(int(ref)),COMPARE_BASELINE_REFERENCE=str(int(not ref and b==2048)),
        H200_SAME_BATCH_PARITY=str(int(not ref and b==2048)),H200_PROFILE_AFTER=str(int(not ref and b==2048)))
    journal=Path(os.environ['FINAL_JOURNAL'])
    def record(k,v):
        if k=='profile':
            items=[[x['name'][:320],x['ms_per_step'],x['calls']] for x in v['top_kernels']]
            if os.environ['W4_PHASE']=='trial':items=[x for x in items if any(s in x[0].lower() for s in PROFILE_TERMS)]
            v={**{s:v[s] for s in ('steps','wall_ms_per_step','gpu_busy_fraction')},'kernels':items}
        elif k=='real':
            v=compact(dict(event=k,data=v))['data']
            v.pop('warmup_gradient_hashes',None);v.pop('step0_grad_tensors',None)
        elif k=='kernel_parity':
            v={s:x for s,x in v.items() if s!='parameter_max_abs'}
        elif k not in ('prior_parity','parity','gram','baseline_reference','error','reference_unavailable'):return
        with journal.open('a') as f:f.write(json.dumps(dict(event=k,data=v),allow_nan=False)+'\n')
    try:measure(SimpleNamespace(kind='real',mode=GRAPH,batch_size=b,workers=32,scratch=ROOT),record)
    except Exception:record('error',dict(message=traceback.format_exc()[-2400:]))

def code_map(root):
    patterns=("empty_like_mm_view","poi_fused_mm_view","early_nambu_vertical_backward_v2_slice","clone_expand_mul_transpose","poi_fused_view_","poi_fused__to_copy_","unsafe_view_mul_silu_split","cat_mean_mul_pow_rsqrt")
    result={}
    for f in root.rglob('*.py'):
        lines=f.read_text(errors='replace').splitlines()
        for j,line in enumerate(lines):
            if 'aten.cat.' in line and '.run(' not in line:
                dest=result.setdefault('aten.cat',[])
                if len(dest)<2:dest.append({'call':line.strip()[:400], 'inputs':lines[max(0,j-2):j]})
            if '.run(' not in line:continue
            for pat in patterns:
                if pat not in line:continue
                dst=result.setdefault(pat,[])
                if len(dst)>=2:continue
                prior=[s.strip()[:250] for s in lines[max(0,j-8):j] if 'Source Nodes' in s or 'empty_strided' in s or 'extern_kernels.' in s]
                next_ops=[s.strip()[:240] for s in lines[j+1:j+15] if 'extern_kernels.' in s]
                symbol=line.strip().split('.run(')[0]
                definitions=[idx for idx,entry in enumerate(lines) if entry.startswith(symbol+' = async_compile.')]
                mapping=[]
                if definitions:
                    q=definitions[0]
                    mapping=[s.strip()[:280] for s in lines[max(q-24,0):q] if s.lstrip().startswith('#')][-8:]
                snippet={'call':line.strip()[:300],'inputs':prior[-3:],'next':next_ops[:1],'mapping':mapping}
                if snippet not in dst:dst.append(snippet)
    return result

def child_env(src,root,arch,tag,journal,ref,phase):
    env=dict(os.environ,WAVE4_EXPECT_SRC=str(src),WAVE4_CASE_ROOT=str(root),FINAL_JOURNAL=str(journal),
             W4_PHASE=phase, WAVE3_RECORD_CONTROL=str(int(tag=="base" and not ref)),
             WAVE3_COMPARE_CONTROL=str(int(tag not in ("base","archive"))),
             TRITON_CACHE_DIR=str(root/('control-triton' if ref else 'production-triton')/arch),
             TORCHINDUCTOR_CACHE_DIR=str(root/('archived-inductor' if ref else 'final-inductor')/arch),
             PYTHONPATH=':'.join(map(str,(HERE.parent/'pico',src/'src',src/'scripts',HERE))))
    if not ref:env.update(TRITON_KERNEL_DUMP="1",TRITON_DUMP_DIR=str(root/'unified-dump'))
    return env

def run_case(a,b,tag,ref,phase,selected=()):
    src=run_source(ROOT,tag,selected)
    root=ROOT/('w4-'+tag);root.mkdir(exist_ok=True)
    journal=root/f'{a}-{b}-{int(ref)}.jsonl';journal.write_text('')
    env=child_env(src,root,a,tag,journal,ref,phase)
    rec=dict(arch=a,b=b,tag=tag,reference=ref);start=time.monotonic()
    try:
        r=subprocess.run([sys.executable,__file__,a,str(b),tag,str(int(ref))],env=env,timeout=650,capture_output=True,text=True)
        if r.returncode:rec['error']=r.stderr[-1600:]
    except Exception:rec['error']=traceback.format_exc()[-1400:]
    rec['seconds']=time.monotonic()-start
    rec['rows']=[json.loads(x) for x in journal.read_text().splitlines()]
    return rec

def emit_packet(result):
    import lzma,base64,zlib,copy
    def encode(v):
        data=json.dumps(v,allow_nan=False,separators=(',',':')).encode()
        data=lzma.compress(data,preset=8)
        outer=json.dumps({'codec':'xz-base85','data':base64.b85encode(data).decode()},separators=(',',':')).encode()
        return base64.b64encode(zlib.compress(outer,9)).decode()
    slim=copy.deepcopy(result)
    packet=encode(slim)
    if len(packet)>61000:
        for c in slim['trial']['cases']:
            for rec in c['rows']:
                if rec['event']=='real':
                    v=rec['data']
                    v['step_seconds']=[round(x,5) for x in v['step_seconds']]
                    v['host_fetch_seconds']=[round(x,5) for x in v['host_fetch_seconds']]
        packet=encode(slim)
    if len(packet)>61000:
        # The independent decision and all target times are already retained.
        for c in slim['trial']['cases']:
            for rec in c['rows']:
                if rec['event']=='profile':rec['data']['kernels']=[]
        slim['trial_profile_compacted']=True
        packet=encode(slim)
    if len(packet)>61000:
        for c in slim['final']['cases']:
            for r in c['rows']:
                if r['event']=='profile':
                    r['data']['kernels']=[[name,round(ms,7),calls] for name,ms,calls in r['data']['kernels']]
        packet=encode(slim)
    print('FINAL_UNIFIED '+packet,flush=True)

def parent():
    import hashlib
    import final_asm
    from wave4_metrics import select
    final_asm.TRITON=(*final_asm.TRITON,*EXTRA)
    trial={'cases':[],'phase':'trial','asm':{},'sources':{},'micro':json.loads((HERE/'wave4_micro982.json').read_text())}
    final={'cases':[],'phase':'final'}
    refs=[run_case(a,2048,'archive',True,'final') for a in ('pico','nano')]
    final['cases'].extend(refs)
    if not all(any(r['event']=='baseline_reference' for r in c['rows']) for c in refs):
        emit_packet(dict(trial=trial,final=final,selection={},error='Archived Step-0 reference failed.'));return
    for tag in ('base','A','B','D','C'):
        for arch in (('nano',) if tag=='C' else ('pico','nano')):
            c=run_case(arch,2048,tag,False,'trial')
            trial['cases'].append(c)
            if tag=='base':
                try:trial['sources'][arch]=code_map(ROOT/'w4-base'/'final-inductor'/arch)
                except Exception:trial['sources'][arch]={'error':traceback.format_exc()[-800:]}
        try:
            arr=final_asm.collect(ROOT/('w4-'+tag))
            trial['asm'][tag]={'total':len(arr),'changes':[r for r in arr if r['symbol'] in EXTRA or r['stack_store_load']!=[0,0,0] or r['rc']],'symbols':sorted({r['symbol'] for r in arr})}
        except Exception:trial['asm'][tag]={'total':0,'changes':[],'symbols':[],'error':traceback.format_exc()[-800:]}
    decision=select({'result':trial})
    keep=[k for k in ('A','B','D','C') if decision[k]['keep']]
    src=run_source(ROOT,'selected',keep)
    checks={}
    for name in ('scripts/v3_even42.py','src/alphabet/complex_scan_stage.py','src/alphabet/nambu_readout.py','src/alphabet/memory_backbone.py','src/alphabet/residual_rmsnorm.py','src/alphabet/tiled_swiglu_rmsnorm.py'):
        if (src/name).exists():checks[name]=hashlib.sha256((src/name).read_bytes()).hexdigest()
    result=dict(trial=trial,selection=decision,keep=keep,final=final,source_hashes=checks)
    emit_packet(result)
    for a,b in (('pico',2048),('nano',2048),('nano',3072),('pico',4096)):
        final['cases'].append(run_case(a,b,'selected',False,'final',keep))
        emit_packet(result)
    final['assembly']=final_asm.collect(ROOT/'w4-selected')
    final['control_assembly']=final_asm.collect(ROOT/'w4-archive',control=True)
    emit_packet(result)

if __name__=='__main__':
    if len(sys.argv)>1:child(sys.argv[1],int(sys.argv[2]),sys.argv[3],bool(int(sys.argv[4])))
    else:parent()
