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
EXTRA=("_residual_rms_f","_residual_rms_b","_wide_swiglu_forward_kernel")
PROFILE_TERMS=(*EXTRA,"rsqrt","cat","copy","clone","_view","swiglu","silu","triton_poi_fused_add","rmsnorm","addmm")
def run_source(root,tag):
    src=root/("checkout-"+tag)
    ref=ARCHIVE if tag=="archive" else ("HEAD" if tag=="selected" else BASE)
    if not src.exists():
        subprocess.run(["git","worktree","add","--detach",str(src),ref],check=True,stdout=subprocess.DEVNULL)
        if tag in COMMITS:
            revisions=[COMMITS[tag]]+(['5e582a78a1647decb4e86393dad2cf71d392e0e1'] if tag=="A" else [])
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
    from model_contract import build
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
        elif k not in ('parity','gram','baseline_reference','error','reference_unavailable'):return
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

def parent():
    from final_unified import emit
    import final_asm
    final_asm.TRITON=(*final_asm.TRITON,*EXTRA)
    phase=os.environ["W4_PHASE"]
    runs=[(a,2048,'base',True) for a in ('pico','nano')] if phase=='trial' else [(a,2048,'archive',True) for a in ('pico','nano')]
    if phase=='trial':
        runs += [(a,2048,t,False) for t in ('base','A','B','C') for a in ('pico','nano') if t!='C' or a=='nano']
    else:
        runs += [(a,b,'selected',False) for a,b in (('pico',2048),('nano',2048),('nano',3072),('pico',4096))]
    result={'cases':[],'phase':phase,'asm':{},'sources':{}}
    if phase=='trial':
        try:
            output=ROOT/'w4-micro.json'
            subprocess.run([sys.executable,str(HERE/'wave4_micro.py'),str(output)],timeout=180,check=True)
            result['micro']=json.loads(output.read_text())
        except Exception:result['micro_error']=traceback.format_exc()[-1400:]
    for a,b,tag,ref in runs:
        src=run_source(ROOT,tag)
        root=ROOT/('w4-'+tag);root.mkdir(exist_ok=True)
        journal=root/f'{a}-{b}-{int(ref)}.jsonl';journal.write_text('')
        env=dict(os.environ,WAVE4_EXPECT_SRC=str(src),WAVE4_CASE_ROOT=str(root),FINAL_JOURNAL=str(journal),
                 TRITON_CACHE_DIR=str(root/('control-triton' if ref else 'production-triton')/a),
                 TORCHINDUCTOR_CACHE_DIR=str(root/('archived-inductor' if ref else 'final-inductor')/a),
                 PYTHONPATH=':'.join(map(str,(src/'src',src/'scripts',HERE.parent/'pico',HERE))))
        if not ref:env.update(TRITON_KERNEL_DUMP="1",TRITON_DUMP_DIR=str(root/'unified-dump'))
        rec=dict(arch=a,b=b,tag=tag,reference=ref);start=time.monotonic()
        try:
            r=subprocess.run([sys.executable,__file__,a,str(b),tag,str(int(ref))],env=env,timeout=650,capture_output=True,text=True)
            if r.returncode:rec['error']=r.stderr[-1600:]
        except Exception:rec['error']=traceback.format_exc()[-1400:]
        rec['seconds']=time.monotonic()-start
        rec['rows']=[json.loads(x) for x in journal.read_text().splitlines()]
        result['cases'].append(rec)
        if phase=='trial' and tag=='base' and not ref:
            result['sources'][a]=code_map(root/'final-inductor'/a)
    for tag in dict.fromkeys(tag for a,b,tag,ref in runs if not ref):
        arr=final_asm.collect(ROOT/('w4-'+tag))
        if phase=='trial':
            result['asm'][tag]={'total':len(arr),'changes':[r for r in arr if r['symbol'] in EXTRA or r['stack_store_load']!=[0,0,0] or r['rc']],
                                'symbols':sorted({r['symbol'] for r in arr})}
        else:result['assembly']=arr
    emit(result)
if __name__=='__main__':
    if len(sys.argv)>1:child(sys.argv[1],int(sys.argv[2]),sys.argv[3],bool(int(sys.argv[4])))
    else:parent()
