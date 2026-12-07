from pathlib import Path
import collections,json,math,statistics,re
read=lambda p:json.loads(Path(p).read_text())
def event(c,n):
 return next((r["data"] for r in c["rows"] if r["event"]==n),{})
def duration(c):
 r=event(c,'real')
 if not r:return {}
 steps=r['step_seconds'];b=c['b']
 assert r['timed_steps']==len(steps)==50 and r['workers']==32 and r['prefetch_factor']==4
 mean=50*b/r['elapsed_s'];assert math.isclose(mean,r['images_per_s'],rel_tol=1e-9)
 smi=r['mean_smi']
 return dict(model=c['arch'],batch=b,steps=len(steps),mean_img_s=mean,mean_ms=1000*r['elapsed_s']/50,
      median_img_s=b/statistics.median(steps),p95_ms=1000*sorted(steps)[47],worst_ms=1000*max(steps),worst_fetch_ms=1000*max(r['host_fetch_seconds']),
      all_finite=r['all_finite'],captures=r['capture_count'],breaks=r['dynamo_graph_breaks'],
      setup_alloc_gib=r['setup_peak_alloc_gib'],setup_reserved_gib=r['setup_peak_reserved_gib'],steady_alloc_gib=r['peak_alloc_gib'],steady_reserved_gib=r['peak_reserved_gib'],sm_pct=smi[0],mem_pct=smi[1],power_w=smi[2],
      hours300=1281167*300/mean/3600,hours600=1281167*600/mean/3600,step_seconds=steps,host_fetch_seconds=r['host_fetch_seconds'],step0_loss=r['step0_loss'])
def normalized(name):
 return re.sub(r'_\d+$','',name) if name.startswith("triton_") else name
def names(c):
 out={}
 for name,t,calls in event(c,'profile').get('kernels',[]):
  k=normalized(name)
  v=out.setdefault(k,dict(ms=0,calls=0,symbols=[]));v['ms']+=t;v['calls']+=calls;v['symbols'].append(name)
 return out
def match(tag,k):
 if tag=='A':return 'rsqrt' in k or k.startswith(('_residual_rms_','_rmsnorm_')) or k=='triton_poi_fused_add'
 if tag=='B':return 'early_nambu_vertical_backward_v2_slice' in k
 if tag=='D':return k in ('triton_poi_fused_empty_like_mm_view','triton_poi_fused_mm_view','_swiglu_vec2d_kernel')
 if tag=='C':return k in ('triton_poi_fused__unsafe_view_mul_silu_split','_wide_swiglu_forward_kernel')
 raise KeyError(tag)
def subs(kernels,tag):return sum(v['ms'] for k,v in kernels.items() if match(tag,k))
def numerical(c):
 p=event(c,'parity');ref=event(c,'kernel_parity');g=event(c,'gram')
 return bool(p and ref and g and p['finite'] and p['loss_delta']==0 and p['max_abs_grad_delta']==0 and p['exact_gradient'] and abs(ref['loss_delta'])<=1.e-6 and ref['relative_grad_l2']<=5.e-3 and max(g['trained_frobenius'],g['stress_frobenius'])<1e-6)
def select(job):
 d=job['result'];out={}
 base={c['arch']:c for c in d['cases'] if c['tag']=='base' and not c['reference']}
 for tag in ('A','B','D','C'):
  obs={};arms=[c for c in d['cases'] if c['tag']==tag]
  sa=d.get('asm',{}).get(tag,{})
  diag=sa.get('changes',[])
  retained=bool(sa and sa['total'] and all(r['rc']==0 and r['stack_store_load']==[0,0,0] for r in diag))
  if tag=='A':retained=retained and set(('_residual_rms_f','_residual_rms_b'))<=set(sa['symbols'])
  if tag=='C':retained=retained and '_wide_swiglu_forward_kernel' in sa['symbols']
  for c in arms:
   a=c['arch'];bc=base[a];w0,w=duration(bc),duration(c)
   p0,p=event(bc,'profile'),event(c,'profile')
   if not w or not w0 or not p0 or not p:
    obs[a]=dict(passed=False,error=event(c,'error') or c.get('error') or 'missing comparison');continue
   t0,t=subs(names(bc),tag),subs(names(c),tag)
   obs[a]=dict(baseline_mean_ms=w0['mean_ms'],trial_mean_ms=w['mean_ms'],saved_mean_ms=w0['mean_ms']-w['mean_ms'],
        baseline_target_ms=t0,trial_target_ms=t,saved_target_ms=t0-t,baseline_profile_wall_ms=p0['wall_ms_per_step'],trial_profile_wall_ms=p['wall_ms_per_step'],
        numerical=numerical(c),prior981=event(c,'prior_parity'),default_graph=event(c,'parity'),baseline=event(c,'kernel_parity'),gram=event(c,'gram'),
        passed=bool(numerical(c) and abs(event(c,'prior_parity').get('loss_delta',float('inf')))<=1e-6 and event(c,'prior_parity').get('relative_grad_l2',float('inf'))<=5e-3 and w['all_finite'] and w['breaks']==0 and w['captures']==1 and t<t0 and w['mean_ms']<w0['mean_ms']))
  micro=True
  if tag=='C':
   x=d.get('micro',{});h=x.get('6422528/296',{})
   micro=bool(h and h['ld128'] and h['exact'] and statistics.median(h['trial'])<min(2.692,statistics.median(h['baseline'])) and all(v['exact'] and v.get('fp64_oracle_max_abs',0)<1e-5 and v['assembly']['stack_store_load']==[0,0,0] for v in x.values()))
  out[tag]=dict(cases=obs,production_spills_clean=retained,micro_pass=micro,keep=bool(len(obs)==(1 if tag=='C' else 2) and all(v['passed'] for v in obs.values()) and retained and micro))
 return out
