"""Apply independent component gates before running matched full-training windows."""
import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import traceback

def select_secondary(data,cfg,acceptable,good_asm):
    choices=dict(cfg["kernels"]); decisions={}
    for name,measure in data.items():
        bf=measure.get("bf16",{});fp=measure.get("fp32",{})
        if not bf or not fp:continue
        parts=name.split("/");op=parts[0]
        if op in ("columns","padding"):
            allowed=[]
            for direction in ("0","1"):
                entry=bf[direction];winners=[]
                for c,value in entry.items():
                    if c=="base":continue
                    if (good_asm(value["asm"]) and acceptable(value["error_metrics"],1e-4)
                            and acceptable(fp[direction][c]["error_metrics"],1e-5,True)):
                        winners.append((value["ms"]/entry["base"]["ms"],int(c)))
                ratio,cols=min(winners) if winners else (1,None)
                allowed.append(ratio<1)
                if op=="columns":
                    kind="backward" if direction=="1" else "forward";short="bwd" if direction=="1" else "fwd"
                    win=ratio<cfg.get("wide_ratio",{}).get(kind,1)
                    decisions[name+"/"+short]=win
                    if win:
                        cfg["wide"]=True;cfg["act_"+short]=1;cfg["cols_"+short]=cols
            if op=="padding":
                decisions[name]=all(allowed)
                if all(allowed):choices["padded_swiglu/"+parts[1]+"/"+parts[2]+"/0"]=True
            continue
        if op=="vector":
            back=int(parts[1]);tag=f"grouped_vector/14/14/{back}"
            candidate,base=bf["trial"],bf["base"]
            gain=candidate["ms"]/base["ms"]
            # Both alternatives were timed against the same Wave 2 implementation.
            prior=cfg.get("grouped_ratio",{}).get(str(back),1)
            faster=gain < min(1,prior)
            threshold=fp.get("error_metrics",[])
        else:
            candidate,base=(bf["8"],bf["2"]) if op=="rms" else (bf["128"],bf["64"])
            faster=candidate["ms"]<base["ms"]*.98
            threshold=fp.get("reference_errors",[])
            if op=="rms":tag=f"rms_rows/{parts[1]}/{parts[2]}/1"
            else:
                rows,back,keep=map(int,parts[1:]);x="torch.float32" if back and keep else "torch.bfloat16"
                y="torch.float32" if not back and keep else "torch.bfloat16"
                tag=f"pole_rows/{x}/{y}/{int(not back)}/{rows}/64/{back}"
        ok=(faster and good_asm(candidate["asm"]) and acceptable(bf["error_metrics"],1e-4)
            and acceptable(threshold,1e-5,True))
        decisions[name]=ok
        if ok:
            choices[tag]=True
            if op=="vector":choices.pop(f"grouped_transfer/14/14/{back}",None)
    cfg["kernels"]=choices
    return decisions

def clean(case):
    data={r["event"]:r["data"] for r in case["rows"]}
    t=data.get("real",{});p=data.get("parity",{});k=data.get("kernel_parity",{})
    prior=data.get("prior_parity") or {}
    return (abs(prior.get("loss_delta",math.inf))<=1e-6 and prior.get("relative_grad_l2",math.inf)<=1e-5
        and t.get("timed_steps")==50 and t.get("all_finite") and t.get("capture_count")==1
        and t.get("dynamo_graph_breaks")==0 and p.get("exact_gradient") and p["loss_delta"]==0
        and abs(k.get("loss_delta",math.inf))<=1e-6 and k.get("relative_grad_l2",math.inf)<=1e-5)

def speed(case):
    return next((r["data"]["images_per_s"] for r in case["rows"] if r["event"]=="real"),0)

def main(result,run,emit,root,here,acceptable,good_asm,prior):
    config=result["selected"]
    packet=root/"secondary.json"
    try:
        cmd=[sys.executable,str(here/"wave3_secondary.py"),str(packet),str(here/"wave3_selected.json")]
        r=subprocess.run(cmd,capture_output=True,text=True,timeout=650)
        if r.returncode:result["secondary_error"]=r.stderr[-1200:]
    except Exception as exc:result["secondary_error"]=str(exc)
    data=json.loads(packet.read_text()) if packet.exists() else {}
    result["secondary"]=data
    result["secondary_decisions"]=select_secondary(data,config,acceptable,good_asm)
    result["measured_candidates"]=copy.deepcopy(config);emit(result)
    prior_path=root/"wave2_checkout"
    if not prior_path.exists():subprocess.run(["git","worktree","add","--detach",str(prior_path),prior],check=True)
    baseline=dict(kernels={"device":config["kernels"]["device"],"grouped/7/7/1":True},
                  wide=False,math=0,early={},mode={"pico":"default","nano":"default"})
    qualified={}
    result["rollbacks"]=[]
    def trial(arch,b,action,cfg,selected=True):
        result["selected"]=cfg
        case=run(result,arch,b,action,cfg["mode"][arch],selected)
        case["active"]=copy.deepcopy(cfg)
        return case
    for arch in ("nano","pico"):
        trial(arch,2048,"reference",baseline,False)
        paired=trial(arch,2048,"sweep",baseline,False)
        cfg=copy.deepcopy(config)
        default_test=None
        if cfg["mode"][arch]!="default":
            ordinary=copy.deepcopy(cfg);ordinary["mode"][arch]="default"
            default_test=trial(arch,2048,"parity",ordinary)
            default_test["compile_control"]=True
        test=trial(arch,2048,"parity",cfg)
        if default_test and clean(default_test) and (not clean(test) or speed(test)<speed(default_test)*1.01):
            test=default_test;cfg=ordinary
        if not clean(test) or speed(test)<speed(paired)*.995:
            # RMS changes the filter-gradient summation order. Diagnose it independently first.
            rms_keys=[k for k in cfg["kernels"] if k.startswith("rms_rows/")]
            if rms_keys:
                result["rollbacks"].append(dict(arch=arch,removed=rms_keys,reason="parity" if not clean(test) else "paired throughput"))
                for k in rms_keys:del cfg["kernels"][k]
                test=trial(arch,2048,"parity",cfg)
        if (not clean(test) or speed(test)<speed(paired)*.995) and cfg.get("wide") and arch=="nano":
            result["rollbacks"].append(dict(arch=arch,removed=["wide activation"],reason="parity" if not clean(test) else "paired throughput"))
            cfg["wide"]=False
            cfg["act_fwd"]=None;cfg["act_bwd"]=None
            test=trial(arch,2048,"parity",cfg)
        if not clean(test) or speed(test)<speed(paired)*.995:
            result["rollbacks"].append(dict(arch=arch,removed=["remaining incremental stack"],reason="parity" if not clean(test) else "paired throughput"))
            cfg=copy.deepcopy(baseline);cfg["use_prior"]=True
            test=trial(arch,2048,"parity",cfg)
        test["final"]=True;qualified[arch]=cfg
        emit(result)
    result["qualified"]=qualified
    for arch,b in (("pico",3072),("nano",3072),("pico",4096)):
        test=trial(arch,b,"window",qualified[arch]);test["final"]=True
        emit(result)
    # Fill the missing Nano tuned throughput measurement after all production windows.
    if config.get("retry_nano_tuned"):
        tuning=copy.deepcopy(qualified["nano"]);tuning["mode"]["nano"]="max-autotune-no-cudagraphs"
        tuning.pop("use_prior",None)
        test=trial("nano",2048,"tune",tuning)
        test["compile_retry"]=True;emit(result)
