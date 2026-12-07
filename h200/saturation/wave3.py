"""Isolate each real training window and return bounded evidence via the scheduler."""
import base64
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import traceback
import zlib

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ.get("H200_AUDIT_ROOT","/app/output/raw-wave3"))
PRIOR="4e4300472c7727afd1c91cf497d5d03069d24029"
PINNED="269beb74615cbdfd2eadcb38f6fb3e01aaca9681"

def emit(result):
    def encode(v):
        raw=json.dumps(v,allow_nan=False,separators=(",",":")).encode()
        return base64.b64encode(zlib.compress(raw,9)).decode()
    packet=encode(result)
    if len(packet)>56000:
        import copy
        reduced=copy.deepcopy(result)
        for case in reduced["cases"]:
            if not case.get("final"):
                for row in case["rows"]:
                    if isinstance(row["data"],dict):row["data"].pop("all_names",None)
        packet=encode(reduced)
        if len(packet)>56000:
            for case in reduced["cases"]:
                if case["action"] not in ("reference","sweep") and not case.get("final"):
                    case.pop("origins",None)
            packet=encode(reduced)
        if len(packet)>59000:
            for case in reduced["cases"]:
                for value in case.get("origins",{}).values():
                    value["calls"]=value.get("calls",[])[:1]
                    if value.get("lowered"):value["lowered"]=dict(list(value["lowered"].items())[:3])
            packet=encode(reduced)
        if len(packet)>59000:
            for case in reduced["cases"]:
                for row in case["rows"]:
                    if isinstance(row["data"],dict):row["data"].pop("all_names",None)
            packet=encode(reduced)
    print("WAVE3 "+packet,flush=True)

def good_asm(v):
    return v.get("stack_store_load")==[0,0,0] and bool(v.get("registers"))

def errors(tree):
    if isinstance(tree,list):
        for elem in tree:yield from errors(elem)
    else:yield tree

def acceptable(tree,threshold,absolute=False):
    vals=list(errors(tree))
    return bool(vals) and all(v.get("abs" if absolute else "rel") is not None and v["abs" if absolute else "rel"]<threshold for v in vals)

def select(data):
    cfg={"device":data.get("device"),"grouped/7/7/1":True}
    wide=False;math_mode=0
    activations=[v for k,v in data.items() if k.startswith("activation/")]
    options=[]
    for mode in ("0","1"):
        items=[a.get(d,{}) for a in activations for d in ("forward","backward")]
        if items and all(acceptable(a.get("fp32/"+str(d),{}),1e-5,True) for a in activations for d in (0,1)) and all(mode in op and good_asm(op[mode]["asm"]) and acceptable(op[mode]["error_metrics"],1e-4)
             and op[mode]["ms"]<op["base"]["ms"] for op in items):
            options.append((sum(op[mode]["ms"] for op in items),mode))
    if options:wide=True;math_mode=int(min(options)[1])
    for back in (0,1):
        r=data.get(f"grouped/{back}",{});bf=r.get("bf16",{});fp=r.get("fp32",{})
        if ("trial" in bf and good_asm(bf["trial"]["asm"]) and acceptable(bf["error_metrics"],1e-4)
            and acceptable(fp["error_metrics"],1e-5,True) and bf["trial"]["ms"]<bf["base"]["ms"]):
            cfg[f"grouped_transfer/14/14/{back}"]=True
    early={}
    for k,r in data.items():
        if not k.startswith("early/") or "bf16" not in r:continue
        bf=r["bf16"];fp=r["fp32"]
        early[k]=bool(all(map(good_asm,bf["asm"])) and all(a["registers"]<=96 for a in bf["asm"][1:])
            and acceptable(bf["error_metrics"],1e-4) and acceptable(fp["error_metrics"],1e-5,True)
            and bf["trial_combined"]["ms"]<bf["base_combined"]["ms"])
    return dict(kernels=cfg,wide=wide,math=math_mode,early=early,mode={"pico":"default","nano":"default"})

def origins(cachedir,fx_path):
    from wave3_locations import lookup
    fx=json.loads(fx_path.read_text()) if fx_path.exists() else {}
    stems=["_unsafe_view_add_cat_fill_mul_sigmoid_silu_split_sub_view","_unsafe_view_mul_silu_split","_unsafe_view_mm"]
    found={}
    for path in cachedir.rglob("*.py"):
        if path.stat().st_size>20_000_000:continue
        source=path.read_text(errors="replace")
        for match in re.finditer(r"^(triton_poi_fused_[a-zA-Z0-9_]+)\s*=\s*async_compile",source,re.M):
            name=match[1]
            if not any(name.startswith("triton_poi_fused_"+stem+"_") for stem in stems):continue
            header=source[max(0,match.start()-4000):match.start()]
            marker=header.rfind("# Topologically Sorted Source Nodes:")
            metadata=header[marker:] if marker>=0 else header.split("\n")[-2]
            names=[k for k in fx if re.search(r"\b"+re.escape(k)+r"\b",metadata)]
            body=source[match.end():match.end()+6500]
            calls=[line.strip()[:450] for line in source.splitlines() if name+".run(" in line][:4]
            found[name]={"metadata":metadata[:650],"modules":{k:fx[k] for k in names[:8]},
                         "lowered":lookup(metadata,fx_path),"numel":re.findall(r"(?m)^\s*(?:xnumel|ynumel)\s*=\s*\d+",body)[:3],"calls":calls}
    return found

def run_case(result,arch,b,action,mode,selected,cold=False):
    from wave2 import compact
    env=os.environ.copy();cfg=result["selected"]
    env.update(ALPHABET_QUALIFIED_KERNELS=json.dumps(cfg["kernels"] if selected else {"device":cfg["kernels"]["device"],"grouped/7/7/1":True}),
        ALPHABET_WIDE_SWIGLU=str(int(selected and cfg["wide"])),ALPHABET_SWIGLU_FUSED_MATH=str(cfg["math"]),
        ALPHABET_GRAPH_COMPILE_MODE=mode)
    env["WAVE3_RECORD_CONTROL"]=str(int(action=="sweep" and not selected))
    env["WAVE3_COMPARE_CONTROL"]=str(int(action in ("parity","tune")))
    env["WAVE3_SAVE_MODE_REF"]=str(int(action=="parity"))
    env["WAVE3_READ_MODE_REF"]=str(int(action=="tune"))
    for direction in ("fwd","bwd"):
        opt=cfg.get("act_"+direction, cfg["math"] if cfg["wide"] else None)
        env["ALPHABET_SWIGLU_"+direction.upper()]=str(int(selected and opt is not None))
        env["ALPHABET_SWIGLU_"+direction.upper()+"_MATH"]=str(opt or 0)
        env["ALPHABET_SWIGLU_"+direction.upper()+"_COLS"]=str(cfg.get("cols_"+direction,512))
    if action=="reference":
        env["PYTHONPATH"]=str(ROOT/"reference_checkout"/"src")+":"+env["PYTHONPATH"]
    elif not selected or cfg.get("use_prior"):
        env["PYTHONPATH"]=str(ROOT/"wave2_checkout"/"src")+":"+env["PYTHONPATH"]
    cache=ROOT/"cache"/("inductor-"+arch+"-"+mode+("-cold" if cold else "-final"))
    fx=ROOT/(arch+"-"+mode+"-"+action+"-nodes.json");env["ALPHABET_FX_LOCATION_LOG"]=str(fx)
    env["TORCHINDUCTOR_CACHE_DIR"]=str(cache)
    path=ROOT/"case-result.jsonl";path.write_text("");env["WINDOW_RESULT"]=str(path)
    start=time.monotonic()
    try:
        proc=subprocess.run([sys.executable,str(HERE/"train_windows.py"),"--case",arch,str(b),"32",action],
                         env=env,capture_output=True,text=True,timeout=1500 if action=="tune" else 820)
        problem=proc.stderr[-1500:] if proc.returncode else None
    except Exception as exc:problem=str(exc)
    rows=[]
    for line in path.read_text().splitlines():
        if line.strip():
            entry=json.loads(line)
            full=entry["data"].get("top_kernels") if entry["event"] in ("profile","baseline_profile") else None
            row=compact(entry)
            if full:
                stems=("_unsafe_view_add_cat_fill_mul_sigmoid_silu_split_sub_view","_unsafe_view_mul_silu_split","_unsafe_view_mm")
                row["data"]["focus_ms"]={k:sum(v["ms_per_step"] for v in full if v["name"].startswith("triton_poi_fused_"+k+"_")) for k in stems}
                row["data"]["complete_kernel_count"]=len(full)
                row["data"]["all_names"]=[[v["name"][:320],round(v["ms_per_step"],8),v["calls"]] for v in full]
            if row["event"]=="real":
                row["data"].pop("warmup_gradient_hashes",None)
                row["data"].pop("gradient_probe",None)
            rows.append(row)
    case=dict(arch=arch,b=b,mode=mode,action=action,elapsed=time.monotonic()-start,selected=selected,rows=rows)
    if problem:case["error"]=problem
    if b==2048:
        try:case["origins"]=origins(cache,fx)
        except Exception:case["trace_error"]=traceback.format_exc()[-700:]
    result["cases"].append(case);emit(result)
    return case

def micro():
    path=ROOT/"micro3.json"
    try:
        proc=subprocess.run([sys.executable,str(HERE/"wave3_micro.py"),str(path)],capture_output=True,text=True,timeout=680)
        err=proc.stderr[-1300:] if proc.returncode else None
    except Exception as e:err=str(e)
    data=json.loads(path.read_text()) if path.exists() else {}
    if err:data["child_error"]=err
    return data

def main():
    phase=os.getenv("WAVE_PHASE","trial")
    result=dict(phase=phase,cases=[]);ROOT.mkdir(exist_ok=True,parents=True)
    ref=ROOT/"reference_checkout"
    if not ref.exists():subprocess.run(["git","worktree","add","--detach",str(ref),PINNED],check=True)
    if phase=="trial":
        result["micro"]=micro()
        result["selected"]=select(result["micro"]);emit(result)
        for arch in ("nano","pico"):
            # Each compiler mode receives an empty Inductor code cache.
            run_case(result,arch,2048,"parity","default",True,True)
            run_case(result,arch,2048,"parity","max-autotune-no-cudagraphs",True,True)
    else:
        result["selected"]=json.loads((HERE/"wave3_selected.json").read_text())
        from wave3_final import main as final_schedule
        final_schedule(result,run_case,emit,ROOT,HERE,acceptable,good_asm,PRIOR)
    emit(result)

if __name__=="__main__":main()
