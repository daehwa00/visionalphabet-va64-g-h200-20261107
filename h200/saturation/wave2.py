"""Execute independent experiments and return a bounded measurement packet."""
import base64
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback
import zlib

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]
BASE="269beb74615cbdfd2eadcb38f6fb3e01aaca9681"
ROOT=Path(os.environ.get("H200_AUDIT_ROOT","/app/output/raw-wave2"))
BASE_DIR=ROOT/"reference_checkout"


def choose(base,trial):
    chosen={}
    for key,c in trial.items():
        if not isinstance(c,dict) or "hashes" not in c:continue
        b=base.get(key,{})
        asm=trial.get("assembly",{}).get(c["symbol"],{})
        chosen[key]=bool(c["hashes"]==b.get("hashes") and asm.get("stack_store_load")==[0,0,0]
            and (c["ms"]<b.get("ms",0) or key=="grouped/7/7/1"))
    return chosen


def compact(r):
    d=r["data"]
    if r["event"] in ("profile","baseline_profile"):
        keep=["steps","wall_ms_per_step","gpu_busy_fraction","subsystems"]
        r["data"]={k:d[k] for k in keep}
        r["data"]["kernels"]=[[k["name"][:240],k["ms_per_step"],k["calls"]] for i,k in enumerate(d["top_kernels"]) if i<50 or any(name in k["name"] for name in ("cayley","replay","rms_backward","reader_", "unified_tile","_pole_residual","wide_nambu","wide_coarse"))]
    if r["event"]=="real":
        samples=d.pop("smi",[])
        d["mean_smi"]=[statistics.mean(s[1][i] for s in samples) for i in range(6)] if samples else None
        d["smi_samples"]=len(samples)
        d.pop("gradient_sizes",None)
    return r


def emit_packet(result):
    raw=json.dumps(result,allow_nan=False,separators=(",",":")).encode()
    print("WAVE2 "+base64.b64encode(zlib.compress(raw,9)).decode(),flush=True)


def child_env(ref,choice):
    env=dict(os.environ, ALPHABET_QUALIFIED_KERNELS=json.dumps(choice))
    if ref:env["PYTHONPATH"]=str(BASE_DIR/"src")+":"+env.get("PYTHONPATH","")
    return env


def micro():
    results={}
    for arm in ("base","trial"):
        path=ROOT/f"wave2-{arm}.json"
        try:
            p=subprocess.run([sys.executable,str(HERE/"wave2_probes.py"),arm,str(path)],
                env=child_env(arm=="base",{"trial":arm=="trial"}),capture_output=True,text=True,timeout=520)
            if p.returncode:results[arm+"_error"]=p.stderr[-2000:]
        except Exception as exc:results[arm+"_error"]=str(exc)
        results[arm]=json.loads(path.read_text()) if path.exists() else {}
    return results


def train(arch,b,w,action,choice):
    # Each child writes its own journal. Recovery includes records written before failure.
    path=ROOT/f"wave2-{arch}-{b}-{w}-{action}.jsonl"
    path.write_text("")
    env=child_env(action=="reference",choice)
    env["WINDOW_RESULT"]=str(path)
    try:
        p=subprocess.run([sys.executable,str(HERE/"train_windows.py"),"--case",arch,str(b),str(w),action],
            env=env,capture_output=True,text=True,timeout=500)
        failure=f"exit {p.returncode}: {p.stdout[-450:]} {p.stderr[-1100:]}" if p.returncode else None
    except Exception as exc:failure=str(exc)
    rows=[compact(json.loads(s)) for s in path.read_text().splitlines() if s.strip()]
    if failure:rows.append(dict(event="process_error",arch=arch,b=b,w=w,action=action,data=failure))
    return rows


def schedule(result,phase,run=train,send=emit_packet):
    def case(arch,b,w,act):
        rows=run(arch,b,w,act,result["selection"])
        result["cases"].extend(rows)
        send(result)
        return max((r["data"]["images_per_s"] for r in rows if r.get("event")=="real"),default=0)
    if phase=="primary":
        for arch in ("pico","nano"):
            case(arch,2048,24,"reference")
            v=case(arch,2048,24,"parity")
            if arch=="pico":
                alt=case(arch,2048,32,"sweep")
                result["workers"]=32 if alt>v else 24
    else:
        for arch in result.get("validate",[]):
            workers=result["workers"] if arch=="pico" else 24
            case(arch,2048,workers,"reference")
            case(arch,2048,workers,"parity")
        for arch,b in (("pico",1024),("nano",1024),("pico",3072),("nano",3072),("pico",4096)):
            case(arch,b,result["workers"],"window")
        for arch,w,action in result.get("retry",[]):case(arch,2048,w,action)


def device_geometry():
    from alphabet.scan_tuning import device_geometry as geometry
    return geometry(0)


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    if not BASE_DIR.exists():
        subprocess.run(["git","worktree","add","--detach",str(BASE_DIR),BASE],check=True)
    phase=os.getenv("WAVE_PHASE","primary")
    result={"cases":[],"phase":phase,"workers":24}
    if phase=="primary":
        result["micro"]=micro()
        result["selection"]=choose(result["micro"]["base"],result["micro"]["trial"])
    else:
        result.update(json.loads((HERE/"wave2_selected.json").read_text()))
        path=ROOT/"rank-four-reader.json"
        try:
            cmd=[sys.executable,str(HERE/"reader_wave.py"),str(path)]
            child=subprocess.run(cmd,env=child_env(False,{}),capture_output=True,text=True,timeout=360)
            if child.returncode:result["reader_error"]=child.stderr[-1800:]
            if path.exists():
                reader=json.loads(path.read_text())
                result["reader"]=reader
                choices=reader.get("choices",{})
                result["selection"].update(choices)
                if any(choices.values()):result["validate"]=["pico","nano"]
        except Exception as exc:result["reader_error"]=str(exc)
    if phase!="primary":
        # The reader packet includes physical CUDA properties from this allocation.
        result["selection"]["device"]=result.get("reader",{}).get("device") or device_geometry()
    emit_packet(result)
    schedule(result,phase)
    emit_packet(result)


if __name__=="__main__":main()
