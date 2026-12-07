import gc
import os
import shutil
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import torch
from bench import DEFAULT, GRAPH, ROOT, measure
from gpu_audit import hardware
from telemetry import Telemetry


def configure(arch):
    if arch == "nano":
        os.environ.update(H2_DEPTH="2,2,5,3", H2_RATIO="4.625")
    else:
        os.environ.pop("H2_DEPTH", None)
        os.environ.pop("H2_RATIO", None)


def main():
    torch.set_num_threads(1)
    torch._dynamo.config.recompile_limit = 32
    ncu_child = "--ncu-only" in sys.argv
    tel = Telemetry(run_id="h200-unitary-final")
    hw = hardware()
    assert hw["whole_h200"]
    if not ncu_child:
        tel.report("hardware", hw)
    previous = {}
    results = []
    def run(arch, b, mode, profile, parity=False):
        configure(arch)
        os.environ["H200_ARM"]=f"final-{arch}-{b}-{mode}"
        os.environ["H200_PROFILE_AFTER"]="1" if profile else "0"
        os.environ["H200_SAME_BATCH_PARITY"]="1" if parity else "0"
        args=SimpleNamespace(kind="real", batch_size=b, mode=mode, workers=16, scratch=ROOT)
        def emit(event,row):
            if event=="real":
                previous[arch,b,mode]=max(row['peak_reserved_gib'],row['setup_peak_reserved_gib'])
                results.append((arch,b,mode,row['images_per_s']))
            if not ncu_child:
                tel.report(event,dict(arch=arch,**row))
        if not ncu_child:
            tel.report("start",dict(arch=arch,batch=b,mode=mode))
        try:
            measure(args,emit)
        except Exception as exc:
            if ncu_child:
                raise
            tel.report("error",dict(arch=arch,batch=b,mode=mode,error=traceback.format_exc()[-5500:]))
            if isinstance(exc,torch.OutOfMemoryError):
                previous[arch,b,mode]=float("inf")
        finally:
            gc.collect()
            torch.cuda.empty_cache()
    if ncu_child:
        os.environ['H200_NCU_CHILD']='1'
        run("pico",1024,GRAPH,False)
        return
    ncu=shutil.which("ncu")
    tel.report("ncu_availability",dict(path=ncu))
    # Capture all Pico graph shapes so max-speed profiling is independent of batch ordering.
    for arch,b,mode,profile,parity in (
        ("pico",1024,GRAPH,True,False), ("pico",1024,DEFAULT,False,False),
        ("pico",2048,GRAPH,True,False), ("nano",1024,GRAPH,True,True),
        ("nano",2048,GRAPH,True,True), ("pico",3072,GRAPH,True,False),
        ("pico",4096,GRAPH,True,False),
    ):
        if b >= 3072:
            prev=2048 if b==3072 else 3072
            reserved=previous.get((arch,prev,mode))
            if reserved is not None and reserved*b/prev>hw["gpu"]["memory_gib"]*.985:
                tel.report("capacity_stop",dict(arch=arch,batch=b,source_batch=prev,
                    estimated_gib=reserved*b/prev if reserved!=float("inf") else None))
                break
        run(arch,b,mode,profile,parity)
    remaining=int(os.environ["H200_STOP_AT"])-time.time()
    if ncu and remaining>58:
        command=[ncu,"--profile-from-start","off","--kernel-name","regex:.*(wide_nambu|unified_tile).*",
            "--launch-count","2","--metrics","dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum",
            "--csv",sys.executable,"-u","real_final.py","--ncu-only"]
        try:
            proc=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=52)
            tel.report("ncu",dict(rc=proc.returncode,output=proc.stdout[-7500:]))
        except subprocess.TimeoutExpired:
            tel.report("ncu",dict(status="52 second limit"))
    else:
        tel.report("ncu",dict(status="unavailable" if not ncu else "insufficient time before allocation expiry"))
    tel.report("done",dict(completed_windows=len(results)))
