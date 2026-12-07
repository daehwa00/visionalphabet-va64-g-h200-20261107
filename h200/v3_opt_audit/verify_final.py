"""Compare gated Hopper variants in a single whole-GPU job. Keep arrays and traces on the pod."""
import argparse
import base64
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import signal
import traceback
import zlib

import numpy as np

from bench_h200_v3 import DEFAULT, GRAPH, ROOT, measure
from paired import compare
from telemetry import Telemetry, redact

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent
CONTROL = "4daf0bc3532431e436719dc5f0a4ba9dd9f47ee4"
VARIANTS = json.loads((HERE / "variants.json").read_text())
MODES = (DEFAULT, GRAPH)


def persist(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, allow_nan=False))
    temp.replace(path)


def case_key(kind, size, mode, workers=0):
    return f"{kind}/{size}/{mode}/{workers}"


def valid_comparison(delta, exact=False):
    return (not delta["nonfinite"] and delta["loss_relative"] < 1e-4
            and delta["global_gradient_relative"] < .01 and delta["tensor_p99_relative"] < .025
            and (not exact or delta["exact"] and delta["loss_relative"] == 0))


def child(label, workspace):
    import torch
    import alphabet
    import imagenet100_data_runtime as data
    from gpu_audit import hardware

    torch.set_num_threads(1)
    env = hardware()
    assert env["whole_h200"]
    assert "prefetch_factor" in inspect.signature(data.loaders).parameters
    arm = workspace / label
    control = workspace / "baseline"
    assert Path(alphabet.__file__).resolve().is_relative_to(arm / "src")
    filename = arm / "result.json"
    result = dict(label=label, source=CONTROL if label == "baseline" else VARIANTS[label],
                  hardware=env, cases={}, parity={}, errors=[], status="running")
    baseline = {} if label == "baseline" else json.loads((control / "result.json").read_text())["cases"]
    scratch = arm / "synthetic"
    scratch.mkdir(exist_ok=True)
    os.environ["H200_ARM"] = label
    os.environ["H200_PROFILE_AFTER"] = "1"
    os.environ["H200_VERIFY_RAW_GRADS"] = "1"
    persist(filename, result)

    stop = Telemetry()

    def run(kind, size, mode, workers=0):
        stop.check_stop()
        key = case_key(kind, size, mode, workers)
        print("RUN", label, key, flush=True)
        folder = scratch if kind == "synthetic" else arm / "real"
        folder.mkdir(exist_ok=True)
        args = argparse.Namespace(kind=kind, batch_size=size, mode=mode, workers=workers, scratch=folder)
        def emit(event, data):
            result["cases"][case_key(event,size,mode,workers)] = data
            persist(filename, result)
        measure(args, emit)
        gc.collect()
        torch.cuda.empty_cache()
        row = result["cases"][key]
        if not row["all_finite"] or row["dynamo_graph_breaks"]:
            raise ValueError(f"Nonfinite or graph breaks: {key}")
        if kind == "synthetic" and size in (512,1024):
            losses = row["warmup_losses"]
            if (row["step0_grad_tensors"] != 290 or len(row["warmup_gradient_hashes"]) != 4
                    or not all(a > b for a,b in zip(losses,losses[1:]))):
                raise ValueError(f"Coverage, gradient hashes or four-loss check: {key}")
            if baseline:
                delta = compare(baseline[key],row,control/"synthetic",scratch,size,mode,mode)
                result["parity"][f"{size}/baseline-{mode}/{mode}"] = delta
                if not valid_comparison(delta):
                    raise ValueError(f"Paired gradient/loss gate at {key}: {delta}")
            if mode == GRAPH:
                other = result["cases"][case_key(kind,size,DEFAULT)]
                delta = compare(other,row,scratch,scratch,size,DEFAULT,GRAPH)
                delta["warmup_hash_mismatches"] = sum(
                    x != y for x,y in zip(other["warmup_gradient_hashes"],row["warmup_gradient_hashes"],strict=True))
                result["parity"][f"{size}/{label}-{DEFAULT}/{GRAPH}"] = delta
                if not valid_comparison(delta,exact=True):
                    raise ValueError(f"Exact graph gate at {key}: {delta}")
        return row

    try:
        for size in (512,1024,2048):
            for mode in MODES:
                run("synthetic",size,mode)
        for mode in MODES:
            real = run("real",1024,mode,16)
            syn = result["cases"][case_key("synthetic",1024,mode)]
            if baseline and real["images_per_s"] < .95 * syn["images_per_s"]:
                run("worker_sweep",1024,mode,24)
        if baseline:
            result["speedups"] = {k:r["images_per_s"]/baseline[k]["images_per_s"]
                                  for k,r in result["cases"].items()
                                  if k in baseline and "images_per_s" in r}
            if len(result["speedups"]) != 8 or min(result["speedups"].values()) <= 1.0:
                raise ValueError(f"Paired speed gate: {result['speedups']}")
        if baseline:
            deterministic = torch.are_deterministic_algorithms_enabled()
            result["hash_replays"] = {"deterministic_algorithms":deterministic,"cases":{}}
            for size in (512,1024):
                for mode in MODES:
                    key = case_key("synthetic",size,mode)
                    repeats = []
                    result["hash_replays"]["cases"][key] = repeats
                    for iteration in range(2 if deterministic else 1):
                        replay_folder = arm / "replay"
                        replay_folder.mkdir(exist_ok=True)
                        args = argparse.Namespace(kind="synthetic",batch_size=size,mode=mode,workers=0,
                                                  scratch=replay_folder,hash_only=True)
                        measure(args,lambda event,row:repeats.append(row))
                        row=repeats[-1]
                        src=result["cases"][key]
                        row["hash_mismatches"]=sum(a!=b for a,b in zip(
                            src["warmup_gradient_hashes"],row["warmup_gradient_hashes"],strict=True))
                        row["max_loss_abs_delta"]=max(abs(a-b) for a,b in zip(
                            src["warmup_losses"],row["warmup_losses"],strict=True))
                        if (row["warmup_gradient_hashes"][0] != src["warmup_gradient_hashes"][0]
                                or (deterministic and row["hash_mismatches"])
                                or not np.isfinite(row["warmup_losses"]).all()):
                            raise ValueError(f"Gradient replay gate: {key}, repetition {iteration}")
                        gc.collect()
                        torch.cuda.empty_cache()
        result["status"] = "passed"
    except Exception:
        result["errors"].append(redact(traceback.format_exc())[-4000:])
        result["status"] = "rejected"
    persist(filename,result)


def main():
    if len(sys.argv) == 3:
        child(sys.argv[1],Path(sys.argv[2]))
        return
    packet = {"commit":os.environ["H200_AUDIT_COMMIT"],"trials":[],"winner":None}
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        workspace = Path(folder)
        for label,sha in {"baseline":CONTROL,**VARIANTS}.items():
            arm = workspace/label
            arm.mkdir()
            archive = subprocess.run(["git","-C",str(PROJECT),"archive",sha,"src","scripts"],
                                     check=True,capture_output=True)
            subprocess.run(["tar","xf","-","-C",str(arm)],input=archive.stdout,check=True)
            paths = [HERE, HERE.parent/"pico", arm/"scripts", arm/"src"]
            env = {**os.environ,"PYTHONPATH":os.pathsep.join(map(str,paths)),
                   "TORCHINDUCTOR_CACHE_DIR":str(ROOT/"cache"/"inductor"/label)}
            env["ALPHABET_LAUNCH_CACHE"] = env["LNET_LAUNCH_CACHE"] = str(ROOT/"cache"/"launch"/label)
            os.makedirs(env["LNET_LAUNCH_CACHE"],exist_ok=True)
            start=time.monotonic()
            try:
                child_process=subprocess.Popen([sys.executable,__file__,label,str(workspace)],env=env,
                                               start_new_session=True)
                try:
                    code=child_process.wait(timeout=1200)
                except subprocess.TimeoutExpired:
                    os.killpg(child_process.pid,signal.SIGKILL)
                    child_process.wait()
                    raise
                reason=f"child exit {code}"
            except subprocess.TimeoutExpired:
                reason="arm exceeded 1200 seconds"
            result_path=arm/"result.json"
            result=json.loads(result_path.read_text()) if result_path.exists() else dict(label=label,cases={},errors=[])
            if result.get("status") not in ("passed","rejected"):
                result["status"]="rejected"
                result["errors"].append(reason)
            result["elapsed_s"]=time.monotonic()-start
            packet["trials"].append(result)
            print("ARM",label,result["status"],result["errors"],flush=True)
            if any("AuditStopped" in e for e in result["errors"]):break
            if label=="baseline" and result["status"]!="passed":break
            if label!="baseline" and result["status"]=="passed":
                packet["winner"]=label
                break
    for trial in packet["trials"]:
        for row in trial["cases"].values():row.pop("gradient_sizes",None)
    data=json.dumps(packet,allow_nan=False).encode()
    (ROOT/"verified.json").write_bytes(data)
    print("HOPPER_FINAL",hashlib.sha256(data).hexdigest(),base64.b64encode(zlib.compress(data,9)).decode(),flush=True)


if __name__ == "__main__":
    main()
