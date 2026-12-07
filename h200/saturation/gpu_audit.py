"""H200 capability checks, offline code generation and CUDA timeline attribution."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

GIB = 1024**3
SUBSYSTEMS = {
    "3×3 Lindblad": r"unified_tile|softball_unified|grouped_pole",
    "Early-Nambu": r"wide_(?:coarse_)?nambu|early_nambu|early_anchored|nambu_su11",
    "Late BdG SU(1,1) RMS": r"bdg_.*su11|bdg_reduce|r7cd_nosoftnorm",
    "FactorizedMemoryReader": r"alphabet_reader|factorized.*reader|reader_|spatial_rank",
    "2D PoleScan": r"alphabet_scan|product_scan|pole_scan|polescan|lnet_(?:vscan|hscan)|scan_[hv]|transition",
    "AdamW / GradClip": r"audit\.update|fused_adam|foreach|clip_grad|multi_tensor",
    "H2D / GPU Aug / MixUp": r"audit\.data|memcpy.*(?:htod|h2d)|randaugment|mixup|_partial_hist|_build_lut",
    "SwiGLU / GEMM / Linear / Conv": r"swiglu|gemm|cudnn|cublas|convolution|conv2d|aten::(?:mm|bmm|addmm|linear)",
    "Norm / Elementwise / Copy / Permute": r"norm|elementwise|triton_poi|triton_red|memcpy|memset|copy|permute|vectorized",
}
UNCLASSIFIED = "Unclassified / mixed"
IDLE = "GPU Idle / Launch Gap"


def command(args, timeout=15):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=timeout)


def nvidia_smi_uuid(uuid):
    value = str(uuid)
    return value if value.startswith(("GPU-", "MIG-")) else f"GPU-{value}"


def hardware():
    import triton
    import torchvision

    props = torch.cuda.get_device_properties(0)
    gpu = dict(name=torch.cuda.get_device_name(0), uuid=str(props.uuid),
               capability=list(torch.cuda.get_device_capability(0)), memory_gib=props.total_memory / GIB,
               multiprocessors=props.multi_processor_count, visible_devices=torch.cuda.device_count())
    fields = "name,uuid,driver_version,memory.total,power.draw,power.limit,clocks.sm,clocks.mem,mig.mode.current"
    try:
        smi = command(["nvidia-smi", "-i", nvidia_smi_uuid(gpu["uuid"]),
                       f"--query-gpu={fields}", "--format=csv,noheader,nounits"])
        gpu["nvidia_smi"] = dict(zip(fields.split(","), map(str.strip, smi.stdout.strip().split(",")), strict=True))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        gpu["nvidia_smi_error"] = type(error).__name__
    return dict(gpu=gpu, cpu_count=os.cpu_count(), cpu_affinity_count=len(os.sched_getaffinity(0)),
                torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                triton=triton.__version__, torchvision=torchvision.__version__, python=sys.version.split()[0],
                shm_gib=shutil.disk_usage("/dev/shm").total / GIB,
                whole_h200=(gpu["visible_devices"] == 1 and gpu["capability"] == [9, 0]
                            and "H200" in gpu["name"] and gpu["memory_gib"] >= 120))


def assemble_unit(folder, label, source):
    file = folder / f"{label}.cu"
    file.write_text(source)
    arch = "sm_90a"
    dump = {}
    for stage, args in (
        ("nvcc", ["nvcc", "-std=c++17", f"-arch={arch}", "-ptx", str(file), "-o", str(file.with_suffix(".ptx"))]),
        ("ptxas", ["ptxas", "-v", f"-arch={arch}", str(file.with_suffix(".ptx")), "-o", str(file.with_suffix(".cubin"))]),
    ):
        start = time.perf_counter()
        try:
            result = command(args, timeout=50)
        except (OSError, subprocess.SubprocessError) as error:
            detail = getattr(error, "stderr", "") or str(error)
            return dict(name=label, status="error", stage=stage, detail=str(detail)[-2500:])
        dump[stage] = dict(elapsed_s=time.perf_counter() - start, returncode=result.returncode,
                           stderr=result.stderr.strip())
    ptxas = dump["ptxas"]["stderr"]
    entries = re.findall(r"Compiling entry function '([^']+)'", ptxas)
    resources = re.findall(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", ptxas)
    return dict(name=label, status="ok" if entries else "error", architecture=arch,
                entry_count=len(entries), entries=entries,
                max_spill_stores_bytes=max((int(r[1]) for r in resources), default=None),
                max_spill_loads_bytes=max((int(r[2]) for r in resources), default=None),
                max_registers=max((int(n) for n in re.findall(r"Used (\d+) registers", ptxas)), default=None),
                compiler_lines=[line.strip() for line in ptxas.splitlines() if any(tag in line for tag in ("Compiling entry","bytes stack frame","Used "))],
                nvcc=dump["nvcc"], ptxas_returncode=dump["ptxas"]["returncode"],
                ptxas_elapsed_s=dump["ptxas"]["elapsed_s"])


def static_check():
    from alphabet.softball_lindblad_unified_flash import _source, kernel_spec
    import alphabet

    folder = Path(alphabet.__file__).parent
    units = {file.stem: file.read_text() for file in (
        folder / "anchored_fullrank_observable.cu", folder / "bdg_nambu_readout.cu",
        folder / "r7cd_nosoftnorm_cuda.cu", folder / "nambu_su11_rms.cu",
    )}
    for side in (7, 14):
        for backward in (False, True):
            label = f"unified_grouped_bf16_{side}_{'backward' if backward else 'forward'}"
            macro, _ = kernel_spec(side, side, torch.bfloat16, False, False, backward, True, grouped=True)
            units[label] = f"{_source()}\n{macro}\n"
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(assemble_unit, Path(tmp), label, source) for label, source in units.items()]
        results = [job.result() for job in jobs]
    versions = {}
    for tool in ("nvcc", "ptxas"):
        try:
            versions[tool] = command([tool, "--version"]).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            versions[tool] = None
    return dict(status="ok" if all(r["status"] == "ok" for r in results) else "error",
                architecture="sm_90a", tools=versions, units=results,
                scope="Offline assembly of selected runtime CUDA sources. Production NVRTC also emits generic compute_90 PTX.")


class Utilization:
    def __enter__(self):
        self.samples = []
        self.process = None
        try:
            self.process = subprocess.Popen([
                "nvidia-smi", "-i", nvidia_smi_uuid(torch.cuda.get_device_properties(0).uuid),
                "--query-gpu=utilization.gpu,utilization.memory,power.draw,clocks.sm,clocks.mem,temperature.gpu", "--format=csv,noheader,nounits", "-lms", "250",
            ], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self.thread = threading.Thread(target=self.read, daemon=True)
            self.thread.start()
        except OSError:
            pass
        return self

    def read(self):
        for line in self.process.stdout:
            value = line.strip()
            try:
                self.samples.append((time.perf_counter(),list(map(float,value.split(",")))))
            except ValueError:
                continue

    def __exit__(self, *_args):
        if self.process:
            self.process.terminate()
            self.process.wait(timeout=5)
            self.thread.join(timeout=1)
            self.process.stdout.close()


def category(name, host):
    key = name.lower()
    if host.startswith("audit.data") or host.startswith("audit.update"):
        return "H2D / GPU Aug / MixUp" if host.startswith("audit.data") else "AdamW / GradClip"
    for subsystem, pattern in SUBSYSTEMS.items():
        if re.search(pattern, key) or re.search(pattern, host.lower()):
            return subsystem
    return UNCLASSIFIED


def union_duration(intervals):
    busy = 0.0
    last = float("-inf")
    for start, end in sorted(intervals):
        busy += max(0.0, end - max(start, last))
        last = max(last, end)
    return busy


def analyze_trace(events, steps):
    window = next(e for e in events if e.get("name") == "audit.profile_window" and e.get("ph") == "X")
    start, end = window["ts"], window["ts"] + window["dur"]
    cpu = [e for e in events if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation")]
    op_by_id = {e.get("args", {}).get("External id"): e["name"] for e in cpu
                if e.get("args", {}).get("External id") is not None}
    scopes = defaultdict(list)
    for e in cpu:
        if e["name"] in ("audit.data", "audit.update"):
            scopes[e["tid"]].append((e["ts"], e["ts"] + e["dur"], e["name"]))
    launch_by_id = {}
    for e in events:
        args = e.get("args", {})
        if e.get("cat") not in ("cuda_runtime", "cuda_driver") or "correlation" not in args:
            continue
        host = next((name for left, right, name in scopes[e["tid"]] if left <= e["ts"] <= right),
                    op_by_id.get(args.get("External id"), ""))
        launch_by_id[args["correlation"]] = host

    kernels = defaultdict(lambda: [0.0, 0])
    subsystem_us = defaultdict(float)
    mixed = defaultdict(float)
    intervals = []
    kernel_subsystems = defaultdict(set)
    for event in events:
        if event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset") or event.get("ph") != "X":
            continue
        left, right = max(start, event["ts"]), min(end, event["ts"] + event["dur"])
        if right <= left:
            continue
        args = event.get("args", {})
        host = launch_by_id.get(args.get("correlation"), op_by_id.get(args.get("External id"), ""))
        name = event["name"]
        subsystem = category(name, host)
        elapsed = right - left
        subsystem_us[subsystem] += elapsed
        if subsystem == UNCLASSIFIED:
            mixed[name] += elapsed
        intervals.append((left, right))
        if event["cat"] == "kernel":
            kernels[name][0] += elapsed
            kernels[name][1] += 1
            kernel_subsystems[name].add(subsystem)
    if not kernels:
        raise RuntimeError("Kineto trace has no CUDA kernel intervals in the profile window")
    summed = sum(subsystem_us.values())
    busy = union_duration(intervals)
    wall = end - start
    return dict(
        kernels_per_step=sum(v[1] for v in kernels.values())/steps, steps=steps, wall_ms_per_step=wall / (1000 * steps),
        gpu_busy_union_ms_per_step=busy / (1000 * steps),
        summed_gpu_activity_ms_per_step=summed / (1000 * steps),
        gpu_busy_fraction=busy / wall,
        mixed_ms={k: v/(1000*steps) for k,v in sorted(mixed.items(),key=lambda x:-x[1])},
        top_kernels=[dict(name=name, calls=calls, ms_per_step=elapsed / (1000 * steps),
                          pct_summed_gpu_activity=100 * elapsed / summed,
                          subsystems=sorted(kernel_subsystems[name]))
                     for name, (elapsed, calls) in sorted(kernels.items(), key=lambda row: -row[1][0])],
        subsystems={**{label: dict(ms_per_step=subsystem_us[label] / (1000 * steps),
                                  pct_summed_gpu_activity=100 * subsystem_us[label] / summed)
                       for label in (*SUBSYSTEMS, UNCLASSIFIED)},
                    IDLE: dict(ms_per_step=(wall - busy) / (1000 * steps), pct_wall=100 * (wall - busy) / wall)},
        attribution="Kineto self CUDA activity duration. Subsystems use kernel names and CUDA launch correlation. "
                    "Overlapping device intervals count once for busy and may overlap in summed activity.",
    )


def profile_steps(one_step, steps, destination):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
        with record_function("audit.profile_window"):
            for _ in range(steps):
                one_step()
            torch.cuda.synchronize()
    trace.export_chrome_trace(str(destination))
    with destination.open() as source:
        return analyze_trace(json.load(source)["traceEvents"], steps)
