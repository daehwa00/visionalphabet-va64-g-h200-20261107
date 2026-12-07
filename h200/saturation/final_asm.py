"""Collect assembly diagnostics for the kernels loaded by the qualification run."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

NATIVE=("unified_tile","channel_forward","channel_backward","r7cd_nosoftnorm_forward_bf16_native","r7cd_nosoftnorm_backward_bf16_native")
TRITON=("_rmsnorm_backward_kernel","_swiglu_vec2d_kernel","_pole_residual_kernel")
def observe(root):
    from alphabet.cuda_nvrtc import _CudaModule
    init,load=_CudaModule.__init__,_CudaModule.load_function
    def initialize(self,image,device):
        init(self,image,device);self._qualification_image=image
    def attach(self,name,shared):
        load(self,name,shared)
        if name not in NATIVE and not ("r7cd_nosoftnorm" in name and "native" in name):return
        ptx=ctypes.string_at(self._qualification_image)
        sha=hashlib.sha256(ptx).hexdigest()
        directory=root/"asm-native"/sha
        directory.mkdir(parents=True,exist_ok=True)
        (directory/"input.ptx").write_bytes(ptx)
        (directory/(name+".json")).write_text(json.dumps(dict(symbol=name,dynamic_limit=shared)))
    _CudaModule.__init__,_CudaModule.load_function=initialize,attach

def assemble(ptx,symbol,source):
    s=ptx.read_bytes()
    target=re.search(rb"\.target\s+(sm_\w+)",s)[1].decode()
    with tempfile.TemporaryDirectory() as folder:
        p=subprocess.run(["ptxas","-v","-arch="+target,"-e",symbol,str(ptx),"-o",folder+"/obj"],capture_output=True,text=True)
    m=re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",p.stderr)
    regs=re.search(r"Used (\d+) registers",p.stderr)
    return dict(symbol=symbol,source=source,sha256=hashlib.sha256(s).hexdigest(),target=target,
                registers=int(regs[1]) if regs else None,
                stack_store_load=list(map(int,m.groups())) if m else None,ptxas=p.stderr[-650:],rc=p.returncode)

def collect(root,control=False):
    rows=[];seen=set()
    for info in (() if control else sorted((root/"asm-native").glob("*/*.json"))):
        symbol=json.loads(info.read_text())['symbol']
        rows.append(assemble(info.parent/"input.ptx",symbol,"loaded NVRTC module"))
    directories = (root/"control-triton", root/"archived-inductor") if control else (root/"production-triton", root/"final-inductor", root/"unified-dump")
    for top in directories:
        for p in top.rglob("*.ptx"):
            if not any(v in p.name for v in TRITON):continue
            data=p.read_bytes()
            for sym in re.findall(rb"\.entry\s+([\w$]+)",data):
                symbol=sym.decode()
                if not any(v in symbol for v in TRITON):continue
                key=(hashlib.sha256(data).hexdigest(),symbol)
                if key in seen:continue
                seen.add(key);rows.append(assemble(p,symbol,"Triton compiled cache"))
    return rows
