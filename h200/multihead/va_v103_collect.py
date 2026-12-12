from alphabet.cuda_nvrtc import _CudaModule
from pathlib import Path
import hashlib
import runpy
from triton.compiler import CompiledKernel
root=Path("build/active");root.mkdir(parents=True,exist_ok=True)
init=_CudaModule.__init__
launch=_CudaModule.launch
seen=set()

def init_module(self,image,device):
    raw=bytes(image).rstrip(b"\0")
    self.artifact_digest=hashlib.sha256(raw).hexdigest()[:16]
    if b".target " in raw: (root/(self.artifact_digest+".ptx")).write_bytes(raw)
    init(self,image,device)

def record_launch(self,name,*a,**kw):
    pair=(self.artifact_digest,name)
    if pair not in seen:
        seen.add(pair)
        with (root/"entries.txt").open("a") as f: print(*pair,file=f)
    return launch(self,name,*a,**kw)

_CudaModule.__init__=init_module
_CudaModule.launch=record_launch
# Keep the precise custom IR selected by the release graph, including cache hits.
# Whole-graph generated kernels and vendor GEMM autotuning are excluded.
handles=CompiledKernel._init_handles
def keep_ir(self):
    if self.module is None and not self.name.startswith(("triton_","decompose_","cuda_")):
        folder=Path("cache/release-triton")/self.hash
        folder.mkdir(parents=True,exist_ok=True)
        for name,source in self.metadata_group.items():
            if name.endswith((".ttir",".json")) and not name.startswith("__grp__"):
                (folder/Path(name).name).write_bytes(Path(source).read_bytes())
    return handles(self)
CompiledKernel._init_handles=keep_ir

import alphabet.factorized_reader_kernels as reader
reader_launch=reader._launch_reader_cuda
def track_reader(module,operation,*a,**kw):
    pair=(module.artifact_digest,"reader_"+operation)
    if pair not in seen:
        seen.add(pair)
        with (root/"entries.txt").open("a") as f: print(*pair,file=f)
    return reader_launch(module,operation,*a,**kw)
reader._launch_reader_cuda=track_reader
runpy.run_module("va_v103_benchmark",run_name="__main__")
