"""Gate the selected sm_90 model kernels before the first optimizer update."""
from pathlib import Path
import re,subprocess,hashlib,json
import triton
from va_v10_build import resource_rows

def native():
    rows=[]
    for name in ('va_v10_serial','va_v10_quadrature','va_v12_optimizer'):
        rows.extend(resource_rows(Path('cache')/(name+'.log'),name))
    verify(rows)
    return rows

def verify(rows):
    assert rows and all(r['architecture'] in ('sm_90','sm_90a') for r in rows)
    bad=[r for r in rows if r['spill_store_bytes'] or r['spill_load_bytes']]
    if bad:
        raise RuntimeError('sm90 spills: '+json.dumps(bad[:4]))

def start():
    import va_v103_collect as collector
    def keep(self):
        if self.module is None and not self.name.startswith(('triton_','decompose_','cuda_')):
            p=Path('build/triton-ptx')
            p.mkdir(parents=True,exist_ok=True)
            (p/(self.hash+'.ptx')).write_text(self.asm['ptx'])
        return collector.handles(self)
    collector.CompiledKernel._init_handles=keep

def assemble(p,selected=None):
    text=p.read_bytes()
    target=re.search(rb'\.target (sm_[0-9]+a?)',text).group(1).decode()
    assert target in ('sm_90','sm_90a'),target
    log=p.with_suffix('.log')
    ptxas=str(Path(triton.__file__).parent/'backends/nvidia/bin/ptxas')
    with log.open('w') as f:
        rc=subprocess.call([ptxas,'-arch='+target,'-v',str(p),'-o',str(p.with_suffix('.cubin'))],stdout=f,stderr=subprocess.STDOUT)
    if rc:raise RuntimeError(log.read_text()[-600:])
    rows=resource_rows(log,p.stem)
    return [r for r in rows if selected is None or r['entry'] in selected]

def finish(aot):
    root=Path('build/active')
    launches=set(tuple(line.split()) for line in (root/'entries.txt').read_text().splitlines())
    nv=[]
    for p in root.glob('*.ptx'):
        names={name for key,name in launches if key==p.stem}
        if names:nv.extend(assemble(p,names))
    tt=[]
    for p in Path('build/triton-ptx').glob('*.ptx'):
        tt.extend(assemble(p))
    verify(nv)
    verify(tt)
    rows=aot+nv+tt
    digest=hashlib.sha256(json.dumps(sorted(rows,key=lambda r:(r['module'],r['entry'])),sort_keys=True).encode()).hexdigest()
    return dict(target='sm_90',native=len(aot),nvrtc=len(nv),triton=len(tt),entries=len(rows),
                spill_store_bytes=0,spill_load_bytes=0,sha256=digest)
