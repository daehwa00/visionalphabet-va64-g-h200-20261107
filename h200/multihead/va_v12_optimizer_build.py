from pathlib import Path
import argparse,subprocess,csv,json
from va_v10_build import resource_rows
p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--architectures',default='86,89,90');a=p.parse_args();a.output_dir.mkdir(exist_ok=True,parents=True)
flags=[]
for arch in a.architectures.split(','):flags+=['-gencode',f'arch=compute_{arch},code=sm_{arch}']
log=a.output_dir/'optimizer.ptxas.log'
with log.open('w') as f:subprocess.run(['nvcc','-O3','-std=c++17','-shared','-Xcompiler=-fPIC','-Xptxas=-v',*flags,str(Path(__file__).with_name('va_v12_optimizer.cu')),'-o',str(a.output_dir/'va_v12_optimizer.so')],stdout=f,stderr=subprocess.STDOUT,check=True)
rows=resource_rows(log,'va_v12_optimizer')
with (a.output_dir/'compiler_resources.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
spills=sum(bool(x['spill_store_bytes'] or x['spill_load_bytes']) for x in rows);print(json.dumps(dict(entries=len(rows),spilling_entries=spills)),flush=True);assert not spills
