"""Compile both Quadrature Coupling libraries and audit every CUDA entry."""
import argparse,csv,json,re,subprocess
from pathlib import Path

def resource_rows(log,module):
    text=Path(log).read_text();rows=[]
    pattern=r"Compiling entry function '([^']+)' for '(sm_[0-9]+a?)'"
    matches=list(re.finditer(pattern,text))
    for index,match in enumerate(matches):
        body=text[match.end():matches[index+1].start() if index+1<len(matches) else len(text)]
        name,arch=match.groups()
        own=body.split('Function properties for '+name,1)[-1].split('ptxas info    : Function properties for ',1)[0]
        reg=re.search(r'Used ([0-9]+) registers',own)
        if reg is None:raise RuntimeError(f'Missing register count: {name}')
        def maximum(pattern):return max((int(v) for v in re.findall(pattern,own)),default=0)
        rows.append(dict(module=module,architecture=arch,entry=name,registers=int(reg.group(1)),shared_bytes=maximum(r'([0-9]+) bytes smem'),stack_bytes=maximum(r'([0-9]+) bytes stack frame'),spill_store_bytes=maximum(r'([0-9]+) bytes spill stores'),spill_load_bytes=maximum(r'([0-9]+) bytes spill loads')))
    if not rows:raise RuntimeError(f'No entries parsed: {log}')
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,required=True);parser.add_argument('--nvcc',default='nvcc');parser.add_argument('--architectures',default='86,89,90');parser.add_argument('--linked-only',action='store_true');args=parser.parse_args()
    source=Path(__file__).resolve().parent;args.output_dir.mkdir(parents=True,exist_ok=True);rows=[]
    modules = ('va_v10_serial',) if args.linked_only else ('va_v10_quadrature','va_v10_serial','va_bd_serial')
    for module in modules:
        log=args.output_dir/(module+'.ptxas.log')
        command=[args.nvcc,'-O3','--use_fast_math','-std=c++17','-shared','-Xcompiler=-fPIC','-Xptxas=-v']
        for arch in args.architectures.split(','):command+=['-gencode',f'arch=compute_{arch},code=sm_{arch}']
        command+=[str(source/(module+'.cu')),'-o',str(args.output_dir/(module+'.so'))]
        with log.open('w') as stream:subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True)
        rows+=resource_rows(log,module)
    path=args.output_dir/'compiler_resources.csv'
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    spills=[row for row in rows if row['spill_store_bytes'] or row['spill_load_bytes']]
    print(json.dumps(dict(entries=len(rows),architectures=sorted({row['architecture'] for row in rows}),spilling_entries=len(spills),csv=str(path))),flush=True)
    if spills:raise RuntimeError(f'{len(spills)} entries have register spills')

if __name__=='__main__':main()
