"""Read-only source provenance for AOT forward and backward nodes."""
import json
from pathlib import Path
import re

def instrument(prefix):
    from alphabet.training_compiler import _Even42MatrixExpLowering
    previous=_Even42MatrixExpLowering.__call__
    def audit(self,graph):
        nodes={}
        for n in graph.nodes:
            if n.op!="call_function":continue
            v=n.meta.get("val")
            shape=getattr(v,"shape",None)
            if shape is None:continue
            stack=n.meta.get("stack_trace","") or ""
            locations=[line.strip()[:310] for line in stack.splitlines()
                       if any(k in line for k in ("memory_backbone","nambu","gated_post_fusion","post_fusion","same_resolution","backbone.stage","augment","linear.py"))]
            modules=list((n.meta.get("nn_module_stack") or {}).keys())
            origin=n.meta.get("source_fn_stack") or ()
            nodes[n.name]=dict(shape=list(map(str,shape)),modules=modules[-3:],source=[str(o[0]) for o in origin[-3:]],sites=locations[-3:])
        with Path(prefix+".lowered").open("a") as file:file.write(json.dumps(nodes)+"\n")
        return previous(self,graph)
    _Even42MatrixExpLowering.__call__=audit

def lookup(metadata,path):
    lowered=Path(str(path)+".lowered")
    if not lowered.exists():return {}
    names=set(re.findall(r"[A-Za-z_]\w*",metadata))
    matches={}
    for ln in lowered.read_text().splitlines():
        nodes=json.loads(ln)
        for n in names.intersection(nodes):matches[n]=nodes[n]
        for n,info in nodes.items():
            if names.intersection(info["source"]) and (info["modules"] or info["sites"]):
                matches.setdefault(n,info)
    return dict(list(matches.items())[:10])
