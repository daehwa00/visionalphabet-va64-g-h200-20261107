"""Smoke both production runner paths with tiny synthetic token shards."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from .candidate import MODELS, load_manifest, parameter_counts
from .suite import train
from .tokenize import ordered_tokens, verify_manifest, write_corpus


class FixtureEncoder:
    eot_token = 50256

    @staticmethod
    def encode_ordinary(text):
        return [int(text)]


def initialize_fixture():
    from . import tokenize
    tokenize.encoder = FixtureEncoder()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size",choices=("125m","350m"),default="125m")
    parser.add_argument("--candidate",type=Path)
    cli=parser.parse_args()
    selected=load_manifest(cli.candidate,cli.size) if cli.candidate else None
    if torch.cuda.is_available():
        raise RuntimeError("Run this smoke test on the Mac CPU")
    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=2,initializer=initialize_fixture) as pool:
        rows=ordered_tokens(({"text":str(i)} for i in range(71)),pool,2)
        assert [row.tolist() for row in rows]==[[i,50256] for i in range(71)]
    print(json.dumps(dict(ordered_parallel_tokenizer=True,documents=71,workers=2)))
    events=[]
    observer=SimpleNamespace(report=lambda event,row: events.append((event,row)),check_stop=lambda:None)
    with TemporaryDirectory(prefix="alphabet-lm-synthetic-") as folder:
        root=Path(folder)
        records=iter(np.arange(offset,offset+13,dtype="<u2")%64 for offset in range(0,512,13))
        manifest=write_corpus(root,records,128,64,37)
        (root/"data_manifest.json").write_text(json.dumps(manifest))
        verified=verify_manifest(root,128,val_tokens=64)
        valid=np.fromfile(root/"val.bin",dtype="<u2")
        training=np.fromfile(root/"train_000.bin",dtype="<u2")
        assert int(valid[-1])==63 and int(training[0])==1
        args=SimpleNamespace(size=cli.size,data=root,output=root)
        digest=hashlib.sha256(json.dumps(verified).encode()).hexdigest()
        for name in MODELS:
            rows=train(name,args,selected,torch.device("cpu"),observer,digest,smoke=True)
            assert tuple(rows)==(4,8,16,32,64)
        assert not list(root.glob("**/*.pt"))
    assert sum(event=="deep_audit_layer" for event,row in events)==24
    assert all(row["graph_breaks"]==0 for event,row in events if event=="train")
    assert all(row["audited_layers"]==12 for event,row in events if event=="stage_complete")
    for name in MODELS:
        subset=[(event,row) for event,row in events if row["model"]==name]
        print(json.dumps(dict(model=name,events=dict(Counter(event for event,_ in subset)),
                              evaluation_lengths=[r["length"] for e,r in subset if e=="length_extrapolation"],
                              graph_breaks=0,checkpoints=0),allow_nan=False))
    for size in ("125m","350m"):
        counts=parameter_counts(size,selected if cli.size==size else None)
        assert abs(counts["alphabet_lm"]/counts["llama"]-1)<.05
        print(json.dumps(dict(preset=size,parameters=counts)))


if __name__=="__main__":
    main()
