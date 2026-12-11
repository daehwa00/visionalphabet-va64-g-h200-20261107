"""Smoke both production runner paths with tiny synthetic token shards."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from .candidate import MODELS, build, load_manifest, parameter_counts
from .pod_preflight import compiler_metrics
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
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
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
        assert [r["step"] for e, r in subset if e == "validation"] == [0, 1, 2]
        updates = [r for e, r in subset if e == "train"]
        assert [r["step"] for r in updates] == [1, 2]
        assert all(math.isfinite(r[k]) for r in updates for k in ("loss", "grad_norm"))
        print(json.dumps(dict(model=name,events=dict(Counter(event for event,_ in subset)),
                              evaluation_lengths=[r["length"] for e,r in subset if e=="length_extrapolation"],
                              updates=updates, graph_breaks=0,checkpoints=0),allow_nan=False))
    for event, row in events:
        if event == "deep_audit_layer" and row["model"] == "alphabet_lm":
            assert set(row["poles"]) == {f"P{i}" for i in range(8)}
            assert all(0 <= p["beta_mean"] <= 2 and 0 <= p["r_eff_negative_fraction"] <= 1
                       for p in row["poles"].values())
            assert 1e-4 <= row["delta_min"] <= row["delta_max"] <= 4
            assert row["max_m_norm_over_decay"] <= 1 + 1e-6
            print(json.dumps(row, allow_nan=False))
    for size in ("125m","350m"):
        counts=parameter_counts(size,selected if cli.size==size else None)
        assert abs(counts["alphabet_lm"]/counts["llama"]-1)<.05
        print(json.dumps(dict(preset=size,parameters=counts)))
    if cli.size == "125m":
        counts = parameter_counts(cli.size, selected)
        assert counts == {"alphabet_lm": 123_601_536, "llama": 123_587_328}
        model, _ = build("alphabet_lm", cli.size, selected)
        with torch.inference_mode():
            _, caches = model.eval().step(torch.zeros(1, 1, dtype=torch.long))
        assert len(caches) == 12
        assert all(c.recurrent.dtype == torch.float32 and c.recurrent.shape == (1, 32, 8, 12, 2)
                   for c in caches)
        state_bytes = sum(c.recurrent.nbytes for c in caches)
        assert state_bytes == 288 * 1024
        print(json.dumps(dict(fp32_recurrent_state_bytes=state_bytes,
                              gap_percent=100 * (counts["alphabet_lm"] / counts["llama"] - 1))))
    diagnostic = ("ptxas info : Compiling entry function 'test' for 'sm_90'\n"
                  "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads")
    assert compiler_metrics(diagnostic)["kernels"] == 1
    for invalid in (diagnostic.replace("0 bytes spill stores", "4 bytes spill stores"), ""):
        try:
            compiler_metrics(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Compiler check accepted invalid diagnostics")


if __name__=="__main__":
    main()
