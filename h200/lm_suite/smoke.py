"""Smoke both production runner paths with tiny synthetic token shards."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from h200.saturation.telemetry import AuditStopped, Telemetry

from .candidate import MODELS, build, load_manifest, parameter_counts
from .suite import train
from .tokenize import (Progress, initialize_tokenizer, parquet_tokens, verify_manifest, write_corpus)


def tokenization_smoke(root):
    import tiktoken
    docs = [f"Document {i} in pinned shard order." for i in range(71)]
    files = ["000.parquet", "001.parquet"]
    for name, rows in zip(files, (docs[:33], docs[33:]), strict=True):
        pq.write_table(pa.table({"text": rows}), root / name, row_group_size=7)
    expected = tiktoken.get_encoding("gpt2").encode_ordinary_batch(docs)
    encoded = [row + [50256] for row in expected]
    events = []
    stop = False
    checked = 0

    class StopHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal checked
            assert self.path.startswith("/STOP?")
            checked += 1
            self.send_response(200)
            self.end_headers()
            if stop:
                self.wfile.write(b"STOP")

        def log_message(self, *_):
            pass

    previous_url = os.environ.get("H200_KILL_SWITCH_URL")
    with ThreadingHTTPServer(("127.0.0.1", 0), StopHandler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        os.environ["H200_KILL_SWITCH_URL"] = f"http://127.0.0.1:{server.server_port}/STOP"
        try:
            observer = Telemetry()
            def report(event, payload):
                if stop:
                    raise AssertionError("Unexpected telemetry after STOP")
                events.append((event, payload))
            observer.report = report
            out = root / "encoded"
            progress = Progress(observer, interval=50)
            with ProcessPoolExecutor(max_workers=2, initializer=initialize_tokenizer) as pool:
                stream = parquet_tokens(files, lambda name: root / name, pool, 2, progress)
                manifest = write_corpus(out, stream, 400, 3, 113, progress=progress, lookahead=1)
            (out / "data_manifest.json").write_text(json.dumps(manifest))
            verified = verify_manifest(out, 400, val_tokens=3, lookahead=1)
            actual = np.concatenate([np.fromfile(out / item["path"], dtype="<u2") for item in verified["train"]])
            assert actual.tolist() == [token for row in encoded[1:] for token in row][:401]
            assert [row["tokens_done"] for _, row in events] == list(range(50, 401, 50))
            assert set(row["parquet_file"] for _, row in events) == set(files)
            assert checked >= len(files) + len(events)

            stopper = Telemetry()
            def trigger(event, payload):
                nonlocal stop
                stop = True
            stopper.report = trigger
            progress = Progress(stopper, interval=50)
            try:
                with ProcessPoolExecutor(max_workers=2, initializer=initialize_tokenizer) as pool:
                    stream = parquet_tokens(files, lambda name: root / name, pool, 2, progress)
                    write_corpus(root / "stopped", stream, 400, 3, 113, progress=progress, lookahead=1)
            except AuditStopped:
                assert 100 <= progress.tokens < 110
                assert not (root / "stopped/data_manifest.json").exists()
            else:
                raise AssertionError("Tokenization continued after STOP")
        finally:
            if previous_url is None:
                os.environ.pop("H200_KILL_SWITCH_URL")
            else:
                os.environ["H200_KILL_SWITCH_URL"] = previous_url
            server.shutdown()
            thread.join()
    print(json.dumps(dict(ordered_local_parquet=True, exact_token_bytes=True, documents=len(docs),
                          progress=[row for _, row in events], stop_polled_inside_shard=True,
                          stop_checks=checked)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", choices=("125m",), default="125m")
    parser.add_argument("--candidate",type=Path,default=Path(__file__).with_name("candidate.json"))
    cli=parser.parse_args()
    selected=load_manifest(cli.candidate,cli.size) if cli.candidate else None
    if torch.cuda.is_available():
        raise RuntimeError("Run this smoke test on the Mac CPU")
    torch.set_num_threads(1)
    counts = parameter_counts(cli.size, selected)
    assert counts == {"alphabet_lm": 123_361_536, "llama": 123_587_328}
    model, _ = build("alphabet_lm", cli.size, selected)
    model.eval()
    assert not model.config.gradient_checkpointing
    with torch.inference_mode():
        tokens = torch.zeros((1, 2), dtype=torch.long)
        _, prefill = model(tokens, return_state=True)
        _, decode = model.step(tokens[:, 0])
    for stage, cache in (("prefill", prefill), ("decode", decode)):
        assert len(cache) == 12 and all(layer.recurrent.dtype == torch.float32 for layer in cache)
        memory = sum(layer.recurrent.nbytes for layer in cache)
        assert memory == 288 * 1024
        print(json.dumps(dict(phase=stage, recurrent_state_bytes=memory, state_dtype="float32",
                              conv_history_bytes=sum(layer.conv_history.nbytes for layer in cache))))
    del model, prefill, decode
    print(json.dumps(dict(parameters=counts)))
    events=[]
    observer=SimpleNamespace(report=lambda event,row: events.append((event,row)),check_stop=lambda:None)
    with TemporaryDirectory(prefix="alphabet-lm-synthetic-") as folder:
        root=Path(folder)
        tokenization_smoke(root)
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
    updates = [row for event, row in events if event == "train"]
    assert [row["tokens"] for row in updates] == [16, 29, 16, 29]
    assert all(row["graph_breaks"] == 0 and np.isfinite(row["loss"]) for row in updates)
    for event, row in events:
        if event in ("train", "length_extrapolation"):
            print(json.dumps(dict(event=event, **row), allow_nan=False))
        if event == "deep_audit_layer" and row["model"] == "alphabet_lm":
            assert set(row["poles"]) == {f"P{i}" for i in range(8)}
            assert all({"delta", "theta_1", "theta_2"} <= pole.keys() for pole in row["poles"].values())
            assert row["max_cc_t_plus_dd_t_defect"] < 1e-5
            print(json.dumps(dict(event=event, **row), allow_nan=False))
    assert all(row["audited_layers"]==12 for event,row in events if event=="stage_complete")
    for name in MODELS:
        subset=[(event,row) for event,row in events if row["model"]==name]
        print(json.dumps(dict(model=name,events=dict(Counter(event for event,_ in subset)),
                              evaluation_lengths=[r["length"] for e,r in subset if e=="length_extrapolation"],
                              graph_breaks=0,checkpoints=0),allow_nan=False))


if __name__=="__main__":
    main()
