"""Offline callback contract probe. Use with --hook-module va_v1.hook_test."""

import os
from pathlib import Path
import json


def on_checkpoint_saved(path, kind, epoch):
    assert kind in {"latest", "best"} and Path(path).is_file()
    assert Path(path).name == kind + ".pt"
    print("hook.saved", kind, epoch, flush=True)


def should_stop():
    print("hook.check", flush=True)
    return (os.environ.get("VA_TEST_STOP") == "1", "contract test")


def on_epoch_end(metrics):
    for key in (
        "epoch",
        "val_top1",
        "val_top5",
        "val_ce",
        "train_loss",
        "grad_norm",
        "img_s",
    ):
        assert key in metrics
    json.dumps(metrics, allow_nan=False)
    print("hook.epoch", metrics["epoch"], flush=True)
