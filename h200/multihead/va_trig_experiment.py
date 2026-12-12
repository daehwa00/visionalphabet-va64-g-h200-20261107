import csv
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from alphabet.image_layers import fold_terminal_rms_for_inference
from v8_backbone import TRIG_RESINIT
import evaluation
from imagenet_compact_manifest import CompactImageFolder
from subset import FILENAME_SHA256, check_manifest
import suite

BASE = "f1e6e679635ae7ac0a202ccd27149e10dcfe789c+VA-V10-Trig-ResInit"
VARIANT = TRIG_RESINIT
ROOT = Path("run")
DATA = Path.home() / "data/ImageNet100"
ROOT.mkdir(exist_ok=True)

def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)

def trajectory_row(epoch):
    validation = epoch["validation_raw"]
    return dict(epoch=epoch["epoch"], update=epoch["global_step"], raw_top1=validation["top1"],
                raw_top5=validation["top5"], raw_ce=validation["ce"], train_ce=epoch["train_loss"],
                throughput_img_s=epoch["throughput_img_s"], peak_allocated_gib=epoch["peak_allocated_gib"],
                peak_reserved_gib=epoch["peak_reserved_gib"])


def refresh_trajectory():
    with (ROOT / "events.jsonl").open() as source:
        records = (json.loads(line) for line in source)
        epochs = {record["epoch"]: record for record in records if record["event"] == "epoch"}
    rows = [trajectory_row(epoch) for _, epoch in sorted(epochs.items())]
    if rows:
        path = ROOT / "trajectory.csv"
        temporary = path.with_suffix(".tmp")
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)


class Journal:
    stop = False
    def check_stop(self):
        self.stop = Path("STOP").exists()
        if self.stop:
            raise RuntimeError("Stop requested")
    def report(self, event, values):
        with (ROOT / "events.jsonl").open("a") as handle:
            print(json.dumps(dict(event=event, **values), allow_nan=False), file=handle, flush=True)
        if event == "epoch":
            refresh_trajectory()
        if event != "progress":
            print(event, values, flush=True)

def train(device):
    assert (suite.r.SEED, suite.r.EPOCHS, suite.r.STEPS, suite.r.BATCH) == (501, 100, 1015, 128)
    for split in ("train", "val"):
        base = DATA / split
        manifest = CompactImageFolder(base, None, None)
        check_manifest(manifest, split)
        names = sorted(Path(manifest.sample(i)[0]).relative_to(base).as_posix().encode()
                       for i in range(len(manifest)))
        assert hashlib.sha256(b"\n".join(names)).hexdigest() == FILENAME_SHA256[split]
    model = suite.r.build(VARIANT, device)
    optimizer = suite.r.build_optimizer(model)
    start = suite.resume(ROOT, model, optimizer, BASE)
    if start == suite.r.EPOCHS:
        return
    events = suite.StageEvents(Journal(), 0, VARIANT)
    # Keep worker assignment and seeded augmentation intact with a smaller host queue.
    import train_data
    train_data.TRAIN_PREFETCH = 1
    evaluation.CLEAN_WORKERS = 8
    training = suite.setup_loader(DATA)
    assert training[0].batch_size == suite.r.BATCH
    events.report("loader", dict(train_workers=training[0].num_workers,
                                 train_prefetch=training[0].prefetch_factor, resume_epoch=start))
    validation = evaluation.sequential_loader(DATA, "val", workers=4, batch_size=128, persistent=True)
    try:
        suite.train(model, optimizer, training, validation, start, device, events, ROOT, BASE,
                    validate_every_epoch=True)
    finally:
        suite.data.close_persistent_loader(validation)

def load_raw(device):
    raw = torch.load(ROOT / "epoch-100.pt", map_location="cpu", weights_only=True)
    assert (raw["commit"], raw["epoch"], raw["global_step"]) == (BASE, 100, 101500)
    model = suite.r.build(VARIANT, device)
    model.load_state_dict(raw["model"], strict=True)
    return model.eval()

def pairwise(head, desc):
    values = head.standardizer(desc).unflatten(-1, (16, 32)).transpose(0, 1).contiguous()
    weights = head.linear.weight.unflatten(-1, (16, 32)).permute(1, 2, 0).contiguous()
    parts = torch.bmm(values, weights)
    while len(parts) > 1:
        parts = parts[0::2] + parts[1::2]
    return parts[0] + head.linear.bias

def score(head, descriptors, labels):
    rows = {}
    for name, size in (("native_128", 128), ("native_256", 256), ("pairwise", 128)):
        groups = descriptors.split(size)
        output = torch.cat([
            (pairwise(head, group) if name == "pairwise"
             else head(F.pad(group, (0, 0, 0, size - len(group))))[:len(group)])
            for group in groups
        ])
        assert output.dtype == torch.float32 and output.isfinite().all()
        stats = evaluation.scores(output, labels, calibration=True)
        stats["ece_at_temperature"] = evaluation.golden.expected_calibration_error(
            output / stats["temperature"], labels, bins=15)
        rows[name] = (output, stats)
    return rows

@torch.inference_mode()
def evaluate(device, precision):
    check = Journal().check_stop
    evaluation.CLEAN_WORKERS = 8
    current = load_raw(device)
    validation = evaluation.sequential_loader(DATA, "val", workers=4, batch_size=128)
    with evaluation.descriptor_precision(current, precision):
        rms = evaluation.freeze_full_dataset_rms(current, DATA, device, check, 128)
        descriptors, labels = evaluation.validation_descriptors(current, validation, device, check, precision)
    assert rms["samples"] == 130000 and len(labels) == 5000
    frozen = score(current.classifier.affine, descriptors, labels)
    if precision == "fp32":
        suite.atomic_save(dict(model=current.cpu().state_dict()), ROOT / "frozen-fp32.pt")
        current.to(device=device, memory_format=torch.channels_last)
    fold_terminal_rms_for_inference(current)
    folded = score(current.classifier.affine, descriptors, labels)
    modes = {}
    for name, (ref, ref_score) in frozen.items():
        output, folded_score = folded[name]
        modes[name] = dict(fold_error=float((ref - output).abs().max()), frozen=ref_score, folded=folded_score)
    save_json(ROOT / f"eval-{precision}.json", dict(precision=precision, clean_rms=rms, modes=modes))
    assert modes["native_128"]["fold_error"] <= 1e-5, modes["native_128"]["fold_error"]

if __name__ == "__main__":
    action, *args = sys.argv[1:]
    device = suite.configure_runtime()
    if action == "train":
        train(device)
    elif action == "evaluate":
        evaluate(device, args[0])
    else:
        raise ValueError(action)
