"""CPU-only contract checks for the immutable deployment."""
import json
import math
import os

import numpy as np
import torch
from torch.nn import functional as F

from alphabet.fixed_graph import signature
from alphabet.image_layers import LivePolewiseComplexRMS, fold_terminal_rms_for_inference
from alphabet.training_compiler import Even42TrainingCudaGraph
import raw_evaluation as evaluation
import recipe as r
from telemetry import MAX_BODY, encode
from train import RunTelemetry, event_context, update_lrs


def check_graph_batch_signatures():
    inputs = torch.randn(16, 3, 16, 16, dtype=torch.float32).contiguous(memory_format=torch.channels_last)
    targets = torch.arange(16, dtype=torch.int64)
    modes = (("no_mix", 285, 0), ("mixup", 285, 12), ("cutmix", 285, 3), ("clean", 286, 0))
    reference = tuple(map(signature, (inputs, targets, targets, inputs.new_empty(()), inputs.new_empty(()))))
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        weight, smoothing = r.graph_scalars(inputs.device)
        for mode, epoch, seed in modes:
            level, enabled = r.phase(epoch)
            smoothing.fill_(level)
            batch = r.graph_batch(
                inputs.clone(), targets, np.random.default_rng(seed),
                torch.Generator().manual_seed(seed), enabled, weight, smoothing,
            )
            assert tuple(map(signature, batch)) == reference, mode
            assert batch[3] is weight and batch[4] is smoothing
            assert math.isclose(smoothing.item(), level, rel_tol=1e-7)
            if mode in ("mixup", "cutmix"):
                assert not batch[0].equal(inputs) and 0 < weight.item() < 1
                assert batch[2].sort().values.equal(targets)
            else:
                assert batch[0].equal(inputs) and batch[2].equal(targets) and weight.item() == 1
    finally:
        torch.set_default_dtype(original_dtype)
    return [mode for mode, _, _ in modes]


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    model = r.build("cpu")
    assert isinstance(model.classifier.affine.standardizer, LivePolewiseComplexRMS)
    assert Even42TrainingCudaGraph._check_model(model) > 0
    optimizer = r.build_optimizer(model)
    expected = {
        "standard": (145, 1_615_904, 0.020),
        "unitary_cayley": (6, 3_072, 0.004),
        "bias_norm": (43, 4_040, 0.0),
        "modal_analysis": (1, 4_096, 0.0),
        "pole_geometry": (72, 3_584, 0.0),
        "obs_direction": (17, 32_768, 0.0),
    }
    seen, groups = set(), {}
    for group in optimizer.param_groups:
        name = group["name"]
        ids = {id(p) for p in group["params"]}
        count = sum(p.numel() for p in group["params"])
        assert ids.isdisjoint(seen) and len(ids) == len(group["params"])
        seen.update(ids)
        assert (len(ids), count, group["weight_decay"]) == expected[name]
        assert group["betas"] == (0.9, 0.999) and group["fused"]
        assert math.isclose(group["lr"].item(), r.PEAK_LR / (3 if name == "modal_analysis" else 1),
                            rel_tol=1e-7)
        groups[name] = dict(tensors=len(ids), coordinates=count, wd=group["weight_decay"],
                            peak_lr=r.PEAK_LR * r.lr_multiplier(name))
    assert seen == {id(p) for p in model.parameters()}
    lrs = [group["lr"] for group in optimizer.param_groups]
    update_lrs(optimizer, r.MIN_LR)
    for group, slot in zip(optimizer.param_groups, lrs, strict=True):
        assert group["lr"] is slot
        assert math.isclose(slot.item(), r.MIN_LR * r.lr_multiplier(group["name"]), rel_tol=1e-7)
    warmup_updates = r.WARMUP * r.STEPS
    rates = [r.learning_rate(step) for step in range(r.EPOCHS * r.STEPS)]
    assert r.STEPS == 625 and len(rates) == 187_500
    assert rates[0] == rates[-1] == 1e-6 and rates[warmup_updates - 1] == 0.005
    assert all(a < b for a, b in zip(rates, rates[1:warmup_updates]))
    assert all(a > b for a, b in zip(rates[warmup_updates - 1:], rates[warmup_updates:]))
    assert r.phase(285) == (0.10, True) and r.phase(286) == (0.00, False)
    assert [e for e in range(1, 301) if r.validate_at(e)] == [*range(10, 281, 10), *range(285, 301)]
    assert r.milestone_at(285) and r.milestone_at(300)
    logits = torch.randn(16, 1000)
    targets = torch.arange(16)
    partner = targets.flip(0)
    weight = torch.tensor(0.4)
    smoothing_slot = torch.tensor(0.10)
    ref = 0.4 * F.cross_entropy(logits, targets, label_smoothing=0.10)
    ref += 0.6 * F.cross_entropy(logits, partner, label_smoothing=0.10)
    torch.testing.assert_close(r.objective(logits, targets, partner, weight, smoothing_slot), ref)
    smoothing_slot.zero_()
    weight.fill_(1.0)
    torch.testing.assert_close(r.objective(logits, targets, targets, weight, smoothing_slot),
                               F.cross_entropy(logits, targets))
    batch_modes = check_graph_batch_signatures()
    with torch.inference_mode():
        model.train()
        sample = torch.randn(1, 3, 224, 224).contiguous(memory_format=torch.channels_last)
        model(sample)
        model.eval()
        frozen, *_, descriptors = model(sample)
        assert descriptors.shape == (1, 512) and frozen.isfinite().all()
        fold_terminal_rms_for_inference(model)
        folded = model(sample)[0]
        fold_error = (frozen - folded).abs().max().item()
        assert fold_error < 1e-3
        matrices = evaluation.spectral_matrices(model)
        assert matrices["max_w_ch_kappa"] == 1.0 and matrices["min_lambda_gamma"] > 0.0
    payload = dict(**event_context(300, 187_500), frozen_raw={"top1": 0.5},
                   folded_raw={"top1": 0.5}, spectral_audit=matrices)
    receiver_packet = encode(dict(run_id=r.RUN_ID, event="final_summary", sequence=1,
                                  utc_time="2026-12-08T00:00:00+00:00", data=payload))
    assert len(receiver_packet) < MAX_BODY and json.loads(receiver_packet)["data"] == payload
    http_status = None
    if os.environ.get("H200_TELEMETRY_URL"):
        observer = RunTelemetry(run_id=r.RUN_ID + "-fix-preflight")
        observer.report("cpu_preflight", payload)
        assert observer.delivered and observer.last_http_status == 200
        http_status = observer.last_http_status
    print(encode(dict(groups=groups, updates=len(rates), warmup_updates=warmup_updates,
                      phase_285=r.phase(285), phase_286=r.phase(286),
                      graph_batch_signatures=batch_modes, telemetry_http_status=http_status,
                      fold_max_error=fold_error, final_packet_bytes=len(receiver_packet),
                      torch=torch.__version__)).decode())


if __name__ == "__main__":
    main()
