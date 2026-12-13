"""Single RAW runner. Execute with python -u -m va_v1.train or torchrun."""

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
import numpy as np
import torch
import torch.distributed as dist
import recipe
from .core import RECIPES, Engine, build
from .data import loaders
from .safety import (
    Stop,
    Diverged,
    atomic,
    digest,
    install_term,
    finite_tree,
    require_all,
)
from .metrics import clean, validate, total


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=RECIPES, required=True)
    p.add_argument("--dataset", choices=["in1k", "in100"], default="in1k")
    p.add_argument(
        "--data-root", type=Path, default=Path(os.getenv("VA_DATA", "/data/imagenet"))
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--resume", nargs="?", const="auto")
    p.add_argument("--hook-module", default=os.getenv("VA_HOOK_MODULE"))
    p.add_argument("--allow-custom-counts", action="store_true")
    p.add_argument("--manifest-hash")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--synthetic", action="store_true")
    for key, default in [
        ("epochs", None),
        ("batch-size", None),
        ("micro-batch-size", None),
        ("ckpt-every", 10),
        ("steps", 20),
        ("workers", 8),
        ("prefetch-factor", 2),
        ("profile-warmup", 0),
        ("stop-after", None),
    ]:
        p.add_argument("--" + key, type=int, default=default)
    args = p.parse_args()
    if args.batch_size is None:
        args.batch_size = RECIPES[args.model]["batch_size"]
    return args


def affinity():
    local = int(os.getenv("LOCAL_RANK", 0))
    ranks = int(os.getenv("LOCAL_WORLD_SIZE", 1))
    cores = sorted(os.sched_getaffinity(0))
    if ranks > len(cores):
        raise RuntimeError("Insufficient CPUs in allowed affinity")
    os.sched_setaffinity(0, cores[local::ranks])
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    if "RANK" in os.environ:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local))
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def disk(path):
    subprocess.run(["df", "-h", str(path)], check=True)
    if shutil.disk_usage(path).free < 512 * 2**20:
        raise OSError("Insufficient space for atomic checkpoint")


def rate(step, steps, cfg):
    warm = min(cfg["warmup_epochs"], cfg["epochs"] - 1) * steps
    if step < warm:
        scale = step / max(1, warm - 1)
    else:
        scale = 0.5 + 0.5 * math.cos(
            math.pi * (step - warm) / max(1, cfg["epochs"] * steps - warm - 1)
        )
    return cfg["min_lr"] + scale * (cfg["peak_lr"] - cfg["min_lr"])


def train(args):
    terminated = install_term()
    rank, world = affinity()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        disk(out)
        if args.preflight:
            (out / "preflight_receipt.json").unlink(missing_ok=True)
    if args.preflight and args.resume:
        raise ValueError("Preflight requires a new run")
    cfg = RECIPES[args.model].copy()
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.preflight:
        cfg.update(epochs=1, cooldown_epochs=0)
    elif args.synthetic:
        cfg.update(cooldown_epochs=1)
    n = args.micro_batch_size or min(
        args.batch_size // world,
        1024
        if torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        > 100 * 2**30
        else 256,
    )
    args.micro_batch_size = n
    if min(
        n, args.batch_size, args.ckpt_every, args.steps, cfg["epochs"]
    ) <= 0 or args.batch_size % (n * world):
        raise ValueError(
            "Require positive sizes and exact effective batch divisibility"
        )
    k = args.batch_size // (n * world)
    classes = 100 if args.dataset == "in100" else 1000
    steps, training, evaluation = loaders(args, cfg, rank, world, classes)
    if args.preflight:
        if steps < args.steps:
            raise ValueError("Not enough data for requested updates")
        steps = args.steps
    if steps < 1:
        raise ValueError("Dataset smaller than effective batch")
    if args.profile_warmup and (
        not args.preflight or not 0 < args.profile_warmup < steps
    ):
        raise ValueError("profile warmup requires a longer preflight")
    hook = (
        importlib.import_module(args.hook_module)
        if rank == 0 and args.hook_module
        else None
    )
    if world > 1:
        manifests = [None] * world
        dist.all_gather_object(manifests, args.identity)
        if not all(m == args.identity for m in manifests):
            raise ValueError("Rank dataset mismatch")
    recipe.MIXUP_ALPHA, recipe.CUTMIX_ALPHA = cfg["mixup_alpha"], cfg["cutmix_alpha"]
    recipe.MIX_PROB, recipe.SWITCH_PROB = cfg["mix_prob"], cfg["switch_prob"]

    def check():
        signalled = torch.tensor(int(bool(terminated)), device="cuda")
        if world > 1:
            dist.all_reduce(signalled, op=dist.ReduceOp.MAX)
        decision = [
            (True, "signal")
            if int(signalled)
            else hook.should_stop()
            if hook
            else (False, "")
        ]
        if world > 1:
            dist.broadcast_object_list(decision, src=0)
        if decision[0][0]:
            raise Stop(decision[0][1])

    def notify(reason, failed, epoch, step):
        reason_obj = reason
        reason = re.sub("[^a-zA-Z0-9_-]", "_", str(reason))[:60] or "stop"
        status = ("failed:" if failed else "stopped:") + reason
        if not rank:
            detail = dict(
                status=status, epoch=epoch, global_step=step, total_epochs=cfg["epochs"]
            )
            if isinstance(reason_obj, Diverged):
                atomic(out / "divergence.json", detail)
            if hook:
                if hasattr(hook, "on_stop"):
                    hook.on_stop(detail)
                else:
                    hook.on_epoch_end(detail)
            print(status, flush=True)

    try:
        check()
    except Stop as reason:
        notify(reason, args.preflight, 0, 0)
        if args.preflight:
            raise SystemExit(2)
        return
    model = build(cfg, classes)
    engine = Engine(model, cfg, n, k)
    engine.capture()
    seed = 501 + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    decisions = np.random.default_rng(seed)
    perm = torch.Generator(device="cuda").manual_seed(seed)
    w, s = recipe.graph_scalars("cuda")
    step = 0
    best = -1.0
    completed = 0
    epoch = 1
    loss_sum = 0.0
    metadata = dict(
        model=args.model,
        dataset=args.dataset,
        world=world,
        micro=n,
        accum=k,
        steps=steps,
        cfg=cfg,
    )

    metadata.update(args.identity)
    backup_ok = False
    final_raw = None
    final_file = out / "final_metrics.json"
    latest = out / "latest.pt"

    def rng_state():
        return (
            random.getstate(),
            np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(),
            decisions.bit_generator.state,
            perm.get_state(),
        )

    def confirm(ok, reason):
        result = [ok]
        if world > 1:
            dist.broadcast_object_list(result, src=0)
        if not result[0]:
            raise Stop(reason)

    def save(kind):
        nonlocal backup_ok
        ok = True
        state = rng_state()
        rng = [None] * world
        if world > 1:
            dist.all_gather_object(rng, state)
        else:
            rng[0] = state
        if rank == 0:
            disk(out)
            path = out / f"{kind}.pt"
            tmp = path.with_suffix(".tmp")
            try:
                torch.save(
                    dict(
                        model=model.state_dict(),
                        optimizer=engine.opt.state_dict(),
                        scheduler=dict(step=step, recipe=metadata),
                        epoch=completed,
                        final_eval_done=False,
                        final_raw=final_raw,
                        dataset_identity=dict(dataset=args.dataset, **args.identity),
                        global_step=step,
                        best_top1=best,
                        rng=rng,
                        loss_sum=loss_sum,
                    ),
                    tmp,
                )
                os.replace(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
            if hook:
                ok = hook.on_checkpoint_saved(str(path), kind, epoch)
                if kind == "latest":
                    backup_ok = ok is not False
        confirm(not args.preflight or ok is not False, "backup_failed")

    def restore(path):
        nonlocal step, best, completed, loss_sum, final_raw
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if ck["scheduler"]["recipe"] != metadata:
            raise ValueError("Resume requires matching topology and training schedule")
        if ck.get("dataset_identity") != dict(dataset=args.dataset, **args.identity):
            raise ValueError("Resume dataset mismatch")
        final_raw = ck.get("final_raw")
        model.load_state_dict(ck["model"])
        engine.opt.load_state_dict(ck["optimizer"])
        for g in engine.opt.param_groups:
            g["lr"] = g["lr"].cuda()
        completed, step, best, loss_sum = (
            ck["epoch"],
            ck["global_step"],
            ck["best_top1"],
            ck["loss_sum"],
        )
        assert step == ck["scheduler"]["step"]
        py, ns, cpu, gpu, ds, ps = ck["rng"][rank]
        random.setstate(py)
        np.random.set_state(ns)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        decisions.bit_generator.state = ds
        perm.set_state(ps)
        if not rank:
            print("restored", path, completed, step, best, flush=True)

    if args.resume:
        path = out / "latest.pt" if args.resume == "auto" else Path(args.resume)
        if path.exists() or args.resume != "auto":
            restore(path)
        if args.resume == "auto" and (out / "best.pt").exists():
            other = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
            if other["scheduler"]["recipe"] != metadata or other.get(
                "dataset_identity"
            ) != dict(dataset=args.dataset, **args.identity):
                raise ValueError("Incompatible best checkpoint")
            best = max(best, other["best_top1"])
            del other

    def publish(row):
        require_all(finite_tree(row), "nonfinite_health")
        if rank:
            return False
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (out / "epochs.jsonl").open("a") as f:
            print(line, file=f, flush=True)
        return hook is not None and hook.on_epoch_end(row) is not False

    def finish(row, path):
        check()
        row["clean_rms"] = clean(model, evaluation("train"), True, check=check)
        if row["clean_rms"]["samples"] != args.identity["train_samples"]:
            raise ValueError("Clean train count")
        folded = validate(model, evaluation("val"), check)
        if folded["n"] != args.identity["val_samples"]:
            raise ValueError("Folded val count")
        require_all(finite_tree(folded), "nonfinite_val")
        row.update(
            peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            folded=folded,
            status="completed",
            final_eval_done=True,
            **{"folded_" + key: folded[key] for key in ("top1", "top5", "ce", "ece15")},
        )
        check()
        ok = publish(row)
        if hook and not ok and hasattr(hook, "flush_final"):
            ok = hook.flush_final()
        confirm(not hook or ok, "telemetry_outage")
        if not rank:
            atomic(final_file, dict(row, raw_sha256=digest(path)))
        if world > 1:
            dist.barrier()

    try:
        if completed == cfg["epochs"] and args.resume:
            epoch = completed
            if final_file.exists():
                durable = json.loads(final_file.read_text())
                if durable.get("final_eval_done") is True and durable.get(
                    "raw_sha256"
                ) == digest(path):
                    return
            if not final_raw:
                raise ValueError("Missing final RAW metrics")
            finish(dict(final_raw), path)
            return
        for epoch in range(completed + 1, cfg["epochs"] + 1):
            check()
            model.train()
            augment = epoch <= cfg["epochs"] - cfg["cooldown_epochs"]
            s.fill_(cfg["label_smoothing"] if augment else 0.0)
            skip = step - (epoch - 1) * steps
            # Reconstruct a partially consumed iterator from the epoch seed.
            py, ns, cpu = (
                random.getstate(),
                np.random.get_state(),
                torch.get_rng_state(),
            )
            if not args.workers:
                random.seed(seed + epoch)
                np.random.seed(seed + epoch)
                torch.random.default_generator.manual_seed(seed + epoch)
            if world > 1:
                dist.barrier()
            torch.cuda.synchronize()
            waits = []
            if args.preflight:
                waits = [
                    (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    for _ in range(steps * k)
                ]
                waits[0][0].record()
            start = steady_start = time.perf_counter()
            batches = iter(training(epoch, augment)) if skip < steps else None
            if skip and batches is not None:
                for index in range(skip * k):
                    if index % (20 * k) == 0:
                        check()
                    next(batches)
                torch.cuda.synchronize()
            replay_seconds = time.perf_counter() - start if skip else 0.0
            if skip:
                random.setstate(py)
                np.random.set_state(ns)
                torch.set_rng_state(cpu)
                start = steady_start = time.perf_counter()
            norm = None
            for i in range(skip, steps):
                if i == args.profile_warmup and i > 0:
                    torch.cuda.synchronize()
                    if world > 1:
                        dist.barrier()
                    steady_start = time.perf_counter()
                if i % 20 == 0:
                    check()
                lr = rate(step, steps, cfg)
                for group in engine.opt.param_groups:
                    group["lr"].fill_(lr * recipe.lr_multiplier(group["name"]))
                loss = torch.zeros((), device="cuda")
                for j in range(k):
                    if waits and i * k + j:
                        waits[i * k + j][0].record()
                    x, y = next(batches)
                    if waits:
                        waits[i * k + j][1].record()
                    batch = recipe.graph_batch(
                        x,
                        y,
                        decisions,
                        perm,
                        augment,
                        w,
                        s,
                    )
                    loss += engine.micro_step(batch, j) / k
                if world > 1:
                    # Piggyback cross-rank termination on the existing loss collective.
                    reduced = total(
                        torch.stack([loss, loss.new_tensor(int(bool(terminated)))])
                    )
                    value = float(reduced[0] / world)
                    stopping = bool(reduced[1])
                else:
                    value = float(loss)
                    stopping = bool(terminated)
                require_all(
                    math.isfinite(value)
                    and value <= float(os.getenv("VA_MAX_LOSS", "100")),
                    "nonfinite_loss",
                )
                norm = float(engine.opt_step(check_finite=True))

                step += 1
                loss_sum += value
                if stopping:
                    raise Stop("signal")
                if rank == 0 and step % 50 == 0:
                    print(
                        f"E{epoch} update={step} loss={value:.5f} lr={lr:.6g}",
                        flush=True,
                    )
            torch.cuda.synchronize()
            end = time.perf_counter()
            elapsed, steady = end - start, end - steady_start
            if world > 1:
                wall = torch.tensor(
                    [elapsed, steady], device="cuda", dtype=torch.float64
                )
                dist.all_reduce(wall, op=dist.ReduceOp.MAX)
                elapsed, steady = wall.tolist()
            if batches is not None:
                batches.close()
            del batches
            raw = validate(model, evaluation("val"), check)
            require_all(finite_tree(raw), "nonfinite_val")
            expected = args.identity["val_samples"]
            if raw["n"] != (min(expected, n * world) if args.preflight else expected):
                raise ValueError("Validation count mismatch")
            row = dict(
                status="running",
                replay_seconds=replay_seconds,
                peak_alloc_gib=torch.cuda.max_memory_allocated() / 2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                model=args.model,
                batch_size=args.batch_size,
                micro_batch=n,
                seconds=elapsed,
                epoch=epoch,
                total_epochs=cfg["epochs"],
                global_step=step,
                train_loss=loss_sum / steps,
                grad_norm=norm,
                augment=augment,
                raw=raw,
                val_top1=raw["top1"],
                val_top5=raw["top5"],
                val_ce=raw["ce"],
                img_s=(steps - skip) * args.batch_size / elapsed
                if skip < steps
                else None,
                eta_min=elapsed * steps / (steps - skip) * (cfg["epochs"] - epoch) / 60
                if skip < steps
                else None,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                breaks=engine.breaks,
                no_sync=engine.skipped,
                allreduce=engine.reductions,
                accum=k,
            )
            if epoch % 10 == 0 or args.synthetic:
                row.update(clean(model, evaluation("train", True), False, row, check))
                row["clean_train_gap"] = row["train_val_gap"] = (
                    row["clean_train_top1"] - raw["top1"]
                )
                row.update(
                    s42_mem_cond=row["s42_projection_cond"],
                    ql_ratio=row["s42_q_over_l"],
                    long_pole_frac=row["long_pole_fraction"],
                )
            require_all(finite_tree(row), "nonfinite_health")
            completed = epoch
            final = epoch == cfg["epochs"]
            if final and not args.preflight:
                # Durable RAW metrics for crash recovery, excluding timing and local counters.
                final_raw = {
                    key: value
                    for key, value in row.items()
                    if key
                    not in (
                        "seconds",
                        "replay_seconds",
                        "img_s",
                        "eta_min",
                        "peak_alloc_gib",
                        "peak_gib",
                        "peak_reserved_gib",
                        "no_sync",
                        "allreduce",
                    )
                }
                final_raw.update(
                    img_s=None,
                    eta_min=None,
                )
            loss_sum = 0.0
            if raw["top1"] > best:
                best = raw["top1"]
                save("best")
            if final or epoch % args.ckpt_every == 0 or epoch == args.stop_after:
                save("latest")
            if args.preflight:
                from .check_resume import compare

                def snapshot():
                    return (
                        model.state_dict(),
                        engine.opt.state_dict(),
                        step,
                        completed,
                        best,
                        rate(step, steps, cfg),
                        rng_state(),
                    )

                def cpu(t):
                    return (
                        t.detach().cpu().clone() if isinstance(t, torch.Tensor) else t
                    )

                from torch.utils._pytree import tree_map

                before = tree_map(cpu, snapshot())
                # Exercise the restore path even when the current state is still resident.
                with torch.no_grad():
                    next(model.parameters()).fill_(7.0)
                    next(iter(engine.opt.state.values()))["step"].zero_()
                torch.rand(1, device="cuda")
                decisions.random()
                restore(out / "latest.pt")
                after = tree_map(cpu, snapshot())
                checks = dict(
                    zip(
                        (
                            "model",
                            "optimizer",
                            "global_step",
                            "epoch",
                            "best_top1",
                            "scheduler",
                            "rng",
                        ),
                        [compare(x, y) for x, y in zip(before, after)],
                    )
                )
                device = torch.cuda.current_device()
                start_idx = max(skip, args.profile_warmup) * k
                stall = sum(a.elapsed_time(b) for a, b in waits[start_idx:]) / 1000
                stall_all = sum(a.elapsed_time(b) for a, b in waits[skip * k :]) / 1000
                local = dict(
                    rank=rank,
                    steady_wait_pct=100 * stall / steady,
                    cold_wait_pct=100 * stall_all / elapsed,
                    steady_wait_ms=1000 * stall / max(1, len(waits) - start_idx),
                    device=device,
                    uuid=str(torch.cuda.get_device_properties(device).uuid),
                    cpu_affinity=sorted(os.sched_getaffinity(0)),
                    allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                    reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    breaks=engine.breaks,
                    no_sync=engine.skipped,
                    allreduce=engine.reductions,
                    restore=checks,
                )
                ranks = [local] * world
                if world > 1:
                    dist.all_gather_object(ranks, local)
                if not all(
                    all(v["restore"].values()) and v["breaks"] == 0 for v in ranks
                ):
                    raise Stop("restore_failed")
                if not (
                    step == steps == args.steps
                    and math.isfinite(row["img_s"])
                    and row["img_s"] > 0
                ):
                    raise Stop("incomplete_preflight")
                steady_steps = steps - max(skip, args.profile_warmup)
                row.update(
                    restored=True,
                    ranks=ranks,
                    warmup_updates=args.profile_warmup,
                    workers=args.workers,
                    prefetch_factor=args.prefetch_factor,
                    steady_steps=steady_steps,
                    steady_seconds=steady,
                    steady_img_s=steady_steps * args.batch_size / steady,
                )
                check()
                row["status"] = "completed"
                reported = publish(row)
                check()
                confirm(not hook or (reported and backup_ok), "missing_ack")
                if not args.hook_module:
                    continue
                if not rank:
                    receipt = dict(
                        model=args.model,
                        run_id=os.getenv("VA_RUN_ID", "local"),
                        dataset=args.dataset,
                        synthetic=args.synthetic,
                        world=world,
                        micro_batch=n,
                        batch_size=args.batch_size,
                        steps_completed=step,
                        target_steps=steps,
                        restore_exact=True,
                        finite=True,
                        report_ok=reported,
                        backup_ok=backup_ok,
                        latest_sha256=digest(latest),
                        manifest_hash=args.identity["manifest_hash"],
                    )
                check()
                if not rank:
                    atomic(out / "preflight_receipt.json", receipt)
            elif final:
                finish(row, latest)
            else:
                publish(row)
                check()
            if args.stop_after == epoch:
                break
    except Diverged as reason:
        notify(reason, True, epoch, step)
        raise SystemExit(3) from None
    except Stop as reason:
        if not args.preflight and completed < cfg["epochs"]:
            save("latest")
        if not rank and args.preflight:
            (out / "preflight_receipt.json").unlink(missing_ok=True)
        notify(reason, args.preflight, epoch, step)
        if args.preflight:
            raise SystemExit(2) from None


if __name__ == "__main__":
    try:
        train(options())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
