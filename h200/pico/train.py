"""Train the seed-501 ImageNet-1K VA-T model."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING, Any

import alphabet_model_builder as builder
import torch
import va_ablation_augment as augment
import va_imagenet100_runtime as runtime

from alphabet.gpu_policy import apply_gpu_policy

if TYPE_CHECKING:
    from argparse import Namespace

VARIANT = runtime.TINY_CHAMPION_VARIANT
SEED = 501


def init_state_sha256(model: torch.nn.Module) -> str:
    """Hash state names, dtypes, shapes and tensor bytes without an archive."""
    digest = sha256()
    for name, value in sorted(model.state_dict().items()):
        header = json.dumps((name, str(value.dtype), tuple(value.shape)))
        digest.update(header.encode("utf-8") + b"\n")
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def build(
    variant: str = VARIANT,
    config: builder.ComplexScanConfig | None = None,
    *,
    stage4_feature_nr4_correlation: bool = False,
    nr4_feature_stages: tuple[int, ...] = (),
) -> builder.VisionAlphabetIN100:
    if variant != VARIANT:
        raise ValueError(f"Expected variant {VARIANT!r}, got {variant!r}")
    if stage4_feature_nr4_correlation or nr4_feature_stages:
        raise ValueError("VA-T requires feature NR4 off")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(SEED)
        model = builder.build_dw_terminal_rmsnorm(
            config or builder.model_config(output_dim=1000),
            channels=(64, 96, 128, 256),
            poles=(160, 160, 160, 128),
            depth=(2, 2, 6, 2),
            post_hidden_ratio=1.5,
            factorized_reader=True,
            non_redundant_four_directions=True,
        )
        for stage in model.modules():
            if isinstance(stage, builder.ComplexScanStage):
                stage.enable_pole_unclamp_()
    print(f"{VARIANT} init seed={SEED} state_sha256={init_state_sha256(model)}", flush=True)  # noqa: T201
    return model


def tiny_recipe(args: Namespace) -> dict[str, Any]:
    weight_decay = float(os.environ.get("WD", "0.030"))
    randaugment_magnitude = int(os.environ.get("RA_MAGNITUDE", "5"))
    mixup_alpha = float(os.environ.get("MIXUP_ALPHA", "0.2"))
    mixup_prob = float(os.environ.get("MIXUP_PROB", "0.5"))
    if not isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("WD must be finite and nonnegative")
    if not 0 <= randaugment_magnitude <= 30:
        raise ValueError("RA_MAGNITUDE must be in [0, 30]")
    if not isfinite(mixup_alpha) or mixup_alpha < 0:
        raise ValueError("MIXUP_ALPHA must be finite and nonnegative")
    if not 0 <= mixup_prob <= 1:
        raise ValueError("MIXUP_PROB must be in [0, 1]")
    return {
        "learning_rate": 0.004,
        "min_lr": 1e-6,
        "warmup_epochs": 20,
        "weight_decay": weight_decay,
        "modal_learning_rate_multiplier": 1 / 3,
        "pole_geometry_learning_rate_multiplier": 1.0,
        "drop_path_rate": 0.0,
        "ema_decay": 0.99985,
        "ema_warmup": True,
        "evaluate_first_epoch": True,
        "label_smoothing": 0.05,
        "mixup_alpha": mixup_alpha,
        "mix_prob": mixup_prob,
        "clean_augment_from_epoch": args.clean_augment_from_epoch,
        "cutmix": False,
        "randaugment_num_ops": 2,
        "randaugment_magnitude": randaugment_magnitude,
        "color_jitter": 0.0,
        "random_erasing_prob": 0.0,
        "gpu_randaugment": args.gpu_randaugment,
        "tensor_crop": args.tensor_crop,
        "compact_manifest": args.compact_manifest,
        "clean_loader_workers": args.clean_loader_workers,
        "compile_mode": args.compile_mode if args.compile else None,
        "clean_rms_precision": "float32",
        "schedule": "optimizer-step linear warmup then cosine",
    }


def contract(args: Namespace) -> dict[str, Any]:
    result = runtime.base_contract(args, variants=(VARIANT,), seeds=(SEED,), num_classes=1000)
    result["schema"] = "alphabet.va-t.in1k.v1"
    result["recipe"].update(tiny_recipe(args), rrc_scale_min=args.rrc_scale_min)
    result["runtime"].pop("hostname")
    if args.stage4_feature_nr4_correlation:
        result["recipe"]["stage4_feature_nr4_correlation"] = True
    if args.nr4_feature_stages:
        result["recipe"]["nr4_feature_stages"] = list(args.nr4_feature_stages)
    result["recipe"].pop("cpu_affinity")
    for key in ("loader_workers", "validation_loader_workers"):
        result["recipe"].pop(key)
    return result


if __name__ == "__main__":
    apply_gpu_policy(allow_fp8=False, overwrite=True)
    torch.set_float32_matmul_precision("high")
    runtime.main(
        runtime.RunnerBindings(
            variants=(VARIANT,),
            seeds=(SEED,),
            model_config=builder.ComplexScanConfig,
            build_model=build,
            contract=contract,
            build_optimizer=builder.build_optimizer,
            prepare_model=runtime.prepare_model,
            train_epoch=augment.train_epoch,
            evaluate=runtime.evaluate,
            wandb_model_metrics=runtime.wandb_model_metrics,
            summarize=runtime.summarize,
        )
    )
