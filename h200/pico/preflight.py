"""Validate the Champion launch and the seed-501 VA-T model."""

from math import isclose
from typing import Any

import alphabet_model_builder as builder
import torch
from imagenet100_data_runtime import transforms_for_imagenet100
from train import SEED, VARIANT, build, tiny_recipe
from va_imagenet100_runtime import parse_args


def verify_recipe(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(variants=(VARIANT,), seeds=(SEED,), argv=argv)
    if args.variants != [VARIANT] or args.run_seeds != [SEED]:
        raise RuntimeError("Champion run requires VA-T and seed 501")
    if args.nr4_feature_stages or args.stage4_feature_nr4_correlation:
        raise RuntimeError("Champion run requires feature NR4 off")

    expected = {
        "epochs": 600,
        "batch_size": 1024,
        "gradient_accumulation_steps": 1,
        "precision": "bfloat16",
        "compile": True,
        "dual_eval": True,
        "eval_every": 10,
        "eval_dense_from": 580,
        "checkpoint_every": 20,
        "initialize_only": False,
        "stop_after_epoch": None,
    }
    actual = vars(args)
    for key, value in expected.items():
        if actual[key] != value:
            raise RuntimeError(f"Expected {key}={value!r}, got {actual[key]!r}")

    recipe = tiny_recipe(args)
    expected_recipe = {
        "learning_rate": 0.004,
        "modal_learning_rate_multiplier": 1 / 3,
        "pole_geometry_learning_rate_multiplier": 1.0,
        "label_smoothing": 0.05,
        "randaugment_num_ops": 2,
        "gpu_randaugment": True,
        "ema_decay": 0.99985,
        "clean_augment_from_epoch": 586,
        "compile_mode": "default",
    }
    for key, value in expected_recipe.items():
        if recipe[key] != value:
            raise RuntimeError(f"Expected recipe {key}={value!r}, got {recipe[key]!r}")

    crop, validation = transforms_for_imagenet100(
        rrc_scale_min=args.rrc_scale_min,
        randaugment_num_ops=recipe["randaugment_num_ops"],
        randaugment_magnitude=recipe["randaugment_magnitude"],
    )
    resized_crop, flip, randaugment = crop.transforms[:3]
    if resized_crop.scale != (args.rrc_scale_min, 1.0) or flip.p != 0.5:
        raise RuntimeError("Unexpected RandomResizedCrop scale or horizontal flip probability")
    if (randaugment.num_ops, randaugment.magnitude) != (2, recipe["randaugment_magnitude"]):
        raise RuntimeError("Unexpected RandAugment configuration")
    resize, center_crop = validation.transforms[:2]
    if resize.size != 256 or center_crop.size != (224, 224):
        raise RuntimeError("Expected validation resize 256 and center crop 224")
    return recipe


def verify_model(recipe: dict[str, Any]) -> None:
    model = build()
    if sum(p.numel() for p in model.parameters()) != 3_910_760:
        raise RuntimeError("Expected 3,910,760 VA-T parameters")
    if model.backbone.descriptor_dim != 1024:
        raise RuntimeError("Expected a 1024d VA-T descriptor")
    if not model.non_redundant_four_directions:
        raise RuntimeError("Expected terminal NR4")
    if any(getattr(module, "feature_nr4_correlation", False) for module in model.modules()):
        raise RuntimeError("Unexpected feature NR4 block")
    optimizer = builder.build_optimizer(model, recipe)
    expected_groups = (
        (0.004, recipe["weight_decay"]),
        (0.004, 0.0),
        (0.004 / 3, 0.0),
        (0.004, 0.0),
    )
    for group, (lr, decay) in zip(optimizer.param_groups, expected_groups, strict=True):
        if not group["params"] or not isclose(group["lr"], lr) or group["weight_decay"] != decay:
            raise RuntimeError("Unexpected VA-T optimizer group")


def main() -> None:
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or "H200" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("VA-T preflight requires an H200 with BF16 support")
    verify_model(verify_recipe())
    print("VA-T Champion preflight passed", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
