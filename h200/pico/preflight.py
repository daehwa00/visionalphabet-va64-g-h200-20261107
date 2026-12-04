"""Validate the Champion launch and the seed-501 pico-v11 model."""

import torch
from imagenet100_data_runtime import transforms_for_imagenet100
from train import SEED, VARIANT, build, pico_recipe
from va_imagenet100_runtime import parse_args


def verify_recipe(argv: list[str] | None = None) -> None:
    args = parse_args(variants=(VARIANT,), seeds=(SEED,), argv=argv)
    if args.variants != [VARIANT] or args.run_seeds != [501]:
        raise RuntimeError("Champion run requires pico-v11 and seed 501")
    if args.nr4_feature_stages or args.stage4_feature_nr4_correlation:
        raise RuntimeError("Champion run requires feature NR4 off")

    expected = {
        "terminal_coherent_mixing": True,
        "epochs": 300,
        "batch_size": 1024,
        "gradient_accumulation_steps": 1,
        "precision": "bfloat16",
        "dual_eval": True,
        "eval_every": 10,
        "eval_dense_from": 280,
        "checkpoint_every": 20,
        "rrc_scale_min": 0.20,
        "initialize_only": False,
        "stop_after_epoch": None,
    }
    actual = vars(args)
    for key, value in expected.items():
        if actual[key] != value:
            raise RuntimeError(f"Expected {key}={value!r}, got {actual[key]!r}")

    recipe = pico_recipe(args)
    expected_recipe = {
        "learning_rate": 0.004,
        "weight_decay": 0.02,
        "label_smoothing": 0.05,
        "randaugment_num_ops": 2,
        "randaugment_magnitude": 3,
        "gpu_randaugment": True,
        "mixup_alpha": 0.1,
        "mix_prob": 0.3,
        "ema_decay": 0.9998,
        "clean_augment_from_epoch": 281,
        "compile_mode": "default",
    }
    for key, value in expected_recipe.items():
        if recipe[key] != value:
            raise RuntimeError(f"Expected recipe {key}={value!r}, got {recipe[key]!r}")

    crop, validation = transforms_for_imagenet100(rrc_scale_min=args.rrc_scale_min)
    if crop.transforms[0].scale != (0.20, 1.0):
        raise RuntimeError("Expected RandomResizedCrop scale (0.20, 1.0)")
    resize, center_crop = validation.transforms[:2]
    if resize.size != 256 or center_crop.size != (224, 224):
        raise RuntimeError("Expected validation resize 256 and center crop 224")


def verify_model() -> None:
    # build() checks the archive SHA-256 and seed before strict state loading.
    torch.manual_seed(SEED)
    model = build(terminal_coherent_mixing=True)
    if sum(p.numel() for p in model.parameters()) != 1_454_280:
        raise RuntimeError("Unexpected pico-v11 parameter count")
    if model.backbone.descriptor_dim != 512:
        raise RuntimeError("Expected a 512d pico-v11 descriptor")
    if any(getattr(module, "feature_nr4_correlation", False) for module in model.modules()):
        raise RuntimeError("Unexpected feature NR4 block")


def main() -> None:
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or "H200" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Pico-v11 preflight requires an H200 with BF16 support")
    verify_recipe()
    verify_model()
    print("Pico-v11 Champion preflight passed", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
