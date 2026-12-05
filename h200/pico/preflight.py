"""Validate the Champion launch and the seed-501 pico-v11 model."""

from argparse import Namespace

import torch
from alphabet.softball_lindblad_unified import UnifiedObservable
from alphabet_model_builder import build_optimizer
from lindblad_soft_ball import RELATIONSHIP_PARAMETERS, SoftBallBlock
from imagenet100_data_runtime import transforms_for_imagenet100
from train import SEED, VARIANT, build, pico_recipe
from va_imagenet100_runtime import parse_args


def verify_recipe(argv: list[str] | None = None) -> Namespace:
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
        "compile": True,
        "fast_gpu_augment": True,
        "tensor_crop": True,
        "gpu_randaugment": True,
        "resume": True,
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

    return args


def verify_model(args: Namespace) -> torch.nn.Module:
    # build() checks the archive SHA-256 and seed before strict state loading.
    torch.manual_seed(SEED)
    model = build(terminal_coherent_mixing=True)
    if sum(p.numel() for p in model.parameters()) != 1_584_328:
        raise RuntimeError("Unexpected pico-v11 parameter count")
    if model.backbone.descriptor_dim != 512:
        raise RuntimeError("Expected a 512d pico-v11 descriptor")
    if any(getattr(module, "feature_nr4_correlation", False) for module in model.modules()):
        raise RuntimeError("Unexpected feature NR4 block")

    blocks = [block for block in model.modules() if isinstance(block, SoftBallBlock)]
    if len(blocks) != 6:
        raise RuntimeError("Expected five S3 blocks and one S4 block")
    geometry, observable, block_mixers = [], [], []
    for block in blocks:
        collapse = block.path_collapse
        if not isinstance(collapse, UnifiedObservable) or collapse.order != "post_adjoint":
            raise RuntimeError("Expected PathMLP-free anchored collapse with post adjoint")
        if sum(p.numel() for p in collapse.parameters()) != 13_312:
            raise RuntimeError("Unexpected anchored collapse parameter count")
        geometry.extend(getattr(block.pole_scan, name) for name in RELATIONSHIP_PARAMETERS)
        observable.extend(collapse.observable_parameters())
        block_mixers.extend((collapse.delta_re, collapse.delta_im))
    terminal_mixers = (model.delta_re, model.delta_im)
    optimizer = build_optimizer(model, pico_recipe(args))
    decay = {id(p): group["weight_decay"] for group in optimizer.param_groups for p in group["params"]}
    if any(decay[id(p)] != 0.0 for p in geometry):
        raise RuntimeError("Expected zero weight decay for Lindblad pole geometry")
    if any(decay[id(p)] != 0.020 for p in (*observable, *block_mixers, *terminal_mixers)):
        raise RuntimeError("Expected standard weight decay for observables and coherent mixers")

    return model


def verify_flash(model: torch.nn.Module) -> None:
    model.cuda().to(memory_format=torch.channels_last)
    for resolution in (7, 14):
        block = model.backbone.same_resolution_blocks[str(resolution)]
        source = torch.randn(1, resolution, resolution, 2 * block.modes, device="cuda")
        poles = [getattr(block.pole_scan, name) for name in RELATIONSHIP_PARAMETERS]
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
            loss = block(source).float().square().mean()
        grads = torch.autograd.grad(loss, poles)
        if not loss.isfinite() or not all(grad.isfinite().all() for grad in grads):
            raise RuntimeError(f"Nonfinite Flash-2D result at {resolution}×{resolution}")
    print("Unified Lindblad Flash-2D compiled with NVRTC and executed on H200", flush=True)


def main() -> None:
    if (
        torch.cuda.get_device_capability() != (9, 0)
        or "H200" not in torch.cuda.get_device_name()
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("Pico-v11 preflight requires an H200 with BF16 support")
    verify_flash(verify_model(verify_recipe()))
    print("Pico-v11 Champion preflight passed", flush=True)  # noqa: T201


if __name__ == "__main__":
    main()
