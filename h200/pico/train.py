"""Train the seed-501 ImageNet-1K pico-v11 model."""

from argparse import Namespace
from hashlib import sha256
from os import environ
from pathlib import Path
from typing import Any

import alphabet_model_builder as builder
import lindblad_soft_ball
import torch
import va_ablation_augment as augment
import va_imagenet100_runtime as runtime

from torch._functorch import config as functorch_config

from alphabet.gpu_policy import apply_gpu_policy
from alphabet.terminal_coherent_g_fast import install_terminal_coherent_g_fast_

VARIANT = runtime.PICO_CHAMPION_VARIANT
SEED = 501
INIT = Path(__file__).with_name("pico_v11_seed501_init.pt")
INIT_SHA = "c49edc4755ddeffaca127863dd709f890212395a5ec49f1036bcee4d12fb13dd"


def build(
    variant: str = VARIANT,
    config: builder.ComplexScanConfig | None = None,
    *,
    terminal_coherent_mixing: bool = False,
    stage4_feature_nr4_correlation: bool = False,
    nr4_feature_stages: tuple[int, ...] = (),
) -> builder.VisionAlphabetIN100:
    if variant != VARIANT or sha256(INIT.read_bytes()).hexdigest() != INIT_SHA:
        raise ValueError("Unexpected variant or seed archive")
    model = builder.build_dw_terminal_rmsnorm(
        config or builder.model_config(output_dim=1000),
        channels=(64, 72, 80, 128),
        poles=(32, 64, 64, 64),
        depth=(2, 2, 6, 2),
        post_hidden_ratio=1.75,
        factorized_reader=True,
        non_redundant_four_directions=True,
        stage4_feature_nr4_correlation=stage4_feature_nr4_correlation,
        nr4_feature_stages=nr4_feature_stages,
    )
    for parent in list(model.modules()):
        if isinstance(parent, builder.ComplexScanStage):
            parent.enable_pole_unclamp_()
    state = torch.load(INIT, map_location="cpu", weights_only=True)
    if state["seed"] != SEED:
        raise ValueError("Expected seed 501")
    model.load_state_dict(state["model"], strict=True)
    lindblad_soft_ball.install(model)
    if terminal_coherent_mixing:
        model.enable_terminal_coherent_mixing_()
        install_terminal_coherent_g_fast_(model)
    return model


def pico_recipe(args: Namespace) -> dict[str, Any]:
    return {
        "learning_rate": args.lr,
        "min_lr": 1e-6,
        "warmup_epochs": 20,
        "weight_decay": args.wd,
        "modal_learning_rate_multiplier": 1 / 3,
        "pole_geometry_learning_rate_multiplier": 1.0,
        "drop_path_rate": 0.0,
        "ema_decay": 0.9998,
        "ema_warmup": True,
        "evaluate_first_epoch": True,
        "label_smoothing": 0.05,
        "mixup_alpha": 0.1,
        "mix_prob": 0.3,
        "clean_augment_from_epoch": args.clean_augment_from_epoch,
        "cutmix": False,
        "randaugment_num_ops": 2,
        "randaugment_magnitude": 3,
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
    result["schema"] = "alphabet.pico-v11.in1k.v1"
    result["recipe"].update(pico_recipe(args))
    result["recipe"]["soft_ball_lindblad"] = {
        "transition": "nonnegative_gamma_theta",
        "dephasing": False,
        "symmetric_jump": False,
        "readout": "anchored_fullrank_4x4_post_adjoint",
    }
    result["runtime"].pop("hostname")
    if args.terminal_coherent_mixing:
        result["recipe"]["terminal_coherent_mixing"] = True
    if args.stage4_feature_nr4_correlation:
        result["recipe"]["stage4_feature_nr4_correlation"] = True
    if args.nr4_feature_stages:
        result["recipe"]["nr4_feature_stages"] = list(args.nr4_feature_stages)
    # Historical contracts already imply the default crop range.
    if args.rrc_scale_min != runtime.data_runtime.DEFAULT_RRC_SCALE_MIN:
        result["recipe"]["rrc_scale_min"] = args.rrc_scale_min
    result["recipe"].pop("cpu_affinity")
    for key in ("loader_workers", "validation_loader_workers"):
        result["recipe"].pop(key)
    return result


if __name__ == "__main__":
    apply_gpu_policy(allow_fp8=False, overwrite=True)
    environ["ALPHABET_COMPILER_FEATURES"] = "single_threaded_backward"
    functorch_config.backward_pass_autocast = "off"
    torch.set_float32_matmul_precision("highest")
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
