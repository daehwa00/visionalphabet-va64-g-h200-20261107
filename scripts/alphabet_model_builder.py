"""Standalone model and optimizer builder for VA-Ablation-10-dw-terminal-rmsnorm."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import torch
from alphabet_packed_backbone import (
    PackedVA128Backbone,
    RepeatedSameResolutionBackbone,
    SameResolutionFactorialBackbone,
    enable_packed_va128_,
)
from torch import Tensor, nn
from torch.nn.utils.parametrizations import orthogonal

from alphabet.classifier_heads import AffineCorrelationClassifier
from alphabet.complex_scan import ComplexScanBackbone, ComplexScanConfig, ComplexScanStage
from alphabet.depthwise_memory_reader import replace_readers_
from alphabet.factorized_complex_scan_reader import FactorizedComplexConv2dReader
from alphabet.fixed_graph import PreparedCudaGraphInference
from alphabet.gated_post_fusion import GatedPoleExcitationS2DTransition
from alphabet.image_layers import (
    ModeScaledTwoConvStem,
    ResidualPreComplexMixer,
    StandardizedAffineModalHead,
)
from alphabet.memory_backbone import MemoryBackbone
from alphabet.memory_training import enable_memory_training_
from alphabet.phase_gated_transition import PathOnlyCollapse
from alphabet.pole_initialization import install_pole_initialization
from alphabet.same_resolution_depth import SameResolutionPoleScanBlock
from alphabet.terminal_imaginary_correlation import complex_correlation_descriptor

if TYPE_CHECKING:
    pass


STAGE_NAMES = ("stage1", "stage2", "stage3", "terminal")
RESOLUTIONS = (56, 28, 14, 7)
READER_RANK = 2
KERNEL_SIZE = 3
PATH_HIDDEN = 4
POST_HIDDEN_RATIO = 1.5
DEFAULT_CHANNELS = (64, 96, 128, 256)
DEFAULT_POLES = (160, 160, 160, 128)
DEFAULT_DEPTH = (2, 2, 6, 2)
PARAMETERS = 2_389_796


class TerminalAffineClassifier(AffineCorrelationClassifier):
    """Select terminal raw-Q coordinates for a dynamic pole schedule."""

    def __init__(self, descriptor_dim: int, q4_dim: int, output_dim: int) -> None:
        super().__init__(
            q4_dim,
            output_dim,
            main="affine",
            affine=StandardizedAffineModalHead(q4_dim, output_dim),
            fusion=None,
            lrq=None,
            beta_lrq=None,
            affine_auxiliary_weight=0.0,
        )
        self.full_descriptor_dim = descriptor_dim
        self.q4_dim = q4_dim

    def select_q4(self, descriptor: Tensor) -> Tensor:
        if descriptor.shape[-1] != self.full_descriptor_dim:
            raise ValueError("capacity Q4 head received an incompatible full descriptor")
        return descriptor[..., -self.q4_dim :]

    def forward(
        self,
        descriptor: Tensor,
        *,
        terminal_only: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        return self.forward_q4(descriptor if terminal_only else self.select_q4(descriptor))

    def forward_q4(self, descriptor: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if descriptor.shape[-1] != self.q4_dim:
            raise ValueError("capacity Q4 head received an incompatible terminal descriptor")
        return super().forward(descriptor)


class VisionAlphabetIN100(MemoryBackbone):
    """Expose the affine head and compiled training hook on top of PackedVA128Backbone."""

    architecture = "va-terminal-rawg-dw-terminal-rmsnorm-v1"

    def __init__(
        self,
        backbone: nn.Module,
        *,
        normalize: bool = False,
        forward_vertical_only: bool = False,
        non_redundant_four_directions: bool = False,
    ) -> None:
        super().__init__(backbone)
        self.normalize = normalize
        self.forward_vertical_only = forward_vertical_only
        self.non_redundant_four_directions = non_redundant_four_directions

    @property
    def classifier(self) -> TerminalAffineClassifier:
        classifier = self.backbone.classifier
        if not isinstance(classifier, TerminalAffineClassifier):
            raise TypeError(
                "ImageNet-100 real-memory training requires the original Q4 affine head"
            )
        return classifier

    def capture_prepared_inference_graph(
        self, x: Tensor, *, clone_outputs: bool = True, bake_static: bool = True,
    ) -> PreparedCudaGraphInference:
        """Prepare and capture a fixed input slot under the current autocast policy."""
        if not x.is_cuda:
            raise RuntimeError("compiled CUDA graph requires CUDA inputs")
        with torch.autocast(x.device.type, enabled=False):
            self.backbone.prepare_for_inference_()
        self.eval()
        return PreparedCudaGraphInference(self, x, clone_outputs=clone_outputs, bake_static=bake_static)

    def prepare_for_compiled_training_(self) -> VisionAlphabetIN100:
        cast("PackedVA128Backbone", self.backbone).prepare_for_compiled_training_()
        return self

    def terminal_descriptor(
        self, terminal: Any, state: Tensor, *, forward_vertical_only: bool | None = None
    ) -> Tensor:
        drive = terminal.pole_input_projection(state)
        px, py = terminal.pole_coefficients((*drive.shape[:-1], terminal.modes))
        return complex_correlation_descriptor(
            px, py, drive, normalize=self.normalize,
            forward_vertical_only=(
                self.forward_vertical_only if forward_vertical_only is None else forward_vertical_only
            ),
            non_redundant_four_directions=(
                self.non_redundant_four_directions if forward_vertical_only is None else False
            ),
        )

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:  # pyright: ignore[reportIncompatibleMethodOverride]
        state = self.forward_features(inputs)
        descriptor = self.terminal_descriptor(self.backbone.terminal, state)
        with torch.autocast(device_type=descriptor.device.type, enabled=False):
            return self.classifier(descriptor.float(), terminal_only=True)


class MultiScaleVisionAlphabetIN100(VisionAlphabetIN100):
    """Classify paired complex correlations from the 14x14 and 7x7 features."""

    architecture = "va-terminal-multiscale-s3s4-live-rms-v2"

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        state_s3, state_s4 = self.forward_feature_scales(inputs)
        desc_s3 = self.terminal_descriptor(self.backbone.terminal_s3, state_s3, forward_vertical_only=True)
        desc_s4 = self.terminal_descriptor(self.backbone.terminal, state_s4, forward_vertical_only=False)
        re_s3, im_s3 = desc_s3.chunk(2, dim=-1)
        re_s4, im_s4 = desc_s4.chunk(2, dim=-1)
        descriptor = torch.cat((re_s3, re_s4, im_s3, im_s4), dim=-1)
        with torch.autocast(device_type=descriptor.device.type, enabled=False):
            return self.classifier(descriptor.float(), terminal_only=True)


class _FourStageBackbone(ComplexScanBackbone):
    """Construct the stem, pole banks and terminal head used by the packed backbone."""

    def __init__(
        self,
        config: ComplexScanConfig,
        excitation_modes: tuple[int, ...],
        poles: tuple[int, int, int, int],
        post_hidden_ratio: float,
    ) -> None:
        nn.Module.__init__(self)
        width = 2 * excitation_modes[0]
        self.config = replace(
            config,
            stem_width=2 * max(excitation_modes[0], poles[0]),
            use_precomplex_fc=True,
            precomplex_fc_layers=2,
            modes=poles[:3],
            augmented_widths=tuple(2 * p for p in poles[:2]),
            carry_bases=("s2d", "s2d"),
            quadrant_path_mode_cffn_widths=tuple(2 * p for p in poles[:2]),
            quadrant_path_cffn_widths=(16, 16),
            quadratic_rank=64,
            fusion_width=384,
            dual_fusion_lrq_head=True,
        )
        self.config.validate()
        self.stem = ModeScaledTwoConvStem(excitation_modes[0], config.stem_strides, hidden_width=32)
        self.input_norm = (
            nn.RMSNorm(width)
            if self.config.stem_width != width or config.use_post_stem_rmsnorm
            else nn.Identity()
        )
        self.precomplex_fc = ResidualPreComplexMixer(
            nn.Sequential(
                nn.Linear(width, width), nn.GELU(), nn.Linear(width, width), nn.Identity()
            )
        )
        self.analysis = nn.Linear(width, width, bias=False)
        nn.init.orthogonal_(self.analysis.weight)
        orthogonal(self.analysis, "weight", orthogonal_map="matrix_exp", use_trivialization=True)
        for index, (name, phase, pole_modes, input_modes) in enumerate(
            zip(STAGE_NAMES, (0.75, 0.70, 0.60, 0.65), poles, excitation_modes, strict=True)
        ):
            stage = ComplexScanStage(
                pole_modes,
                maximum_phase=math.pi * phase,
                output_modes=None,
                scan_memory_policy=config.scan_memory_policy,
                damping_min=config.damping_min,
                damping_max=config.damping_max,
            )
            stage.input_modes = input_modes
            if index < 3:
                output_modes = excitation_modes[index + 1]
                stage.output_modes = output_modes
                stage.carry_basis = "s2d"
                stage.augmented = GatedPoleExcitationS2DTransition(
                    pole_modes,
                    input_modes,
                    output_modes,
                    post_hidden=round(post_hidden_ratio * output_modes),
                )
                stage.quadrant_path_mode_combiner = PathOnlyCollapse(
                    pole_modes, path_hidden=PATH_HIDDEN
                )
            stage.pole_input_projection = _make_reader(
                input_modes,
                pole_modes,
                normalize_input=index < 3,
            )
            setattr(self, name, stage)
        install_pole_initialization(self, STAGE_NAMES)
        self.descriptor_dim = 8 * poles[-1]
        self.classifier = TerminalAffineClassifier(
            self.descriptor_dim, self.descriptor_dim, config.output_dim
        )


def _make_reader(
    excitation_modes: int,
    pole_modes: int,
    *,
    normalize_input: bool,
) -> FactorizedComplexConv2dReader:
    reader = FactorizedComplexConv2dReader(
        excitation_modes,
        pole_modes,
        rank=READER_RANK,
        kernel_size=KERNEL_SIZE,
        normalize_input=normalize_input,
        match_input_rms=not normalize_input,
    )
    if excitation_modes == pole_modes:
        reader.initialize_orthogonal_()
    else:
        reader.initialize_semi_orthogonal_()
    return reader


def _build_backbone(
    config: ComplexScanConfig,
    excitation_modes: tuple[int, ...],
    poles: tuple[int, int, int, int],
    depth: tuple[int, int, int, int],
    *,
    post_hidden_ratio: float,
    nr4_feature_stages: tuple[int, ...],
) -> PackedVA128Backbone:
    source = _FourStageBackbone(config, excitation_modes, poles, post_hidden_ratio)
    blocks = {}
    extras = {}
    stages = zip(
        STAGE_NAMES,
        RESOLUTIONS,
        excitation_modes,
        poles,
        depth,
        strict=True,
    )
    for stage_number, (name, resolution, width, pole_modes, count) in enumerate(stages, start=1):
        stage = getattr(source, name)
        stage_blocks = []
        for _ in range(max(1, count - 1)):
            block = SameResolutionPoleScanBlock(
                width,
                pole_modes=pole_modes,
                reader_rank=READER_RANK,
                kernel_size=KERNEL_SIZE,
                pole_template=stage,
                post_hidden=round(post_hidden_ratio * width),
                feature_nr4_correlation=stage_number in nr4_feature_stages,
            )
            block.path_collapse = PathOnlyCollapse(pole_modes, path_hidden=PATH_HIDDEN)
            stage_blocks.append(block)
        blocks[resolution] = stage_blocks[0]
        if len(stage_blocks) > 1:
            extras[resolution] = tuple(stage_blocks[1:])
    scaffold = SameResolutionFactorialBackbone(source, blocks)
    backbone = RepeatedSameResolutionBackbone(scaffold, extras)
    return cast("PackedVA128Backbone", enable_packed_va128_(backbone))


def model_config(*, output_dim: int = 100) -> ComplexScanConfig:
    return ComplexScanConfig(output_dim=output_dim, stem_strides=(2, 2))


def parse_nr4_feature_stages(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    parts = tuple(sorted(part.strip() for part in value.split(",")))
    if parts not in (("3",), ("4",), ("3", "4")):
        raise ValueError("NR4 feature stages must be 3, 4, or 3,4")
    return tuple(int(part) for part in parts)


def build_dw_terminal_rmsnorm(
    config: ComplexScanConfig | None = None,
    *,
    channels: tuple[int, int, int, int] = DEFAULT_CHANNELS,
    poles: tuple[int, int, int, int] = DEFAULT_POLES,
    depth: tuple[int, int, int, int] = DEFAULT_DEPTH,
    post_hidden_ratio: float = POST_HIDDEN_RATIO,
    normalize: bool = False,
    factorized_reader: bool = False,
    forward_vertical_only: bool = False,
    non_redundant_four_directions: bool = False,
    stage4_feature_nr4_correlation: bool = False,
    nr4_feature_stages: tuple[int, ...] = (),
) -> VisionAlphabetIN100:
    """Build VA-Ablation-10-dw-terminal-rmsnorm with a terminal affine head."""
    active_config = config if config is not None else model_config()
    stages = set(nr4_feature_stages)
    if stages - {3, 4}:
        raise ValueError("NR4 feature correlation is available in stages 3 and 4")
    if stage4_feature_nr4_correlation:
        stages.add(4)
    backbone = _build_backbone(
        active_config,
        tuple(c // 2 for c in channels),
        poles,
        depth,
        post_hidden_ratio=post_hidden_ratio,
        nr4_feature_stages=tuple(sorted(stages)),
    )
    for module in backbone.modules():
        if isinstance(module, FactorizedComplexConv2dReader):
            module.execution_mode = "factorized_triton"
    result = VisionAlphabetIN100(
        backbone, normalize=normalize, forward_vertical_only=forward_vertical_only,
        non_redundant_four_directions=non_redundant_four_directions,
    )
    clean = forward_vertical_only and not non_redundant_four_directions
    if clean:
        descriptor_dim = backbone.descriptor_dim // 2
        old = result.classifier.affine.linear
        with torch.random.fork_rng(devices=[]):
            backbone.classifier = TerminalAffineClassifier(
                descriptor_dim, descriptor_dim, active_config.output_dim
            )
        with torch.no_grad():
            new = result.classifier.affine.linear
            new.weight.zero_()
            new.weight[:, :descriptor_dim // 2].copy_(old.weight[:, :descriptor_dim // 2])
            new.bias.copy_(old.bias)
        backbone.descriptor_dim = descriptor_dim
    enable_memory_training_(result)
    if not factorized_reader:
        replace_readers_(result)
    terminal_reader = result.backbone.terminal.pole_input_projection
    stage4_norm = result.backbone.same_resolution_blocks["7"].reader.input_norm
    if stage4_norm is None:
        raise RuntimeError("expected non-null input_norm on stage4 same-resolution reader")
    terminal_reader.input_norm = copy.deepcopy(stage4_norm)
    terminal_reader.match_input_rms = False
    expected_parameters = 2_988_260 if factorized_reader else PARAMETERS
    if clean:
        expected_parameters -= 51_200
    if (
        (channels, poles, depth) == (DEFAULT_CHANNELS, DEFAULT_POLES, DEFAULT_DEPTH)
        and post_hidden_ratio == POST_HIDDEN_RATIO
        and active_config.output_dim == 100
        and sum(p.numel() for p in result.parameters()) != expected_parameters
    ):
        raise RuntimeError(f"parameter count mismatch: expected {expected_parameters}")
    return result
