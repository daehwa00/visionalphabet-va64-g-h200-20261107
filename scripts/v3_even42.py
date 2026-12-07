"""Build the Even42 Pico with the trained early and late Nambu coordinates."""
from functools import partial
from types import MethodType

import torch
from torch import nn

import alphabet_model_builder as builder
from alphabet.memory_backbone import MemoryReadProjection
from alphabet.nambu_readout import EarlyBogoliubovNambuReadout, LateBogoliubovNambuReadout
from alphabet.nosoftnorm import NoSoftNormReadout, UnitaryChannelReadout
from alphabet.product_scan_pipeline import product_scan_anchored_packed
from alphabet.same_resolution_depth import ComplexLinear, SameResolutionPoleScanBlock, semi_orthogonal_complex_linear_
from alphabet.softball_lindblad_unified import install_unified_lindblad_
from alphabet.terminal_coherent_g_fast import install_terminal_coherent_g_fast_


class _LindbladBlock(SameResolutionPoleScanBlock):
    """Mark the six 128-mode observable blocks for the unified installer."""


def _matrix_poles(scan, shape):
    axes = builder.ComplexScanStage.pole_coefficients(scan, shape)
    def expand(axis):
        re, im = (v.repeat_interleave(4, -1) for v in axis[:2])
        return re, im, torch.ones_like(re), torch.zeros_like(im)
    return tuple(expand(axis) for axis in axes)


def _early_forward(block, source):
    drive = block.reader(source)
    scan = block.pole_scan
    px, py = scan.pole_coefficients((*drive.shape[:-1], block.pole_modes))
    if getattr(block.path_collapse, "fuse_scan", False):
        if hasattr(block.path_collapse, "scan_packed"):
            memory = block.path_collapse.scan_packed(
                px, py, drive, gain_normalization=scan.product_gain_normalization,
                memory_policy=scan.scan_memory_policy,
            )
        else:
            fields = block.path_collapse.scan(
                px, py, drive, gain_normalization=scan.product_gain_normalization,
                memory_policy=scan.scan_memory_policy,
            )
            memory = torch.cat(fields, -1)
    else:
        fields, _ = product_scan_anchored_packed(
            px, py, drive, gain_normalization=scan.product_gain_normalization,
            memory_policy=scan.scan_memory_policy, ordered_pole_gradients=True,
        )
        memory = block.path_collapse(fields).to(drive.dtype)
    if block.memory_projection is not None:
        memory = block.memory_projection.forward_packed(memory)
    return block.post_fusion.forward_residual_packed(source, memory)


def build_v3_even42(
    classes=1000, *, unitary_channel=None, channels=(64, 72, 80, 128), early_poles=(32, 64),
    post_ratio=1.75,
    full_nambu=False, experimental_fusion=False, pole_output="bf16",
):
    """Build the unitary-channel Even42 model with independent Early anchors.

    Pico uses a post-hidden ratio of 1.75. Nano uses 4.625 with the same
    channel and pole dimensions. Set unitary_channel=False for the legacy
    unconstrained channel parameterization.
    """
    if unitary_channel is None:
        unitary_channel = not full_nambu
    if unitary_channel and full_nambu:
        raise ValueError("Choose either the full Nambu late readout or the unitary channel readout")
    if pole_output not in ("bf16", "fp32"):
        raise ValueError("pole_output must be bf16 or fp32")
    model = builder.build_dw_terminal_rmsnorm(
        builder.model_config(output_dim=classes), channels=channels, poles=(*early_poles, 64, 64),
        depth=(2,2,5,3), post_hidden_ratio=post_ratio, factorized_reader=True,
        non_redundant_four_directions=True,
    )
    b = model.backbone
    for stage in model.modules():
        if isinstance(stage, builder.ComplexScanStage):
            stage.enable_pole_unclamp_()
    for size in ("14","7"):
        for block in (b.same_resolution_blocks[size],*b.extra_same_resolution_blocks[size]):
            block.__class__ = _LindbladBlock
            block.pole_modes = 128
            projection = ComplexLinear(128, block.modes)
            semi_orthogonal_complex_linear_(projection)
            block.memory_projection = MemoryReadProjection(projection)
            scan = block.pole_scan
            for name,value in list(scan.named_parameters(recurse=False)):
                setattr(scan,name,nn.Parameter(value.detach()[1::2].clone()))
            scan.modes = 32
            scan.pole_coefficients = MethodType(_matrix_poles, scan)
    modes = b.terminal.modes
    model.delta_re = nn.Parameter(torch.zeros(modes,modes))
    model.delta_im = nn.Parameter(torch.zeros_like(model.delta_re))
    readout = LateBogoliubovNambuReadout if full_nambu else NoSoftNormReadout
    if unitary_channel:
        readout = UnitaryChannelReadout
    install_unified_lindblad_(model,block_type=_LindbladBlock, order="pre_adjoint",
        adjoint_precision="bf16",observable_type=partial(readout,direction_rng=torch.Generator().manual_seed(501)))
    install_terminal_coherent_g_fast_(model)
    if full_nambu:
        for layer in list(model.modules()):
            if isinstance(layer,LateBogoliubovNambuReadout):
                layer.extend()
    generator = torch.Generator().manual_seed(501)
    for block,stage in ((b.same_resolution_blocks["56"],False),(b.stage1,True),
                        (b.same_resolution_blocks["28"],False),(b.stage2,True),(b.stage3,True)):
        if stage:
            block.quadrant_path_mode_combiner = EarlyBogoliubovNambuReadout(block.modes,generator)
            block._fuse_coarse_path = False
        else:
            block.path_collapse = EarlyBogoliubovNambuReadout(block.pole_modes,generator)
            block._forward_packed = MethodType(_early_forward,block)
    if experimental_fusion or unitary_channel:
        for layer in model.modules():
            if isinstance(layer, EarlyBogoliubovNambuReadout):
                layer.fuse_scan = True
            if isinstance(layer, NoSoftNormReadout):
                layer.experimental_pole_output = pole_output
    if unitary_channel:
        from alphabet.training_compiler import Even42StemMap

        params = model.backbone.analysis.parametrizations.weight
        params[0] = Even42StemMap(params[0].base)
    return model
