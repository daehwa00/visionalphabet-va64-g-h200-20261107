"""Install anchored observables on the eleven scan blocks of a Lindblad Pico."""

from __future__ import annotations

from torch import nn

from .bdg_nambu_readout import BdGNambuReadout, NormMode
from .early_anchored_readout import ScalarAnchoredCoherentReadout


def _replace(block: nn.Module, name: str, layer: nn.Module) -> None:
    previous = getattr(block, name)
    layer.to(next(previous.parameters())).train(block.training)
    # Preserve compatible learned coordinates when switching normalization or backend.
    current = layer.state_dict()
    compatible = {
        key: value
        for key, value in previous.state_dict().items()
        if key in current and current[key].shape == value.shape
    }
    layer.load_state_dict(compatible, strict=False)
    setattr(block, name, layer)


def install_unified_anchored_v2_(
    model: nn.Module,
    norm_mode: NormMode = "rayleigh",
    *,
    bogoliubov_squeezing: bool = False,
    early_readouts: bool = True,
    fused: bool = True,
    fuse_scan: bool = True,
) -> nn.Module:
    """Convert an assembled six-block Lindblad Pico before creating its optimizer.

    The default installs five scalar observables and six channel-mixed observables.
    Set early_readouts=False on the original Pico to install S3/S4-only R7.
    Optional squeezing adds learned coordinates to the six channel-mixed blocks.
    """
    backbone = model.backbone
    stages = [backbone.stage1, backbone.stage2, backbone.stage3]
    early = [backbone.same_resolution_blocks[key] for key in ("56", "28")]
    late = [
        backbone.same_resolution_blocks["14"],
        *backbone.extra_same_resolution_blocks["14"],
        backbone.same_resolution_blocks["7"],
    ]
    if len(late) != 6 or any(b.pole_modes != 128 or b.pole_scan.modes != 32 for b in late):
        raise ValueError("expected the six Lindblad blocks of the production Pico backbone")
    if not early_readouts and any(
        isinstance(layer, ScalarAnchoredCoherentReadout)
        for layer in [
            *(b.path_collapse for b in early),
            *(b.quadrant_path_mode_combiner for b in stages),
        ]
    ):
        raise ValueError("S3/S4-only installation requires the five original early combiners")
    if early_readouts:
        for block in early:
            _replace(
                block,
                "path_collapse",
                ScalarAnchoredCoherentReadout(block.pole_modes, norm_mode, fused=fused),
            )
        for block in stages:
            _replace(
                block,
                "quadrant_path_mode_combiner",
                ScalarAnchoredCoherentReadout(block.modes, norm_mode, fused=fused),
            )
            block._fuse_coarse_path = False
        if not fuse_scan:
            for block in early:
                block.path_collapse.fuse_scan = False
            for block in stages:
                block.quadrant_path_mode_combiner.fuse_scan = False
    for block in late:
        layer = BdGNambuReadout(
            use_bdg=False,
            direction_magnitude=True,
            norm_mode=norm_mode,
            bogoliubov_squeezing=bogoliubov_squeezing,
            fused_readout=fused,
        )
        _replace(block, "path_collapse", layer)
    backbone._unified_anchored_v2 = True
    return model
