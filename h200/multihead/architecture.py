"""Build the depth-8 Nano and install optional pre/post scan adapters."""
from functools import lru_cache
import inspect
from textwrap import dedent
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from alphabet.complex_scan_stage import ComplexScanStage
from alphabet.memory_backbone import FactorizedMemoryReader, MemoryBackbone
from alphabet.softball_lindblad_unified import block_coefficients, install_unified_lindblad_, reference_readout
from alphabet.softball_lindblad_unified_flash import flash_grouped_readout
from v3_even42 import _early_forward, build_v3_even42

from observables import CrossHeadCoherentObs, QueryResidual, Router, identity_depthwise, zero_projection

VARIANTS = ("base", "D", "CHC-R4", "CHC-R8", "QO-K4", "MCO-K4", "UR-U2", "D+QO")
TRAIN_VARIANTS = ("MCO-K4", "CHC-R8", "D+QO")


@lru_cache
def adapted(function, original, replacement):
    source = dedent(inspect.getsource(function))
    if source.count(original) != 1:
        raise RuntimeError(f"Certified integration point changed in {function.__qualname__}")
    namespace = function.__globals__.copy()
    if function is MemoryBackbone.__init__:
        namespace["__class__"] = MemoryBackbone
        source = source.replace("super().__init__()", "super(__class__, self).__init__()")
    exec(compile(source.replace(original, replacement), inspect.getfile(function), "exec"), namespace)
    return namespace[function.__name__]


@lru_cache
def depth_builder():
    # Identical Nano builder adaptations to the prior seed-501 experiments.
    depth = (2, 2, 8, 3)
    build = adapted(build_v3_even42, "depth=(2,2,5,3)", f"depth={depth}")
    namespace = build.__globals__
    namespace["install_unified_lindblad_"] = adapted(
        install_unified_lindblad_, "if len(blocks) != 6 or any(", "if len(blocks) != 9 or any(",
    )
    return build


class WriteGate(nn.Module):
    def __init__(self, width, heads, modes):
        super().__init__()
        self.width, self.heads, self.modes = width, heads, modes
        self.dwconv = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.projection = nn.Linear(width, heads)
        identity_depthwise(self.dwconv)
        zero_projection(self.projection)

    def forward(self, source, drive):
        source = F.rms_norm(source.float(), (self.width,), eps=1e-6)
        context = self.dwconv(source.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        amplitude = 2 * self.projection(context).float().sigmoid()
        parts = drive.unflatten(-1, (2, self.heads, self.modes))
        return (parts * amplitude.unsqueeze(-2).unsqueeze(-1)).to(drive.dtype).flatten(-3)


class WriteRotation(Router):
    def forward(self, source, drive):
        return rotate(self.logits(source), drive.float()).to(drive.dtype)


def coefficients(angles):
    phi, theta, psi, delta = angles.unbind(-1)
    c, s = theta.cos(), theta.sin()
    phase_r, phase_i = phi.cos(), phi.sin()
    diag_r, diag_i = c * psi.cos(), c * psi.sin()
    mix_r, mix_i = s * delta.cos(), s * delta.sin()

    def with_global_phase(real, imag):
        return phase_r * real - phase_i * imag, phase_i * real + phase_r * imag

    return (with_global_phase(diag_r, diag_i), with_global_phase(mix_r, mix_i),
            with_global_phase(-mix_r, mix_i), with_global_phase(diag_r, -diag_i))


def rotate(angles, drive):
    (a_r, a_i), (b_r, b_i), (c_r, c_i), (d_r, d_i) = coefficients(angles)
    real, imag = drive.unflatten(-1, (2, 32, 2)).unbind(-3)
    u_r, v_r = real.unbind(-1)
    u_i, v_i = imag.unbind(-1)
    first_r = (a_r * u_r - a_i * u_i) + (b_r * v_r - b_i * v_i)
    first_i = (a_r * u_i + a_i * u_r) + (b_r * v_i + b_i * v_r)
    second_r = (c_r * u_r - c_i * u_i) + (d_r * v_r - d_i * v_i)
    second_i = (c_r * u_i + c_i * u_r) + (d_r * v_i + d_i * v_r)
    rotated_real = torch.stack((first_r, second_r), -1)
    rotated_imag = torch.stack((first_i, second_i), -1)
    return torch.stack((rotated_real, rotated_imag), -3).flatten(-3)


def late_blocks(model):
    backbone = model.backbone
    for size, stage, count in (("14", 3, 7), ("7", 4, 2)):
        blocks = (backbone.same_resolution_blocks[size], *backbone.extra_same_resolution_blocks[size])
        if len(blocks) != count:
            raise RuntimeError(f"Unexpected S{stage} depth")
        for index, block in enumerate(blocks, 1):
            yield f"S{stage}.{index}", block


def late_forward(block, source):
    drive = block.reader(source)
    if block.write_adapter is not None:
        drive = block.write_adapter(source, drive)
    axes = block_coefficients(block.pole_scan, (*drive.shape[:-1], 256))
    jump = hasattr(block.pole_scan, "jump_raw_h")
    promote = torch.is_autocast_enabled("cuda")
    collapse = block.path_collapse
    grouped = drive.is_cuda and all(0 < side <= 16 for side in drive.shape[1:3])
    if grouped:
        fields = flash_grouped_readout(drive, *axes, jump, promote)
        collapsed = collapse.collapse_grouped(fields)
    else:
        fields = reference_readout(drive, *axes, jump=jump, promote=promote)
        collapsed = torch.cat(collapse(fields), -1)
    if block.query_readout is not None:
        collapsed = block.query_readout(source, fields, collapsed, grouped=grouped)
    memory = block.memory_projection(collapsed.to(drive.dtype))
    if block.cross_head_readout is not None:
        memory = block.cross_head_readout(fields, memory, grouped=grouped)
    return block.post_fusion.forward_residual_packed(source, memory)


def add_early_gate(block, transition, heads):
    reader = block.pole_input_projection if transition else block.reader
    if not isinstance(reader, FactorizedMemoryReader) or reader.output_modes != heads * 4:
        raise RuntimeError("Write gate cannot be attached to this reader")
    block.write_adapter = WriteGate(reader.input_channels, heads, 4)
    if transition:
        function, receiver = ComplexScanStage._forward_packed, "self"
        line = "drive = self.pole_input_projection(source)"
    else:
        function, receiver = _early_forward, "block"
        line = "drive = block.reader(source)"
    forward = adapted(function, line, line + f"\n    drive = {receiver}.write_adapter(source, drive)")
    block._forward_packed = MethodType(forward, block)


def build_model(variant, classes=100):
    if variant not in VARIANTS:
        raise ValueError(variant)
    torch.manual_seed(501)
    guard = "if sum(isinstance(m, SwiGLU) for _, _, m in replacements) != 11:"
    original = MemoryBackbone.__init__
    MemoryBackbone.__init__ = adapted(original, guard, guard.replace("11", "14"))
    try:
        model = depth_builder()(classes, unitary_channel=True, channels=(64, 88, 104, 168),
                                early_poles=(32, 64), post_ratio=1.75)
    finally:
        MemoryBackbone.__init__ = original
    if variant == "base":
        return model
    generator = torch.Generator().manual_seed(501)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        if variant in ("D", "D+QO"):
            backbone = model.backbone
            for block, transition, heads in (
                (backbone.same_resolution_blocks["56"], False, 8),
                (backbone.stage1, True, 8),
                (backbone.same_resolution_blocks["28"], False, 16),
                (backbone.stage2, True, 16),
                (backbone.stage3, True, 16),
            ):
                add_early_gate(block, transition, heads)
        torch.manual_seed(501)
        for _, block in late_blocks(model):
            collapse = block.path_collapse
            if (collapse.order, collapse.adjoint_precision, collapse.backend) != ("pre_adjoint", "bf16", "cuda"):
                raise RuntimeError("Unexpected certified readout configuration")
            width = block.reader.input_channels
            block.write_adapter = block.query_readout = block.cross_head_readout = None
            if variant in ("D", "D+QO"):
                with torch.random.fork_rng(devices=[]):
                    block.write_adapter = WriteGate(width, 32, 2)
            if variant == "UR-U2":
                block.write_adapter = WriteRotation(width)
            if variant in ("QO-K4", "D+QO", "MCO-K4"):
                block.query_readout = QueryResidual(width, generator, complementary=variant == "MCO-K4")
            if variant in ("CHC-R4", "CHC-R8"):
                block.cross_head_readout = CrossHeadCoherentObs(width, int(variant[-1]), generator)
            block._forward_packed = MethodType(late_forward, block)
    return model
