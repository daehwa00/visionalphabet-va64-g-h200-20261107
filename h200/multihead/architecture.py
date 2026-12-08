"""Build the depth-8 Nano and install optional pre/post scan adapters."""
from copy import deepcopy
from functools import lru_cache
import inspect
from textwrap import dedent
from types import MethodType

import math

import torch
from torch import nn
from torch.nn import functional as F

from alphabet.complex_scan_stage import ComplexScanStage
from alphabet.memory_backbone import FactorizedMemoryReader, MemoryBackbone
from alphabet.softball_lindblad_unified import block_coefficients, install_unified_lindblad_, reference_readout
from alphabet.softball_lindblad_unified_flash import flash_grouped_readout
from v3_even42 import _early_forward, build_v3_even42

from observables import ContextEncoder, QueryResidual, SoftCHC, identity_depthwise, zero_projection

TRAIN_VARIANTS = ("V3.2-Polar-W64", "V3.2-Polar-DecMCO", "V3.2-Polar-SoftCHC")
VARIANTS = ("base", "V3.2-Polar", *TRAIN_VARIANTS, "V3.2-Polar-H64")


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


class PolarWrite(ContextEncoder):
    def __init__(self, width, hidden):
        super().__init__(width, hidden, 160)

    def forward(self, source, drive):
        parameters = self.encode(source).unflatten(-1, (32, 5))
        amplitude = 2 * parameters[..., 0].sigmoid()
        rotated = rotate(parameters[..., 1:], drive.float()).unflatten(-1, (2, 32, 2))
        return (rotated * amplitude.unsqueeze(-2).unsqueeze(-1)).flatten(-3).to(drive.dtype)


def coefficients(angles):
    phi, theta, alpha, beta = angles.unbind(-1)
    c, s = theta.cos(), theta.sin()
    phase_r, phase_i = phi.cos(), phi.sin()
    diag_r, diag_i = c * alpha.cos(), c * alpha.sin()
    mix_r, mix_i = s * beta.cos(), s * beta.sin()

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


def scan_and_collapse(reader, write, scan, collapse, source):
    drive = write(source, reader(source))
    axes = block_coefficients(scan, (*drive.shape[:-1], 256))
    jump = hasattr(scan, "jump_raw_h")
    promote = torch.is_autocast_enabled("cuda")
    grouped = drive.is_cuda and all(0 < side <= 16 for side in drive.shape[1:3])
    if grouped:
        fields = flash_grouped_readout(drive, *axes, jump, promote)
        collapsed = collapse.collapse_grouped(fields)
    else:
        fields = reference_readout(drive, *axes, jump=jump, promote=promote)
        collapsed = torch.cat(collapse(fields), -1)
    return collapsed, fields, grouped, drive.dtype


class SecondPolarBank(nn.Module):
    def __init__(self, block, width):
        super().__init__()
        self.reader = deepcopy(block.reader)
        self.pole_scan = deepcopy(block.pole_scan)
        self.path_collapse = deepcopy(block.path_collapse)
        self.polar_write = PolarWrite(width, 32)

    def forward(self, source):
        collapsed, _, _, _ = scan_and_collapse(
            self.reader, self.polar_write, self.pole_scan, self.path_collapse, source,
        )
        return collapsed


def late_forward(block, source):
    collapsed, fields, grouped, dtype = scan_and_collapse(
        block.reader, block.polar_write, block.pole_scan, block.path_collapse, source,
    )
    if block.mco_read is not None:
        collapsed = block.mco_read(source, fields, collapsed, grouped=grouped)
    if block.soft_chc is not None:
        collapsed = block.soft_chc(source, fields, collapsed, grouped=grouped)
    if block.second_bank is not None:
        collapsed = (collapsed + block.second_bank(source)) * (1 / math.sqrt(2))
    memory = block.memory_projection(collapsed.to(dtype))
    return block.post_fusion.forward_residual_packed(source, memory)


def early_blocks(model):
    backbone = model.backbone
    return (
        ("S1", backbone.same_resolution_blocks["56"], False, 8),
        ("stage1", backbone.stage1, True, 8),
        ("S2", backbone.same_resolution_blocks["28"], False, 16),
        ("stage2", backbone.stage2, True, 16),
        ("stage3", backbone.stage3, True, 16),
    )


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
        for _, block, transition, heads in early_blocks(model):
            add_early_gate(block, transition, heads)
        torch.manual_seed(501)
        for index, (_, block) in enumerate(late_blocks(model)):
            collapse = block.path_collapse
            if (collapse.order, collapse.adjoint_precision, collapse.backend) != ("pre_adjoint", "bf16", "cuda"):
                raise RuntimeError("Unexpected certified readout configuration")
            width = block.reader.input_channels
            block.polar_write = PolarWrite(width, 64 if variant == "V3.2-Polar-W64" else 32)
            block.mco_read = block.soft_chc = block.second_bank = None
            # Preserve the same write initialization in the 32-wide variants.
            with torch.random.fork_rng(devices=[]):
                if variant == "V3.2-Polar-DecMCO":
                    torch.manual_seed(502 + index)
                    block.mco_read = QueryResidual(width, generator, complementary=True)
                if variant == "V3.2-Polar-SoftCHC":
                    torch.manual_seed(503 + index)
                    block.soft_chc = SoftCHC(width, generator)
                if variant == "V3.2-Polar-H64":
                    torch.manual_seed(504 + index)
                    block.second_bank = SecondPolarBank(block, width)
            block._forward_packed = MethodType(late_forward, block)
    return model
