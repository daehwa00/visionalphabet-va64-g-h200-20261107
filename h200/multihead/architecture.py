"""Build the depth-8 Nano and install optional pre/post scan adapters."""
from __future__ import annotations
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
from alphabet.terminal_coherent_g_fast import _forward as terminal_forward
from v3_even42 import _early_forward, build_v3_even42

from observables import ContextEncoder, SoftCHC

CHAMPION = "V3.2-PhasorBiPolar"
UNITARY = f"{CHAMPION}-UnitaryG"
HEADS64 = f"{CHAMPION}-S3H64"
SOFT_CHC = f"{CHAMPION}-SoftCHC"
FULL_STACK = f"{CHAMPION}-FullStack"
TRAIN_VARIANTS = (UNITARY, HEADS64, FULL_STACK)
VARIANTS = ("base", CHAMPION, UNITARY, SOFT_CHC, HEADS64, FULL_STACK)
DROP_PATH = {UNITARY: 0.05, HEADS64: 0.10, FULL_STACK: 0.05}


@lru_cache
def adapted(function, original, replacement, *additional):
    source = dedent(inspect.getsource(function))
    for old, new in ((original, replacement), *additional):
        if source.count(old) != 1:
            raise RuntimeError(f"Certified integration point changed in {function.__qualname__}")
        source = source.replace(old, new)
    namespace = function.__globals__.copy()
    if function is MemoryBackbone.__init__:
        namespace["__class__"] = MemoryBackbone
        source = source.replace("super().__init__()", "super(__class__, self).__init__()")
    exec(compile(source, inspect.getfile(function), "exec"), namespace)
    return namespace[function.__name__]


@lru_cache
def depth_builder(seed):
    depth = (2, 2, 8, 3)
    direction_seed = "direction_rng=torch.Generator().manual_seed(501)"
    build = adapted(build_v3_even42, "depth=(2,2,5,3)", f"depth={depth}",
                    (direction_seed, direction_seed.replace("501", str(seed))))
    namespace = build.__globals__
    namespace["install_unified_lindblad_"] = adapted(
        install_unified_lindblad_, "if len(blocks) != 6 or any(", "if len(blocks) != 9 or any(",
    )
    return build


def phasor_action(parameters, drive):
    amplitude, phase = parameters.unbind(-1)
    gain = 2 * amplitude.sigmoid()
    c, s = phase.cos(), phase.sin()
    real, imag = drive.float().chunk(2, -1)
    return torch.cat((gain * (c * real - s * imag), gain * (s * real + c * imag)), -1).to(drive.dtype)


class Phasor(ContextEncoder):
    def __init__(self, width, modes):
        super().__init__(width, 32, 2 * modes)

    def forward(self, source, drive):
        return phasor_action(self.encode(source).unflatten(-1, (-1, 2)), drive)


class Polar(ContextEncoder):
    def __init__(self, width):
        super().__init__(width, 32, 160)

    def forward(self, source, drive):
        parameters = self.encode(source).unflatten(-1, (32, 5))
        amplitude = 2 * parameters[..., 0].sigmoid()
        pairs = drive.shape[-1] // 128
        rotated = rotate(parameters[..., 1:], drive.float()).unflatten(-1, (2, 32, pairs, 2))
        return (rotated * amplitude[..., None, :, None, None]).flatten(-4).to(drive.dtype)


class DirGate(ContextEncoder):
    def __init__(self, width):
        super().__init__(width, 32, 4 * 32)

    def forward(self, source, fields, *, grouped):
        gate = (2 * self.encode(source).sigmoid()).unflatten(-1, (4, 32)).to(fields.dtype)
        if grouped:
            return (fields.unflatten(-1, (2, 32)) * gate.unsqueeze(0).unsqueeze(-2)).flatten(-2)
        return (fields.unflatten(-1, (2, 32, 4)) * gate[..., None, :, None]).flatten(-3)


class DropPath(nn.Module):
    def __init__(self, rate):
        super().__init__()
        self.rate = rate
        self.enabled = True

    def forward(self, source, output):
        if not self.training or not self.enabled or self.rate == 0:
            return output
        keep = 1 - self.rate
        shape = (output.shape[0],) + (1,) * (output.ndim - 1)
        mask = torch.empty(shape, device=output.device, dtype=output.dtype).bernoulli_(keep)
        return source + (output - source) * (mask / keep)


def set_drop_path(model, enabled):
    for module in model.modules():
        if isinstance(module, DropPath):
            module.enabled = enabled


def cayley_mixing(raw):
    # A real matrix stores the independent coordinates of one skew-Hermitian matrix.
    with torch.autocast(raw.device.type, enabled=False):
        raw = raw.float()
        lower = raw.tril(-1)
        upper = raw.triu(1)
        real = lower - lower.T
        imag = upper + upper.T + raw.diag().diag()
        skew = torch.cat((torch.cat((real, -imag), -1), torch.cat((imag, real), -1)), -2)
        identity = torch.eye(skew.shape[0], dtype=raw.dtype, device=raw.device)
        # Solve for G-I directly. The unchecked solve keeps CUDA capture asynchronous.
        delta, _ = torch.linalg.solve_ex(identity - skew, 2 * skew, check_errors=False)
        modes = raw.shape[0]
        return delta[:modes, :modes].contiguous(), delta[modes:, :modes].contiguous()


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
    real, imag = drive.unflatten(-1, (2, 32, -1, 2)).unbind(-4)
    a_r, a_i, b_r, b_i, c_r, c_i, d_r, d_i = (
        value.unsqueeze(-1) for value in (a_r, a_i, b_r, b_i, c_r, c_i, d_r, d_i)
    )
    u_r, v_r = real.unbind(-1)
    u_i, v_i = imag.unbind(-1)
    first_r = (a_r * u_r - a_i * u_i) + (b_r * v_r - b_i * v_i)
    first_i = (a_r * u_i + a_i * u_r) + (b_r * v_i + b_i * v_r)
    second_r = (c_r * u_r - c_i * u_i) + (d_r * v_r - d_i * v_i)
    second_i = (c_r * u_i + c_i * u_r) + (d_r * v_i + d_i * v_r)
    rotated_real = torch.stack((first_r, second_r), -1)
    rotated_imag = torch.stack((first_i, second_i), -1)
    return torch.stack((rotated_real, rotated_imag), -4).flatten(-4)


def late_blocks(model):
    backbone = model.backbone
    for size, stage, count in (("14", 3, 7), ("7", 4, 2)):
        blocks = (backbone.same_resolution_blocks[size], *backbone.extra_same_resolution_blocks[size])
        if len(blocks) != count:
            raise RuntimeError(f"Unexpected S{stage} depth")
        for index, block in enumerate(blocks, 1):
            yield f"S{stage}.{index}", block


def bank_memory(bank, source):
    drive = bank.polar_write(source, bank.reader(source))
    axes = block_coefficients(bank.pole_scan, (*drive.shape[:-1], 256))
    jump = hasattr(bank.pole_scan, "jump_raw_h")
    promote = torch.is_autocast_enabled("cuda")
    grouped = drive.is_cuda and all(0 < side <= 16 for side in drive.shape[1:3])
    if grouped:
        fields = flash_grouped_readout(drive, *axes, jump, promote)
    else:
        fields = reference_readout(drive, *axes, jump=jump, promote=promote)
    if bank.dir_gate is not None:
        fields = bank.dir_gate(source, fields, grouped=grouped)
    if grouped:
        collapsed = bank.path_collapse.collapse_grouped(fields)
    else:
        collapsed = torch.cat(bank.path_collapse(fields), -1)
    memory = bank.polar_read(source, collapsed)
    if bank.soft_chc is not None:
        memory = bank.soft_chc(source, fields, memory, grouped=grouped)
    return bank.memory_projection(memory.to(drive.dtype))


class BankFusion(nn.Module):
    def forward(self, first, second):
        return (first + second) * (1 / math.sqrt(2))


class SecondPolarBank(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.reader = block.reader
        self.pole_scan = block.pole_scan
        self.path_collapse = block.path_collapse
        self.memory_projection = block.memory_projection
        self.polar_write = Polar(block.reader.input_channels)
        self.polar_read = Polar(block.reader.input_channels)
        self.dir_gate = self.soft_chc = None

    def forward(self, source):
        return bank_memory(self, source)


def late_forward(block, source):
    memory = bank_memory(block, source)
    if block.second_bank is not None:
        memory = block.bank_fusion(memory, block.second_bank(source))
    output = block.post_fusion.forward_residual_packed(source, memory)
    return block.drop_path(source, output)


def early_blocks(model):
    backbone = model.backbone
    return (
        ("S1", backbone.same_resolution_blocks["56"], False, 8),
        ("stage1", backbone.stage1, True, 8),
        ("S2", backbone.same_resolution_blocks["28"], False, 16),
        ("stage2", backbone.stage2, True, 16),
        ("stage3", backbone.stage3, True, 16),
    )


def add_early_phasors(block, transition, modes, rate):
    reader = block.pole_input_projection if transition else block.reader
    if not isinstance(reader, FactorizedMemoryReader) or reader.output_modes != modes:
        raise RuntimeError("Phasor cannot be attached to this reader")
    block.write_adapter = Phasor(reader.input_channels, modes)
    if transition:
        function = ComplexScanStage._forward_packed
        line = "drive = self.pole_input_projection(source)"
        forward = adapted(function, line, line + "\n    drive = self.write_adapter(source, drive)")
    else:
        block.read_adapter = Phasor(reader.input_channels, modes)
        block.drop_path = DropPath(rate)
        # Install both read and residual hooks on the source before compiling.
        forward = early_residual_forward()
    block._forward_packed = MethodType(forward, block)


@lru_cache
def early_residual_forward():
    return adapted(
        _early_forward,
        "drive = block.reader(source)", "drive = block.write_adapter(source, block.reader(source))",
        ("if block.memory_projection is not None:",
         "memory = block.read_adapter(source, memory)\n    if block.memory_projection is not None:"),
        ("return block.post_fusion.forward_residual_packed(source, memory)",
         "output = block.post_fusion.forward_residual_packed(source, memory)\n"
         "    return block.drop_path(source, output)"),
    )


def build_nano(classes, seed):
    torch.manual_seed(seed)
    guard = "if sum(isinstance(m, SwiGLU) for _, _, m in replacements) != 11:"
    original = MemoryBackbone.__init__
    MemoryBackbone.__init__ = adapted(original, guard, guard.replace("11", "14"))
    try:
        return depth_builder(seed)(classes, unitary_channel=True, channels=(64, 88, 104, 168),
                               early_poles=(32, 64), post_ratio=1.75)
    finally:
        MemoryBackbone.__init__ = original


def build_model(variant, classes=100):
    if variant not in VARIANTS:
        raise ValueError(variant)
    model = build_nano(classes, 501)
    if variant == "base":
        return model
    drop_rate = DROP_PATH.get(variant, 0)
    residual_rates = [drop_rate * index / 10 for index in range(11)]
    generator = torch.Generator().manual_seed(501)
    with torch.random.fork_rng(devices=[]):
        banks = {}
        if variant == HEADS64:
            donor = build_nano(classes, 1501)
            torch.manual_seed(1501)
            banks = {tag: SecondPolarBank(block) for tag, block in late_blocks(donor) if tag.startswith("S3.")}
            del donor
        torch.manual_seed(501)
        early_rates = {"S1": residual_rates[0], "S2": residual_rates[1]}
        for tag, block, transition, heads in early_blocks(model):
            add_early_phasors(block, transition, heads * 4, early_rates.get(tag, 0))
        torch.manual_seed(501)
        for index, (tag, block) in enumerate(late_blocks(model)):
            collapse = block.path_collapse
            if (collapse.order, collapse.adjoint_precision, collapse.backend) != ("pre_adjoint", "bf16", "cuda"):
                raise RuntimeError("Unexpected certified readout configuration")
            width = block.reader.input_channels
            block.polar_write = Polar(width)
            block.polar_read = Polar(width)
            block.dir_gate = block.soft_chc = None
            block.drop_path = DropPath(residual_rates[index + 2])
            block.second_bank = banks.get(tag)
            if block.second_bank is not None:
                block.bank_fusion = BankFusion()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(503 + index)
                if variant in (SOFT_CHC, FULL_STACK):
                    block.soft_chc = SoftCHC(width, generator)
                if variant == FULL_STACK:
                    block.dir_gate = DirGate(width)
            block._forward_packed = MethodType(late_forward, block)
    if variant in TRAIN_VARIANTS:
        model.terminal_cayley_raw = nn.Parameter(torch.zeros_like(model.delta_re))
        del model.delta_re, model.delta_im
        forward = adapted(terminal_forward, "mixing=(model.delta_re, model.delta_im)",
                          "mixing=cayley_mixing(model.terminal_cayley_raw)")
        forward.__globals__["cayley_mixing"] = cayley_mixing
        model.forward = MethodType(forward, model)
    return model
