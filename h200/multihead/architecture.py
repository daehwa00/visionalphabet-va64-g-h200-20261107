"""Build the archived Nano champion and its three relation scan variants."""
from __future__ import annotations
from functools import lru_cache
import inspect
from textwrap import dedent
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from alphabet.complex_scan_stage import ComplexScanStage
from alphabet.memory_backbone import FactorizedMemoryReader, MemoryBackbone
from alphabet.softball_lindblad_unified import _forward_packed as native_late_forward, install_unified_lindblad_
from alphabet.terminal_coherent_g_fast import _forward as terminal_forward
from v3_even42 import _early_forward, build_v3_even42

from observables import ContextEncoder, identity_depthwise, zero_projection
from pure_relation import add_half_pole_parameters
from lorentz import LorentzWrite, add_dephase, early_forward, late_forward, transition_forward
from s4_runtime import bipolar_transport_readout
from transport import Transport
import v60_transport as v60
import v63_transport as v63
import v7_transport as v7

SCALED = "V3.2-Polar-ScaledUG"
LATE = "V4.5-Late-LorentzPSD2x2-Carrier-Pauli"
REL = "V4.5-Late-LorentzPSD2x2-Carrier-RelRead"
ALL = "V5.0-Unified-AllStage-LorentzPSD2x2"
CLEAN_REL = REL + "-ZeroDephase"
GIBBS = "V4.5-Late-Gibbs2x2-Carrier-RelRead"
SL2 = "V5.1-Late-Lorentz2x2-Carrier-RelRead-S4SL2C"
SU2 = "V4.6-Late-Gibbs2x2-Carrier-RelRead-S4SU2Transport"
U2 = "V4.6-BiPolar-S4U2Transport-ScaledUG"
DIAGONAL = "V6.0-AllStage-Lorentz2x2-Carrier-DiagSL2C"
INPUT = "V6.1-AllStage-Lorentz2x2-Carrier-All9InputSL2C"
MEMORY = "V6.2-Late-Lorentz2x2-Carrier-H2VMemoryAware-S4SL2C"
STATIC_ALL = "all-stage-static-reference"
STATIC_FULL = "V6.3-StaticP1-Full-RelRead"
STATIC_TORQUE = "V6.3-StaticP1-TorqueOnly-RelRead"
STATIC_UNIFIED = "V6.3-StaticP1-Full-UnifiedRq"
STATIC_P1_VARIANTS = (STATIC_FULL, STATIC_TORQUE, STATIC_UNIFIED)
TRAIN_VARIANTS = (DIAGONAL, INPUT, MEMORY)
BENCH_VARIANTS = (SCALED, SL2, *TRAIN_VARIANTS)
VARIANTS = ("base", LATE, REL, CLEAN_REL, ALL, GIBBS, SU2, U2, STATIC_ALL,
            *BENCH_VARIANTS, *STATIC_P1_VARIANTS, *v7.VARIANTS)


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



def late_blocks(model):
    backbone = model.backbone
    for size, stage, count in (("14", 3, 7), ("7", 4, 2)):
        blocks = (backbone.same_resolution_blocks[size], *backbone.extra_same_resolution_blocks[size])
        if len(blocks) != count:
            raise RuntimeError(f"Unexpected S{stage} depth")
        for index, block in enumerate(blocks, 1):
            yield f"S{stage}.{index}", block



def early_blocks(model):
    backbone = model.backbone
    return (
        ("S1", backbone.same_resolution_blocks["56"], False, 8),
        ("stage1", backbone.stage1, True, 8),
        ("S2", backbone.same_resolution_blocks["28"], False, 16),
        ("stage2", backbone.stage2, True, 16),
        ("stage3", backbone.stage3, True, 16),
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


class WriteGate(nn.Module):
    def __init__(self, width, heads, modes):
        super().__init__()
        self.width, self.heads, self.modes = width, heads, modes
        self.dwconv = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.projection = nn.Linear(width, heads)
        identity_depthwise(self.dwconv)
        zero_projection(self.projection)

    def gain(self, source):
        source = F.rms_norm(source.float(), (self.width,), eps=1e-6)
        context = self.dwconv(source.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return 2 * self.projection(context).float().sigmoid()

    def forward(self, source, drive):
        amplitude = self.gain(source)
        parts = drive.unflatten(-1, (2, self.heads, self.modes))
        return (parts * amplitude.unsqueeze(-2).unsqueeze(-1)).to(drive.dtype).flatten(-3)


class EarlyLorentzWrite(WriteGate):
    def forward(self, source):
        return self.gain(source)


def polar_action(drive, frame):
    (ar, ai), (br, bi), (cr, ci), (dr, di) = frame
    re, im = drive.float().unflatten(-1, (2, 32, -1, 2)).unbind(-4)
    ar, ai, br, bi, cr, ci, dr, di = (
        value.unsqueeze(-1) for value in (ar, ai, br, bi, cr, ci, dr, di)
    )
    ur, vr = re.unbind(-1)
    ui, vi = im.unbind(-1)
    real = torch.stack(((ar * ur - ai * ui) + (br * vr - bi * vi),
                        (cr * ur - ci * ui) + (dr * vr - di * vi)), -1)
    imag = torch.stack(((ar * ui + ai * ur) + (br * vi + bi * vr),
                        (cr * ui + ci * ur) + (dr * vi + di * vr)), -1)
    return torch.stack((real, imag), -4).flatten(-4)


class Polar(ContextEncoder):
    def __init__(self, width):
        super().__init__(width, 32, 160)

    def frame(self, source):
        params = self.encode(source).unflatten(-1, (32, 5))
        return 2 * params[..., 0].sigmoid(), coefficients(params[..., 1:])

    @staticmethod
    def action(drive, frame):
        return polar_action(drive, frame).to(drive.dtype)

    @staticmethod
    def _write(drive, gain, frame):
        pair_count = drive.shape[-1] // 128
        rotated = polar_action(drive, frame).unflatten(-1, (2, 32, pair_count, 2))
        return (rotated * gain[..., None, :, None, None]).flatten(-4).to(drive.dtype)

    def forward(self, source, drive):
        return self._write(drive, *self.frame(source))


class ReadPolar(ContextEncoder):
    def __init__(self, width):
        super().__init__(width, 32, 128)

    def forward(self, source, collapsed):
        frame = coefficients(self.encode(source).unflatten(-1, (32, 4)))
        return Polar.action(collapsed, frame)


def scaled_mixing(raw, log_scale):
    with torch.autocast(raw.device.type, enabled=False):
        vr, vi = cayley_mixing(raw)
        scale = (1.5 * log_scale.float().tanh()).exp()
        return vr * scale + (scale - 1).diag(), vi * scale


@lru_cache
def adapter_forward(kind):
    if kind == "transition":
        function = ComplexScanStage._forward_packed
        reader = "drive = self.pole_input_projection(source)"
        write = "drive = self.write_adapter(source, drive)"
    else:
        function = _early_forward if kind == "early" else native_late_forward
        reader = "drive = block.reader(source)"
        write = "drive = block.write_adapter(source, drive)"
    if kind not in ("bipolar", "bipolar_s4"):
        return adapted(function, reader, reader + "\n    " + write)
    memory = "memory = block.memory_projection(collapsed.to(drive.dtype))"
    replacements = [(memory, "collapsed = block.read_adapter(source, collapsed)\n    " + memory)]
    if kind == "bipolar_s4":
        call = "reference_readout(drive, *axes, jump=jump, promote=promote)"
        replacements.extend((
            ("if not supported or collapse.backend == \"reference\":", "if True:"),
            (call, "block._transport_readout(drive, *axes, promote=promote)"),
        ))
    return adapted(function, reader, reader + "\n    " + write, *replacements)


def build_model(variant, classes=100):
    if variant not in VARIANTS:
        raise ValueError(variant)
    model = build_nano(classes, 501)
    if variant == "base":
        return model
    if variant in v7.VARIANTS:
        v7.install(model, variant == v7.UNIFIED)
        return install_terminal(model, variant)
    all_stage = variant in (DIAGONAL, INPUT, STATIC_ALL)
    static_late = variant in STATIC_P1_VARIANTS
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        for tag, block, transition, heads in early_blocks(model):
            reader = block.pole_input_projection if transition else block.reader
            if not isinstance(reader, FactorizedMemoryReader) or reader.rank != 4 or reader.output_modes != heads * 4:
                raise RuntimeError("Unexpected packed Early reader")
            block.write_adapter = WriteGate(reader.input_channels, heads, 4)
            if (variant == ALL or all_stage) and tag != "stage3":
                scan = block if transition else block.pole_scan
                add_half_pole_parameters(scan)
                if all_stage:
                    del scan.pair_dephase_raw_h, scan.pair_dephase_raw_v
                    if scan.damping_min < .01:
                        raise RuntimeError("Early scan damping floor is below the contraction margin")
                    if variant != STATIC_ALL:
                        block.v60_transport = v60.Controller(heads * 2, "diagonal")
                else:
                    for name, parameter in scan.named_parameters(recurse=False):
                        if name.startswith("phase_"):
                            parameter.requires_grad_(False)
                with torch.random.fork_rng(devices=[]):
                    block.write_adapter = EarlyLorentzWrite(reader.input_channels, heads * 2, 2)
                forward = transition_forward if transition else early_forward
                if all_stage:
                    forward = v60.transition_forward if transition else v60.early_forward
            else:
                forward = adapter_forward("transition" if transition else "early")
            block._forward_packed = MethodType(forward, block)

        torch.manual_seed(501)
        for index, (tag, block) in enumerate(late_blocks(model)):
            reader = block.reader
            if not isinstance(reader, FactorizedMemoryReader) or reader.rank != 4:
                raise RuntimeError("Unexpected packed Late reader")
            if variant in (SCALED, U2):
                block.write_adapter = Polar(reader.input_channels)
                forward = adapter_forward("late")
                if variant == U2:
                    with torch.random.fork_rng(devices=[]):
                        block.read_adapter = ReadPolar(reader.input_channels)
                    if tag.startswith("S4."):
                        block.transport = Transport("u2")
                        block._transport_readout = MethodType(bipolar_transport_readout, block)
                    forward = adapter_forward("bipolar_s4" if hasattr(block, "transport") else "bipolar")
            else:
                block.write_adapter = LorentzWrite(reader.input_channels)
                if variant in (LATE, REL, ALL):
                    add_dephase(block.pole_scan)
                if variant in (GIBBS, SU2):
                    block.gibbs_write = True
                    block.beta_raw = nn.Parameter(torch.full((32,), 0.54132485))
                if tag.startswith("S4.") and variant in (SL2, SU2, MEMORY):
                    block.transport = Transport("su2" if variant == SU2 else "sl2")
                    if variant in (SL2, MEMORY):
                        block.pole_scan.transport_min_sigma = 0.010026
                    if variant == MEMORY:
                        block.transport = v60.Controller(32, "horizontal")
                        block.memory_transport = v60.Controller(32, "memory")
                block.relational_readout = variant in (REL, CLEAN_REL, SL2, GIBBS, SU2)
                forward = late_forward
                if all_stage:
                    if variant != STATIC_ALL:
                        block.v60_transport = v60.Controller(32, "diagonal" if variant == DIAGONAL else "input")
                    forward = v60.late_forward
                if static_late:
                    if tag.startswith("S4."):
                        block.pole_scan.transport_min_sigma = 0.010026
                    block.relational_readout = True
                    block.pass1_mode = "static"
                    block.pass2_mode = "torque_only" if variant == STATIC_TORQUE else "full"
                    block.obs_mode = "unified_rq" if variant == STATIC_UNIFIED else "relread"
                    block.late_first_axis = index % 2
                    block.memory_transport = (v63.TorqueController(32) if variant == STATIC_TORQUE
                                              else v60.Controller(32, "memory"))
                    forward = v63.late_forward
                if variant == MEMORY:
                    block.relational_readout = True
                    if tag.startswith("S4."):
                        forward = v60.late_forward
            block._forward_packed = MethodType(forward, block)
    return install_terminal(model, variant)


def install_terminal(model, variant):
    model.suite_variant = variant
    model.terminal_cayley_raw = nn.Parameter(torch.zeros_like(model.delta_re))
    model.terminal_log_scale_raw = nn.Parameter(torch.zeros_like(model.delta_re[0]))
    del model.delta_re, model.delta_im
    forward = adapted(terminal_forward, "mixing=(model.delta_re, model.delta_im)",
                      "mixing=scaled_mixing(model.terminal_cayley_raw, model.terminal_log_scale_raw)")
    forward.__globals__["scaled_mixing"] = scaled_mixing
    model.forward = MethodType(forward, model)
    return model
