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
from alphabet.softball_lindblad_unified import _forward_packed as native_late_forward, install_unified_lindblad_
from alphabet.terminal_coherent_g_fast import _forward as terminal_forward
from v3_even42 import _early_forward, build_v3_even42

from alphabet.complex_layers import ComplexLinear, semi_orthogonal_complex_linear_
from interference import InterferenceLift
from observables import ContextEncoder

FREE = "V3.2-PhasorPolar-FreeG"
GAUGE = "V3.2-GaugePolar-FreeG"
SCALED = "V3.2-PhasorPolar-ScaledUG"
CCSP = "V3.2-CCSP-K8"
LIFT = "V3.2-PhasorPolar-InterfLift"
TRAIN_VARIANTS = (GAUGE, SCALED, LIFT)
VARIANTS = ("base", FREE, GAUGE, SCALED, CCSP, LIFT)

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


def phasor_action(drive, frame):
    c, s = frame
    re, im = drive.float().chunk(2, -1)
    return torch.cat((c * re - s * im, c * im + s * re), -1)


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


def adjoint(frame):
    a, b, c, d = frame
    return tuple((re, -im) for re, im in (a, c, b, d))


class Phasor(ContextEncoder):
    def __init__(self, width, modes):
        super().__init__(width, 32, 2 * modes)

    def frame(self, source):
        amplitude, phase = self.encode(source).unflatten(-1, (-1, 2)).unbind(-1)
        return 2 * amplitude.sigmoid(), (phase.cos(), phase.sin())

    @staticmethod
    def action(drive, frame, *, inverse=False):
        c, s = frame
        return phasor_action(drive, (c, -s if inverse else s)).to(drive.dtype)

    def gauged(self, source, drive):
        gain, frame = self.frame(source)
        return self._write(drive, gain, (frame[0], -frame[1])), frame

    @staticmethod
    def _write(drive, gain, frame):
        return (phasor_action(drive, frame) * torch.cat((gain, gain), -1)).to(drive.dtype)

    def forward(self, source, drive):
        return self._write(drive, *self.frame(source))


class Polar(ContextEncoder):
    def __init__(self, width):
        super().__init__(width, 32, 160)

    def frame(self, source):
        params = self.encode(source).unflatten(-1, (32, 5))
        return 2 * params[..., 0].sigmoid(), coefficients(params[..., 1:])

    @staticmethod
    def action(drive, frame):
        return polar_action(drive, frame).to(drive.dtype)

    def gauged(self, source, drive):
        gain, frame = self.frame(source)
        return self._write(drive, gain, adjoint(frame)), frame

    @staticmethod
    def _write(drive, gain, frame):
        pair_count = drive.shape[-1] // 128
        rotated = polar_action(drive, frame).unflatten(-1, (2, 32, pair_count, 2))
        return (rotated * gain[..., None, :, None, None]).flatten(-4).to(drive.dtype)

    def forward(self, source, drive):
        return self._write(drive, *self.frame(source))


def cayley_2x2(angles):
    center, diagonal, cross_re, cross_im = angles.unbind(-1)
    a, d = center + diagonal, center - diagonal
    denominator_re = 1 - a * d + cross_re.square() + cross_im.square()
    denominator_im = -(a + d)
    norm = denominator_re.square() + denominator_im.square()
    inv_re, inv_im = (2 * denominator_re) / norm, (-2 * denominator_im) / norm

    def multiply(re, im):
        return re * inv_re - im * inv_im, re * inv_im + im * inv_re

    ar, ai = multiply(1, -d)
    dr, di = multiply(1, -a)
    return (ar - 1, ai), multiply(-cross_im, cross_re), multiply(cross_im, cross_re), (dr - 1, di)


class CoherentSelfPolar(nn.Module):
    def __init__(self, modes, *, late):
        super().__init__()
        self.late = late
        self.units, features, outputs = (32, 4, 5) if late else (modes, 2, 2)
        self.context = ComplexLinear(modes, 8)
        semi_orthogonal_complex_linear_(self.context)
        self.self_weight = nn.Parameter(torch.zeros(self.units, outputs, features))
        self.context_weight = nn.Parameter(torch.zeros(self.units * outputs, 8))
        self.bias = nn.Parameter(torch.zeros(self.units, outputs))

    def forward(self, source, drive):
        with torch.autocast(drive.device.type, enabled=False):
            re, im = drive.float().chunk(2, -1)
            vr, vi = self.context(re, im)
            context = (vr.square() + vi.square()).log1p()
            energy = re.square() + im.square()
            if self.late:
                e0, e1 = energy.unflatten(-1, (32, 2)).unbind(-1)
                ur, vr = re.unflatten(-1, (32, 2)).unbind(-1)
                ui, vi = im.unflatten(-1, (32, 2)).unbind(-1)
                total = e0 + e1
                norm = 1 + total
                features = torch.stack((total.log1p(), (e0 - e1) / norm,
                                        2 * (ur * vr + ui * vi) / norm, 2 * (ui * vr - ur * vi) / norm), -1)
            else:
                features = torch.stack((energy.log1p(), energy / (1 + energy)), -1)
            local = (features.unsqueeze(-2) * self.self_weight).sum(-1)
            contextual = F.linear(context, self.context_weight).unflatten(-1, (self.units, -1))
            params = local + contextual + self.bias
            gain = 2 * params[..., 0].sigmoid()
            if self.late:
                return Polar._write(drive, gain, cayley_2x2(params[..., 1:]))
            phase = math.pi * params[..., 1].tanh()
            return Phasor._write(drive, gain, (phase.cos(), phase.sin()))


def scaled_mixing(raw, log_scale):
    with torch.autocast(raw.device.type, enabled=False):
        vr, vi = cayley_mixing(raw)
        scale = (1.5 * log_scale.float().tanh()).exp()
        return vr * scale + (scale - 1).diag(), vi * scale


@lru_cache
def adapter_forward(kind, gauge=False, lift=False):
    if kind == "transition":
        line = "drive = self.pole_input_projection(source)"
        return adapted(ComplexScanStage._forward_packed, line, line + "\n    drive = self.write_adapter(source, drive)")
    if kind == "early":
        fn = _early_forward
        boundary = "if block.memory_projection is not None:"
        after = "memory = block.write_adapter.action(memory, frame)\n    " + boundary
    else:
        fn = native_late_forward
        boundary = "memory = block.memory_projection(collapsed.to(drive.dtype))"
        after = "collapsed = block.write_adapter.action(collapsed, frame)\n    " + boundary
    line = "drive = block.reader(source)"
    write = "drive, frame = block.write_adapter.gauged(source, drive)" if gauge else "drive = block.write_adapter(source, drive)"
    substitutions = [(boundary, after)] if gauge else []
    if lift:
        substitutions.append((boundary, "collapsed = block.interference(block.pole_scan, drive, collapsed)\n    " + boundary))
    return adapted(fn, line, line + "\n    " + write, *substitutions)


def build_model(variant, classes=100):
    if variant not in VARIANTS:
        raise ValueError(variant)
    model = build_nano(classes, 501)
    if variant == "base":
        return model
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        for _, block, transition, heads in early_blocks(model):
            reader = block.pole_input_projection if transition else block.reader
            modes = heads * 4
            if not isinstance(reader, FactorizedMemoryReader) or reader.output_modes != modes:
                raise RuntimeError("Unexpected early reader")
            block.write_adapter = (CoherentSelfPolar(modes, late=False) if variant == CCSP
                                   else Phasor(reader.input_channels, modes))
            forward = adapter_forward("transition" if transition else "early", gauge=variant == GAUGE)
            block._forward_packed = MethodType(forward, block)
        torch.manual_seed(501)
        for _, block in late_blocks(model):
            reader = block.reader
            block.write_adapter = (CoherentSelfPolar(reader.output_modes, late=True) if variant == CCSP
                                   else Polar(reader.input_channels))
            forward = adapter_forward("late", gauge=variant == GAUGE, lift=variant == LIFT)
            if variant == LIFT:
                block.interference = InterferenceLift()
            block._forward_packed = MethodType(forward, block)
    if variant == SCALED:
        model.terminal_cayley_raw = nn.Parameter(torch.zeros_like(model.delta_re))
        model.terminal_log_scale_raw = nn.Parameter(torch.zeros(model.delta_re.shape[-1]))
        del model.delta_re, model.delta_im
        forward = adapted(terminal_forward, "mixing=(model.delta_re, model.delta_im)",
                          "mixing=scaled_mixing(model.terminal_cayley_raw, model.terminal_log_scale_raw)")
        forward.__globals__["scaled_mixing"] = scaled_mixing
        model.forward = MethodType(forward, model)
    return model
