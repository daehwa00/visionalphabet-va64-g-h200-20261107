"""Single-track VA geometry and adapters."""

from __future__ import annotations
from functools import lru_cache
import inspect
from textwrap import dedent
from types import MethodType

import torch
from alphabet.va_v103_context import normalize_for_convolution
from torch import nn

from alphabet.memory_backbone import MemoryBackbone
from alphabet.terminal_coherent_g_fast import _forward as terminal_forward
from v3_even42 import build_v3_even42

from observables import ContextEncoder, identity_depthwise, zero_projection
from v8_backbone import install as install_wavefront


@lru_cache
def adapted(function, original, replacement, *additional):
    source = dedent(inspect.getsource(function))
    for old, new in ((original, replacement), *additional):
        if source.count(old) != 1:
            raise RuntimeError(
                f"Certified integration point changed in {function.__qualname__}"
            )
        source = source.replace(old, new)
    namespace = function.__globals__.copy()
    if function is MemoryBackbone.__init__:
        namespace["__class__"] = MemoryBackbone
        source = source.replace(
            "super().__init__()", "super(__class__, self).__init__()"
        )
    exec(compile(source, inspect.getfile(function), "exec"), namespace)
    return namespace[function.__name__]


from dataclasses import dataclass


@dataclass(frozen=True)
class Geometry:
    channels: tuple[int, ...]
    hidden: tuple[int, ...]
    depth: tuple[int, ...]  # input-indexed, excludes the terminal

    def __post_init__(self):
        if any(len(v) != 4 for v in (self.channels, self.hidden, self.depth)):
            raise ValueError("Four stages required")
        if (
            min(self.channels + self.hidden) <= 0
            or min(self.depth[:3]) < 2
            or self.depth[3] < 1
        ):
            raise ValueError("Each stage requires at least one same-resolution block")


DEFAULT = Geometry((64, 88, 104, 168), (112, 154, 182, 294), (2, 2, 8, 2))


def cayley_mixing(raw):
    # A real matrix stores the independent coordinates of one skew-Hermitian matrix.
    with torch.autocast(raw.device.type, enabled=False):
        raw = raw.float()
        lower = raw.tril(-1)
        upper = raw.triu(1)
        real = lower - lower.T
        imag = upper + upper.T + raw.diag().diag()
        skew = torch.cat(
            (torch.cat((real, -imag), -1), torch.cat((imag, real), -1)), -2
        )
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

    return (
        with_global_phase(diag_r, diag_i),
        with_global_phase(mix_r, mix_i),
        with_global_phase(-mix_r, mix_i),
        with_global_phase(diag_r, -diag_i),
    )


def stage_blocks(backbone, key):
    yield backbone.same_resolution_blocks[key]
    if key in backbone.extra_same_resolution_blocks:
        yield from backbone.extra_same_resolution_blocks[key]


def late_blocks(model):
    for stage, key in enumerate(("14", "7"), 3):
        for index, block in enumerate(stage_blocks(model.backbone, key), 1):
            yield f"S{stage}.{index}", block


def early_blocks(model):
    b = model.backbone
    result = []
    for stage, key, heads in ((1, "56", 8), (2, "28", 16)):
        for i, block in enumerate(stage_blocks(b, key), 1):
            result.append(
                (f"S{stage}" + (f".{i}" if i > 1 else ""), block, False, heads)
            )
        result.append((f"stage{stage}", getattr(b, f"stage{stage}"), True, heads))
    return (*result, ("stage3", b.stage3, True, 16))


def build_nano(classes, seed, geometry=DEFAULT):
    from alphabet.memory_backbone import SwiGLU

    torch.manual_seed(seed)
    depth = (*geometry.depth[:3], geometry.depth[3] + 1)
    model = build_v3_even42(
        classes,
        channels=geometry.channels,
        early_poles=(32, 64),
        depth=depth,
        direction_seed=seed,
    )
    b = model.backbone
    for i, key in enumerate(("56", "28", "14", "7")):
        blocks = list(stage_blocks(b, key))
        if i:
            blocks.append(getattr(b, f"stage{i}").augmented)
        for block in blocks:
            layer = block.post_fusion
            assert isinstance(layer, SwiGLU) and layer.width == geometry.channels[i]
            if layer.hidden != geometry.hidden[i]:
                block.post_fusion = SwiGLU(layer.width, geometry.hidden[i])
    assert sum(isinstance(x, SwiGLU) for x in b.modules()) == sum(geometry.depth)
    model.geometry = geometry
    return model


class WriteGate(nn.Module):
    def __init__(self, width, heads, modes):
        super().__init__()
        self.width, self.heads, self.modes = width, heads, modes
        self.dwconv = nn.Conv2d(width, width, 3, padding=1, groups=width, bias=False)
        self.projection = nn.Linear(width, heads)
        identity_depthwise(self.dwconv)
        zero_projection(self.projection)

    def gain(self, source):
        source = normalize_for_convolution(source, self.width)
        return self.gain_normalized(source)

    def gain_normalized(self, source):
        context = self.dwconv(source.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return 2 * self.projection(context).float().sigmoid()

    def forward(self, source, drive):
        amplitude = self.gain(source)
        return self.apply_gain(drive, amplitude)

    def apply_gain(self, drive, amplitude):
        parts = drive.unflatten(-1, (2, self.heads, self.modes))
        return (
            (parts * amplitude.unsqueeze(-2).unsqueeze(-1)).to(drive.dtype).flatten(-3)
        )


def polar_action(drive, frame, gain=None):
    (ar, ai), (br, bi), (cr, ci), (dr, di) = frame
    re, im = drive.float().unflatten(-1, (2, 32, -1, 2)).unbind(-4)
    ar, ai, br, bi, cr, ci, dr, di = (
        value.unsqueeze(-1) for value in (ar, ai, br, bi, cr, ci, dr, di)
    )
    ur, vr = re.unbind(-1)
    ui, vi = im.unbind(-1)
    real = (
        (ar * ur - ai * ui) + (br * vr - bi * vi),
        (cr * ur - ci * ui) + (dr * vr - di * vi),
    )
    imag = (
        (ar * ui + ai * ur) + (br * vi + bi * vr),
        (cr * ui + ci * ur) + (dr * vi + di * vr),
    )
    if gain is not None:
        amplitude = gain.unsqueeze(-1)
        real = tuple(value * amplitude for value in real)
        imag = tuple(value * amplitude for value in imag)
    return torch.stack((torch.stack(real, -1), torch.stack(imag, -1)), -4).flatten(-4)


class Polar(ContextEncoder):
    def __init__(self, width, bottleneck):
        if bottleneck not in (32, 64):
            raise ValueError("Expected Polar width 32 or 64")
        super().__init__(width, bottleneck, 160)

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
        if (
            drive.is_cuda
            and drive.dtype == torch.bfloat16
            and drive.shape[-1] == 128
            and drive.is_contiguous()
        ):
            from alphabet.va_v103_polar import polar_write

            return polar_write(drive, self.encode_native(source).contiguous())
        gain, frame = self.frame(source)
        if drive.is_cuda and getattr(self, "fuse_write_gain", True):
            return polar_action(drive, frame, gain).to(drive.dtype)
        return self._write(drive, gain, frame)


def scaled_mixing(raw, log_scale):
    with torch.autocast(raw.device.type, enabled=False):
        vr, vi = cayley_mixing(raw)
        scale = (1.5 * log_scale.float().tanh()).exp()
        return vr * scale + (scale - 1).diag(), vi * scale


def build_model(classes, geometry, polar_bottleneck):
    model = build_nano(classes, 501, geometry)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(501)
        for _, block, transition, heads in early_blocks(model):
            reader = block.pole_input_projection if transition else block.reader
            block.write_adapter = WriteGate(reader.input_channels, heads, 4)
        torch.manual_seed(501)
        for _, block in late_blocks(model):
            block.write_adapter = Polar(block.reader.input_channels, polar_bottleneck)
    model.terminal_cayley_raw = nn.Parameter(torch.zeros_like(model.delta_re))
    model.terminal_log_scale_raw = nn.Parameter(torch.zeros_like(model.delta_re[0]))
    del model.delta_re, model.delta_im
    forward = adapted(
        terminal_forward,
        "mixing=(model.delta_re, model.delta_im)",
        "mixing=scaled_mixing(model.terminal_cayley_raw, model.terminal_log_scale_raw)",
    )
    forward.__globals__["scaled_mixing"] = scaled_mixing
    model.forward = MethodType(forward, model)
    return install_wavefront(model)
