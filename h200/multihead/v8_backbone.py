import os
"""Bind the scalar wavefront to every pinned Nano scan coordinate."""

from math import acos, expm1, log, pi
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI, pack_pauli_directions
from alphabet.product_scan_contracts import DEFAULT_EPSILON
from alphabet.product_scan_reference import static_variance_tables_reference
from alphabet.softball_lindblad_unified import block_coefficients, reference_readout
from alphabet.softball_ref3x3_fast import _grouped_paths, entries, normalize

from v8_wavefront import wavefront
from v8_fused import early_fused, late_fused
from va_v10_serial import early as serial_early, late as serial_late, fused_early as serial_early_collapse
from va_v10_normalized_serial import late_raw as serial_late_raw
from va_v10_quadrature import early_scan as linear_early, late_fused as linear_late, scan as linear_scan, serial as linear_serial

V10_VARIANTS = ("VA-V10-Quadrature",)
V12 = "VA-V12-Rank2-ResInit"
TRIG_RESINIT = "VA-V10-Trig-ResInit"
COHERENT_CARRY = "VA-V10.3-ResInit-CoherentCarry"
VARIANTS = ("V8.0-Static", "V8.1-BornWrite", "V8.2-Feedback", *V10_VARIANTS, V12, TRIG_RESINIT, COHERENT_CARRY)


class Controls(nn.Module):
    def __init__(self, heads, mode, *, linear=False, resolution=None, rank_two=False):
        super().__init__()
        self.mode = mode
        self.linear = linear
        self.b_max, self.d_max = (1.0, 0.5) if linear else (0.5, 0.25)
        if mode:
            self.b_raw = nn.Parameter(torch.zeros(heads))
            if mode == 2:
                self.d_raw = nn.Parameter(torch.zeros(heads))
            self.phi = nn.Parameter(torch.zeros(heads))
            if not linear:
                self.tau_raw = nn.Parameter(torch.full((heads,), log(expm1(0.75))))
            else:
                self.b_raw.data.fill_(log(1/2))
                self.d_raw.data.fill_(log(1/5))
                self.phi.data.copy_(torch.linspace(-.7,.7,heads))

        if resolution is not None:
            theta2 = acos(2 ** (-1 / resolution))
            self.b_raw.data.fill_(log((2 * theta2) / (pi - 2 * theta2)))
            self.d_raw.data.fill_(log(theta2 / (pi - theta2)))
        if rank_two:
            self.second_phi = nn.Parameter(self.phi.detach().clone() + .15)
            # A block-diagonal complex projection residual around the shared drive.
            scale = torch.linspace(-.02, .02, heads * 2)
            twist = torch.linspace(.01, .03, heads * 2)
            self.projection_residual = nn.Parameter(torch.stack((scale, twist)))

    def second_drive(self, drive):
        real, imag = drive.chunk(2, -1)
        scale, twist = self.projection_residual.to(drive.dtype).unbind(0)
        return torch.cat((real + scale * real - twist * imag,
                          imag + scale * imag + twist * real), -1)

    def forward(self, drive, poles, lanes, *, second=False):
        if self.mode == 0:
            return drive.new_zeros((poles.shape[0], 4))
        if self.linear:
            phase = self.second_phi if second else self.phi
            return torch.stack((torch.pi*self.b_raw.sigmoid(),torch.pi*self.d_raw.sigmoid(),
                                phase,torch.full_like(phase,.1)),-1).repeat_interleave(lanes,dim=0)
        b = self.b_max * self.b_raw.tanh()
        d = self.d_max * self.d_raw.tanh() if self.mode == 2 else torch.zeros_like(b)
        tau = 0.25 + F.softplus(self.tau_raw)
        return torch.stack((b, d, self.phi, tau), -1).repeat_interleave(lanes, dim=0)


def _pair(real, imag):
    return torch.stack((real.reshape(-1).float(), imag.reshape(-1).float()), -1)


def _mul(a, b):
    ar, ai = a.unbind(-1)
    br, bi = b.unbind(-1)
    return torch.stack((ar * br - ai * bi, ar * bi + ai * br), -1)


def _quadrants(x, y, gx, gy):
    conjugate = torch.stack((x.new_ones(()), x.new_full((), -1)))
    return torch.stack(tuple(torch.stack((x * sx, y * sy, _mul(gx * sx, gy * sy)), 1)
                             for sx, sy in ((1, 1), (conjugate, 1), (1, conjugate),
                                            (conjugate, conjugate))), 1)


def _zoh(z):
    # The pinned pole is exp(lambda*delta), with delta=1.
    real,imag=z.unbind(-1)
    lr=.5*torch.log(real.square()+imag.square()); li=torch.atan2(imag,real)
    den=lr.square()+li.square()
    small=den<1e-6
    safe=torch.where(small,torch.ones_like(den),den)
    quotient=torch.stack((((real-1)*lr+imag*li)/safe,(imag*lr-(real-1)*li)/safe),-1)
    l=torch.stack((lr,li),-1)
    polynomial=torch.stack((torch.ones_like(lr),torch.zeros_like(lr)),-1)+l/2+_mul(l,l)/6+_mul(_mul(l,l),l)/24
    return torch.where(small[...,None],polynomial,quotient)


def _axis_poles(x,y,gx,gy):
    conj=torch.stack((x.new_ones(()), x.new_full((), -1)))
    return torch.stack(tuple(torch.stack((x*sx,y*sy,gx*sx,gy*sy),1)
                             for sx,sy in ((1,1),(conj,1),(1,conj),(conj,conj))),1)


def _run_linear(drive,poles,controls,mode,crop):
    function = linear_scan if drive.is_cuda else linear_serial
    return function(drive,poles,controls,bool(mode),crop)


def _cpu_wavefront(drive, poles, controls, mode, crop, observe=None):
    u = torch.view_as_complex(drive.contiguous())
    alpha = torch.view_as_complex(poles.contiguous())
    b, d, phi, tau = controls.unbind(-1)
    n = u.shape[1]
    axis = torch.arange(n, device=u.device)
    zero = torch.zeros_like(u[:, 0])
    output = []
    for q in range(4):
        dims = tuple(dim for bit, dim in ((1, 2), (2, 1)) if q & bit)
        source = u.flip(dims)
        ax, ay, w = alpha[:, q].unbind(-1)
        rows = []
        prev, corner = zero, zero
        for k in range(2 * n - 1):
            col = k - axis
            live = (col >= 0) & (col < n)
            prev_top = torch.cat((zero[:, :1], prev[:, :-1]), 1)
            past_top = torch.cat((zero[:, :1], corner[:, :-1]), 1)
            p = ax * prev + ay * prev_top - ax * ay * past_top
            excitation = source[:, axis, col.clamp(0, n - 1)]
            if mode:
                m = p / (tau.square() + p.abs().square()).sqrt()
                v = torch.polar(torch.ones_like(phi), phi) * excitation / (1 + excitation.abs().square()).sqrt()
                overlap = (m * v.conj()).real
                write = excitation * (1 + b * overlap)
                if mode == 2:
                    write = write + d * overlap * tau * m
            else:
                write = excitation
            if observe is not None:
                memory = m if mode else torch.zeros_like(excitation)
                observe(q, live, memory, write - excitation)
            state = torch.where(live[None, :, None], p + w * write, zero)
            rows.append(state)
            corner, prev = prev, state
        plane = torch.stack(rows, 1)[:, axis[:, None] + axis[None, :], axis[:, None]]
        if crop:
            plane = plane[:, 1::2, 1::2]
        output.append(plane.flip(dims))
    return torch.view_as_real(torch.stack(output, -1))


def _run(u, poles, controls, mode, crop):
    if u.is_cuda:
        return wavefront(u, poles, controls, mode, crop, compressed=u.shape[1] >= 28)
    return _cpu_wavefront(u, poles, controls, mode, crop)


def _match_cpu(pinned, active, static):
    return pinned + (active - static)


def _early_states(drive, px, py, controller, coarse, normalize_gain, mode):
    u = torch.stack(drive.float().chunk(2, -1), -1)
    pack, run = (_axis_poles, _run_linear) if controller.linear else (_quadrants, _run)
    poles = pack(_pair(*px[:2]), _pair(*py[:2]), _pair(*px[2:]), _pair(*py[2:]))
    states = run(u, poles, controller(u, poles, 4), mode, coarse)
    return states, _early_inverse(drive, px, py, coarse, normalize_gain)


def _early_inverse(drive, px, py, coarse, normalize_gain):
    n = drive.shape[1]
    vx, vy = static_variance_tables_reference(px, py, n, n)
    variance = []
    for q in range(4):
        dir_x, dir_y = q & 1, q >> 1
        x, y = vx[dir_x], vy[dir_y]
        if normalize_gain == "global":
            x, y = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
        elif coarse:
            x, y = x[1 - dir_x::2], y[1 - dir_y::2]
        variance.append(y[:, None] * x[None])
    inverse = torch.rsqrt(torch.stack(variance, -1).clamp_min(DEFAULT_EPSILON))
    return inverse


def _early_fields(drive, px, py, controller, coarse, normalize_gain, mode):
    states, inverse = _early_states(drive, px, py, controller, coarse, normalize_gain, mode)
    real, imag = (states * inverse[..., None]).transpose(-3, -2).unbind(-1)
    real, imag = real.to(drive.dtype), imag.to(drive.dtype)
    return torch.cat((real, imag), -1) if coarse else pack_pauli_directions(real, imag)


from functools import cache


@cache
def _direction_order(device, coarse):
    with torch.inference_mode(False):
        return torch.tensor(tuple(range(4)) if coarse else SCAN_TO_PAULI, device=device)


def _early_weights(collapse, coarse):
    from alphabet.nambu_readout import coefficients

    order = list(range(4)) if coarse else list(SCAN_TO_PAULI)
    ar, ai, re, im = collapse.observable_parameters()
    if ar.is_cuda and not torch.compiler.is_compiling():
        order = _direction_order(ar.device, coarse)
    c, sr, si = coefficients(collapse.bogoliubov_re, collapse.bogoliubov_im)
    anchor = torch.stack((ar[order], ai[order]), -1).transpose(0, 1)
    anti = torch.stack((collapse.conj_anchor_re[order], collapse.conj_anchor_im[order]), -1).transpose(0, 1)
    vacuum = torch.stack((collapse.vacuum_re, collapse.vacuum_im), -1)
    squeeze = torch.stack((sr[order], si[order]), -1).transpose(0, 1)
    matrix = torch.stack((re[:, order][:, :, order], im[:, order][:, :, order]), -1)
    return torch.cat((anchor.flatten(1), anti.flatten(1), vacuum, squeeze.flatten(1),
                      matrix.flatten(1), c[order].T), -1)


def _early_scan(block, collapse, px, py, drive, *, coarse=False, gain_normalization, memory_policy):
    controller = block.v8_controls
    def pinned():
        return collapse.scan(px, py, drive, coarse=coarse, gain_normalization=gain_normalization,
                             memory_policy=memory_policy)
    def candidate(mode):
        fields = _early_fields(drive, px, py, controller, coarse, gain_normalization, mode)
        result = collapse(fields)
        return result if coarse else result.to(drive.dtype)
    if drive.is_cuda and controller.linear:
        u = torch.stack(tuple(t.permute(0,3,1,2) for t in drive.chunk(2,-1)),-1).contiguous()
        poles = _axis_poles(_pair(*px[:2]),_pair(*py[:2]),_pair(*px[2:]),_pair(*py[2:]))
        inverse = _early_inverse(drive,px,py,coarse,gain_normalization)
        extent=drive.shape[1]//2 if coarse else drive.shape[1]
        inverse = inverse.expand(extent,extent,-1,-1)
        if os.environ.get("VA_V10_FUSED_EARLY","1")=="1":
            return serial_early_collapse(drive,poles,controller(poles,poles,4),inverse,_early_weights(collapse,coarse),coarse,paired=os.environ.get("VA_V10_PAIRED_X","1")=="1").chunk(2,-1)
        fields = (serial_early(drive,poles,controller(poles,poles,4),inverse,coarse) if os.environ.get("VA_V10_SERIAL_EARLY","1")=="1" else linear_early(u,poles,controller(poles,poles,4),inverse,bool(controller.mode),coarse))
        result = collapse(fields)
        return (result if coarse else result.to(drive.dtype)).chunk(2,-1)
    if drive.is_cuda:
        u = torch.stack(drive.float().chunk(2, -1), -1)
        poles = _quadrants(_pair(*px[:2]), _pair(*py[:2]), _pair(*px[2:]), _pair(*py[2:]))
        inverse = _early_inverse(drive, px, py, coarse, gain_normalization)
        weights = _early_weights(collapse, coarse)
        result = early_fused(u, poles, controller(u, poles, 4), weights, inverse,
                             controller.mode, coarse, drive.dtype == torch.bfloat16)
        return (result if coarse else result.to(drive.dtype)).chunk(2, -1)
    if controller.linear:
        return candidate(controller.mode).chunk(2,-1)
    if not controller.mode:
        return pinned()
    if not torch.is_grad_enabled() and not torch.count_nonzero(controller.b_raw):
        if controller.mode == 1 or not torch.count_nonzero(controller.d_raw):
            return pinned()
    return _match_cpu(torch.cat(pinned(), -1), candidate(controller.mode), candidate(0)).chunk(2, -1)


def _transition_descriptor(block, px, py, drive):
    from alphabet.product_scan_pipeline import run_product_scan_pipeline_packed

    controller = block.v8_controls
    gain = block.product_gain_normalization

    def wavefront_descriptor(mode):
        states, inverse = _early_states(drive, px, py, controller, False, gain, mode)
        energy = states.to(drive.dtype).float().square().sum(-1) * inverse.square()
        return torch.log1p(energy.mean((1, 2))).transpose(-1, -2).flatten(1)

    if drive.is_cuda or controller.linear:
        return wavefront_descriptor(controller.mode)
    _, pinned = run_product_scan_pipeline_packed(
        px, py, drive, epilogue="coarse", gain_normalization=gain,
        memory_policy=block.scan_memory_policy, emit_descriptor=True,
    )
    if controller.mode == 0:
        return pinned
    return _match_cpu(pinned, wavefront_descriptor(controller.mode), wavefront_descriptor(0))


def _rank_two_readout(collapse, first, second):
    # The shared anchor and Hermitian forms are evaluated before ensemble averaging.
    return (collapse.collapse_grouped(first) + collapse.collapse_grouped(second)) * .5


def _grouped_late_reference(drive, poles, controls, promote):
    query = normalize(drive)
    source = torch.stack(entries(query), -1)
    states = linear_serial(source, poles, controls, True, False)
    plane = states.unflatten(-2, (2, 2)).permute(4, 6, 5, 0, 1, 2, 3)
    grouped = _grouped_paths(query, plane, drive.dtype, promote)
    ordered = grouped.reshape(32, 4, *drive.shape[:-1], 2, 4)[..., list(SCAN_TO_PAULI)]
    return ordered.permute(1, 2, 3, 4, 6, 5, 0).flatten(-2).contiguous()


def _late_rank_two(drive, poles, controller, collapse, promote):
    alternate = controller.second_drive(drive)
    controls0 = controller(drive, poles, 8)
    controls1 = controller(alternate, poles, 8, second=True)
    if drive.is_cuda:
        fields0 = serial_late_raw(drive, poles, controls0, promote, paired=True)
        fields1 = serial_late_raw(alternate, poles, controls1, promote, paired=True)
    else:
        fields0 = _grouped_late_reference(drive, poles, controls0, promote)
        fields1 = _grouped_late_reference(alternate, poles, controls1, promote)
    return _rank_two_readout(collapse, fields0, fields1)


def _late_fields(drive, axes, controller, mode, promote):
    query = normalize(drive)
    u = torch.stack(entries(query), -1)
    x, y = (axis[:, :8].reshape(-1, 2) for axis in axes)
    ones = torch.stack((torch.ones_like(x[:, 0]), torch.zeros_like(x[:, 0])), -1)
    pack, run = (_axis_poles, _run_linear) if controller.linear else (_quadrants, _run)
    poles = pack(x,y,_zoh(x),_zoh(y)) if controller.linear else pack(x,y,ones,ones)
    states = run(u, poles, controller(u, poles, 8), mode, False)
    # Convert physical (vertical, horizontal) slots to the archived readout ABI.
    plane = states.unflatten(-2, (2, 2)).permute(4, 6, 5, 0, 1, 2, 3)
    grouped = _grouped_paths(query, plane, drive.dtype, promote)
    return grouped.unflatten(-1, (2, 4))[..., list(SCAN_TO_PAULI)].permute(1, 3, 2, 0).flatten(-2).reshape(
        *drive.shape[:-1], 4, 256
    )


def _late_forward(block, source, previous=None, *, export=False):
    drive = block.write_adapter(source, block.reader(source))
    axes = block_coefficients(block.pole_scan, (*drive.shape[:-1], 256))
    controller = block.v8_controls
    promote = torch.is_autocast_enabled("cuda")
    collapse = block.path_collapse
    def candidate(mode):
        return _late_fields(drive, axes, controller, mode, promote)
    if hasattr(controller, "second_phi"):
        x, y = (axis[:, :8].reshape(-1, 2) for axis in axes)
        poles = _axis_poles(x, y, _zoh(x), _zoh(y))
        collapsed = _late_rank_two(drive, poles, controller, collapse, promote)
    elif drive.is_cuda and controller.linear:
        x,y = (axis[:,:8].reshape(-1,2) for axis in axes)
        poles = _axis_poles(x,y,_zoh(x),_zoh(y))
        if export or previous is not None:
            from va_coherent_carry import scan
            empty=drive.new_empty(0,dtype=torch.float32)
            w=block.coherent_carry.weights() if previous is not None else empty
            observed,carry,*_=scan(drive.contiguous(),poles,controller(drive,poles,8),
                                   previous if previous is not None else empty,w,promote,export)
        elif os.environ.get("VA_V10_FUSED_INPUT","1")=="1":
            observed = serial_late_raw(drive,poles,controller(drive,poles,8),promote,paired=os.environ.get("VA_V10_PAIRED_X","1")=="1")
        else:
            query = torch.stack(normalize(drive).chunk(2,-1),-1).unflatten(-2,(32,2))
            observed = (serial_late(query,poles,controller(query,poles,8),drive.dtype==torch.bfloat16,promote,paired=os.environ.get("VA_V10_PAIRED_X","1")=="1") if os.environ.get("VA_V10_SERIAL_LATE","1")=="1" else linear_late(query.permute(0,3,1,2,4,5).contiguous(),poles,controller(query,poles,8),bool(controller.mode),drive.dtype==torch.bfloat16,promote))
        collapsed = collapse.collapse_grouped(observed)
    elif drive.is_cuda:
        query = torch.stack(normalize(drive).chunk(2, -1), -1).unflatten(-2, (32, 2))
        x, y = (axis[:, :8].reshape(-1, 2) for axis in axes)
        ones = torch.stack((torch.ones_like(x[:, 0]), torch.zeros_like(x[:, 0])), -1)
        poles = _quadrants(x, y, ones, ones)
        observed = late_fused(query, poles, controller(query, poles, 8),
                              controller.mode, drive.dtype == torch.bfloat16, promote)
        collapsed = collapse.collapse_grouped(observed)
    elif controller.linear:
        collapsed = torch.cat(collapse(candidate(controller.mode)), -1)
    else:
        states = reference_readout(drive, *axes, promote=promote)
        active = controller.mode and (torch.is_grad_enabled() or torch.count_nonzero(controller.b_raw)
                                      or (controller.mode == 2 and torch.count_nonzero(controller.d_raw)))
        if active:
            states = _match_cpu(states, candidate(controller.mode), candidate(0))
        collapsed = torch.cat(collapse(states), -1)
    memory = block.memory_projection(collapsed.to(drive.dtype))
    result = block.post_fusion.forward_residual_packed(source, memory)
    return (result,carry) if export else result


def _coherent_apply_at(backbone,resolution,state):
    key=str(resolution)
    first=backbone.same_resolution_blocks[key]
    if resolution in (14,7) and not state.is_cuda:
        raise RuntimeError("The fused inter-block scan requires CUDA")
    if resolution not in (14,7):
        state=first(state)
        if key in backbone.extra_same_resolution_blocks:
            for block in backbone.extra_same_resolution_blocks[key]:
                state=block(state)
        return state
    remaining=backbone.extra_same_resolution_blocks[key]
    state,previous=_late_forward(first,state,export=True)
    for index,block in enumerate(remaining):
        if index+1 == len(remaining):
            state=_late_forward(block,state,previous)
        else:
            state,previous=_late_forward(block,state,previous,export=True)
    return state


def install(model, variant):
    import alphabet.complex_scan_stage as scan_stage
    import v3_even42
    from architecture import adapted, early_blocks, late_blocks

    # Dynamo guards the generated forward through the original module name.
    scan_stage._v8_early_scan = v3_even42._v8_early_scan = _early_scan
    scan_stage._v8_descriptor = _transition_descriptor
    rank_two = variant == V12
    resinit = rank_two or variant in (TRIG_RESINIT,COHERENT_CARRY)
    linear = resinit or variant in V10_VARIANTS
    mode = 2 if linear else VARIANTS.index(variant)
    extents = {"S1": 56, "stage1": 56, "S2": 28, "stage2": 28, "stage3": 14}
    for tag, block, transition, heads in early_blocks(model):
        block.v8_controls = Controls(heads, mode, linear=linear,
                                     resolution=extents[tag] if resinit else None)
        old = "collapse.scan(" if transition else "block.path_collapse.scan("
        module = "self, collapse" if transition else "block, block.path_collapse"
        # Adapt the pinned forward directly, because its generated wrapper has no
        # physical source file containing the inserted Polar call.
        original = scan_stage.ComplexScanStage._forward_packed if transition else v3_even42._early_forward
        read = ("drive = self.pole_input_projection(source)" if transition else "drive = block.reader(source)")
        write = "self" if transition else "block"
        edits = [(read, f"{read}\n    drive = {write}.write_adapter(source, drive)")]
        if transition:
            edits.extend((
                ('if getattr(collapse, "fuse_scan", False) and not emit_descriptor:',
                 'if getattr(collapse, "fuse_scan", False):'),
                ("memory = torch.cat((real, imag), -1)\n        descriptor = pole_x[0].new_empty((0,))",
                 "memory = torch.cat((real, imag), -1)\n        "
                 "descriptor = _v8_descriptor(self, pole_x, pole_y, drive) if emit_descriptor "
                 "else pole_x[0].new_empty((0,))"),
            ))
        forward = adapted(original, old, f"_v8_early_scan({module}, ", *edits)
        forward.__globals__["_v8_early_scan"] = _early_scan
        forward.__globals__["_v8_descriptor"] = _transition_descriptor
        block._forward_packed = MethodType(forward, block)
    for tag, block in late_blocks(model):
        extent = (7 if tag.startswith("S4.") else 14) if resinit else None
        block.v8_controls = Controls(32, mode, linear=linear, resolution=extent, rank_two=rank_two)
        if resinit:
            collapse = block.path_collapse
            if collapse.use_bdg or collapse.unified_5x5:
                raise RuntimeError("Polynomial observation requires the anchored four-state form")
            collapse.norm_mode = "polynomial"
            collapse.pass10_native_output = variant in (TRIG_RESINIT,COHERENT_CARRY)
        if variant == COHERENT_CARRY:
            from va_coherent_carry import CoherentCarry
            if tag not in ("S3.1","S4.1"):
                block.coherent_carry = CoherentCarry(64)
        block._forward_packed = MethodType(_late_forward, block)
    if variant == COHERENT_CARRY:
        model.backbone._packed_apply_at = MethodType(_coherent_apply_at,model.backbone)
    if variant in (TRIG_RESINIT,COHERENT_CARRY):
        from alphabet.memory_backbone import SwiGLU
        for layer in model.modules():
            if isinstance(layer,SwiGLU):
                layer.use_fused_residual = os.environ.get("VA_V103_RESIDUAL","1")=="1"
    model.suite_variant = variant
    return model
