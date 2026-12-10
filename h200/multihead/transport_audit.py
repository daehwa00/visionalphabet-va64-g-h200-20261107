"""Independent FP32 matrix audits for spatial transport."""

import torch

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from alphabet.softball_lindblad_unified import _rates, block_coefficients
from alphabet.softball_ref3x3_fast import normalize
from lorentz import generators, late_lanes, permute_entries, source_entries, zoh
from pure_relation import DIRECTIONS
from s4_runtime import bipolar_lanes, gibbs_entries, gibbs_lanes, lorentz_frames, unitary_frames
from transport import paths


def dense_frame(frame):
    return torch.stack(tuple(torch.complex(r, i) for r, i in frame), -1).unflatten(-1, (2, 2))


def pack(matrix):
    return matrix.real.flatten(-2), matrix.imag.flatten(-2)


def dense(planes, size):
    return torch.complex(*planes).unflatten(-1, (size, size))


def static_poles(scan, *, carrier_free):
    result = []
    for suffix, sigma, phase in zip(("h", "v"), scan._damping_fields(), scan._effective_phases(), strict=True):
        sigma = sigma.flatten().float()
        if hasattr(scan, "transport_min_sigma"):
            sigma = sigma.clamp_min(scan.transport_min_sigma)
        omega = phase.float().flatten()
        omega = torch.zeros_like(omega) if carrier_free else omega
        eta1, eta2, *_ = _rates(sigma, getattr(scan, f"eta_raw_{suffix}"), None, None)
        eta = torch.stack((eta1, eta2), -1)
        theta = getattr(scan, f"theta_{suffix}")
        base = torch.polar(torch.exp(-eta), theta)
        carrier = torch.polar(torch.exp(-sigma), omega)
        result.append((carrier, base))
    return tuple(result)


def embed(matrix):
    edge = torch.zeros_like(matrix[..., :1, :])
    top = torch.cat((torch.ones_like(edge[..., :1]), edge), -1)
    bottom = torch.cat((edge.transpose(-1, -2), matrix), -1)
    return torch.cat((top, bottom), -2)


def hermitian_congruence(transfer, state):
    """Propagate the real diagonal and one complex triangle in FP32."""
    diagonal = state.diagonal(dim1=-2, dim2=-1).real
    power = transfer.real.square() + transfer.imag.square()
    populations = (power * diagonal.unsqueeze(-2)).sum(-1)
    size = state.shape[-1]
    for i in range(size):
        for j in range(i + 1, size):
            populations = populations + 2 * (
                transfer[..., :, i] * state[..., i, j, None] * transfer[..., :, j].conj()
            ).real
    strict_upper = (transfer @ state @ transfer.mH).triu(diagonal=1)
    return strict_upper + strict_upper.mH + torch.diag_embed(populations).to(state.dtype)


def sequential(inputs, static, frames, weights=(None, None), *, physical=False):
    size = inputs.shape[-1]

    def sweep(drive, axis, dim, reverse):
        carrier, diagonal = static[axis]
        if reverse:
            carrier, diagonal = carrier.conj(), diagonal.conj()
        if size == 3:
            diagonal = torch.cat((torch.ones_like(diagonal[..., :1]), diagonal), -1)
        frame = dense_frame(frames[axis][reverse])
        frame = embed(frame) if size == 3 else frame
        transfers = frame * diagonal.unsqueeze(-2)
        injection = weights[axis]
        if injection is not None:
            drive = drive * (injection.conj() if reverse else injection)
        order = slice(None, None, -1 if reverse else 1)
        state = torch.zeros_like(drive.select(dim, 0))
        output = []
        for value, transfer in zip(drive.unbind(dim)[order], transfers.unbind(dim)[order], strict=True):
            if physical:
                state = carrier.real[..., None, None] * hermitian_congruence(transfer, state) + value
            else:
                state = carrier[..., None, None] * (transfer @ state @ transfer.mH) + value
            output.append(state)
        return torch.stack(output[order], dim)

    horizontal = [sweep(inputs, 0, 2, reverse) for reverse in (False, True)]
    vertical = [sweep(horizontal[x], 1, 1, y) for x, y in DIRECTIONS]
    return torch.stack(tuple(vertical[i] for i in SCAN_TO_PAULI), 3)


def readout_error(kind, production, sequential, inputs, drive, write):
    size = inputs.shape[-1]
    if size == 3:
        query = normalize(write)
        spinor = torch.complex(*query.unflatten(-1, (2, 32, 2)).unbind(-3))
        vector = torch.cat((torch.ones_like(spinor[..., :1]), spinor), -1) / (2.**.5)
        vector = vector.unsqueeze(3)
        gain = 2 * (sequential @ vector.unsqueeze(-1)).squeeze(-1)
        gain = gain - vector.abs().square().sum(-1, keepdim=True) * vector
        expected = torch.cat((gain, sequential[..., 1, 2, None]), -1)
        observed = bipolar_lanes(query, pack(production), drive.dtype, promote=False)
        expected = torch.cat(tuple(p.flatten(-2) for p in (expected.real, expected.imag)), -1)
        return float((observed - expected).abs().max())

    real, imag = drive.float().unflatten(-1, (2, 32, 2)).unbind(-3)
    spinor = torch.complex(real, imag)
    spinor = spinor * (1 + spinor.abs().square().sum(-1, keepdim=True)).rsqrt()
    gain = ((2 * sequential - inputs.unsqueeze(3)) @ spinor.unsqueeze(3).unsqueeze(-1)).squeeze(-1)
    a, b = sequential[..., 0, 0], sequential[..., 1, 1]
    expected = torch.cat(((.5 * (a+b)).unsqueeze(-1), gain, (.5 * (a-b)).unsqueeze(-1)), -1)
    if kind == "su2":
        observed = gibbs_lanes(pack(production), pack(inputs), drive)
    else:
        order = [0, 3, 1, 2]
        observed = late_lanes(tuple(p[..., order] for p in pack(production)),
                              tuple(p[..., order] for p in pack(inputs)), (real, imag), True)
    return float((torch.complex(*observed) - expected).abs().max())


def stage_inputs(block, drive, write, *, carrier_free, centered):
    scan = block.pole_scan
    kind = block.transport.kind
    weights = (None, None)
    if kind == "sl2":
        fields, (positive, _, _, direction), _ = source_entries(drive, *write)
        inputs = dense(tuple(permute_entries(value, (0, 2, 3, 1)) for value in fields), 2)
        if not centered:
            inputs = inputs + .5 * torch.eye(2, device=drive.device)
        axes = generators(scan, early=False, carrier_free=carrier_free)
        frames = lorentz_frames(block.transport, positive, direction, axes)
        weights = tuple(dense(tuple(v[:, [0, 2, 3, 1]] for v in zoh(decay, frequency)[2:]), 2)
                        for decay, frequency, *_ in axes)
    elif kind == "su2":
        inputs = dense(gibbs_entries(drive, block.beta_raw, *write, centered=centered), 2)
        frames = unitary_frames(block.transport, drive)
    else:
        coords = normalize(write).unflatten(-1, (2, 32, 2))
        spinor = torch.complex(*coords.unbind(-3))
        vector = torch.cat((torch.ones_like(spinor[..., :1]), spinor), -1)
        inputs = .5 * vector.unsqueeze(-1) * vector.conj().unsqueeze(-2)
        if centered:
            inputs = inputs.clone()
            inputs[..., 0, 0] = 0
        frames = unitary_frames(block.transport, write)
    return inputs, frames, weights


def measure(block, drive, write, *, check_scan=False):
    inputs, frames, weights = stage_inputs(block, drive, write, carrier_free=True, centered=False)
    static = static_poles(block.pole_scan, carrier_free=True)
    state = sequential(inputs, static, frames, weights, physical=True)
    h = dense_frame(frames[0][0])
    v = dense_frame(frames[1][0])
    inverse = torch.linalg.inv if block.transport.kind == "sl2" else lambda t: t.mH
    loop = inverse(v[:, 1:, :-1]) @ inverse(h[:, 1:, 1:]) @ v[:, 1:, 1:] @ h[:, :-1, 1:]
    eye = torch.eye(2, device=drive.device)
    coupling = []
    matrix_errors = []
    contraction_errors = []
    for axis, (carrier, diagonal) in enumerate(static):
        matrix = dense_frame(frames[axis][0])
        if block.transport.kind == "sl2":
            bound = torch.linalg.svdvals(matrix)[..., 0] * diagonal.abs().amax(-1) * carrier.abs().sqrt()
            matrix_errors.append((torch.linalg.det(matrix) - 1).abs().amax())
            coupling.append(bound.amax())
        else:
            matrix_errors.append((matrix.mH @ matrix - eye).abs().amax())
            contraction = carrier.abs().sqrt() * diagonal.abs().amax(-1)
            actual = torch.linalg.svdvals(matrix * diagonal.unsqueeze(-2))[..., 0] * carrier.abs().sqrt()
            contraction_errors.append((actual - contraction).abs().amax())
            coupling.append(actual.amax())
    row = dict(physical_hermiticity_max=float((state - state.mH).abs().amax()),
               physical_eigenvalue_min=float(torch.linalg.eigvalsh(state).amin()),
               contraction_max=float(torch.stack(coupling).amax()),
               transport_group_error=float(torch.stack(matrix_errors).amax()),
               wilson_curvature_rms=float((loop - eye).abs().square().sum((-2, -1)).mean().sqrt()))
    if contraction_errors:
        row["static_contraction_error"] = float(torch.stack(contraction_errors).amax())
    if check_scan:
        inputs, frames, weights = stage_inputs(block, drive, write, carrier_free=False, centered=True)
        static = static_poles(block.pole_scan, carrier_free=False)
        expected = sequential(inputs, static, frames, weights)
        if block.transport.kind == "sl2":
            axes = generators(block.pole_scan, early=False)
            poles = tuple(tuple(v[:, [0, 2, 3, 1]] for v in zoh(decay, frequency)[:2])
                          for decay, frequency, *_ in axes)
        else:
            slots = [3, 4, 6, 7] if block.transport.kind == "su2" else list(range(8))
            axes = block_coefficients(block.pole_scan, (*drive.shape[:-1], 256))
            poles = tuple(tuple(axis[:, slots].unbind(-1)) for axis in axes)
            if block.transport.kind == "u2":
                poles = tuple(tuple(torch.cat((torch.zeros_like(p[:, :1]), p), -1) for p in axis) for axis in poles)
        actual = dense(paths(pack(inputs), poles, frames, tuple(None if w is None else pack(w) for w in weights)),
                       inputs.shape[-1])
        row["scan_error"] = float((actual - expected).abs().amax())
        row["readout_error"] = readout_error(block.transport.kind, actual, expected, inputs, drive, write)
    return row


def gibbs_static(block, drive, write):
    inputs = dense(gibbs_entries(drive, block.beta_raw, *write, centered=False), 2)
    diag = torch.ones_like(inputs.real[..., 0, 0])
    zero = torch.zeros_like(diag)
    identity = ((diag, zero), (zero, zero), (zero, zero), (diag, zero))
    frames = ((identity, identity), (identity, identity))
    state = sequential(inputs, static_poles(block.pole_scan, carrier_free=True), frames, physical=True)
    return dict(physical_hermiticity_max=float((state - state.mH).abs().amax()),
                physical_eigenvalue_min=float(torch.linalg.eigvalsh(state).amin()))
