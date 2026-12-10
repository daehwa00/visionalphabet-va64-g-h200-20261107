"""Dense sequential oracles and cumulative transfer measurements."""

import math

import torch

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from lorentz import generators, packed_early, permute_entries, source_entries, zoh
from pure_relation import DIRECTIONS
from transport import unitary
from transport_audit import dense, dense_frame, hermitian_congruence, readout_error
from v60_transport import (
    allstage_fields, bounded_source, controls, horizontal_frame, input_frame, memory_frame, memory_paths,
)


def geometry(block, positive, direction, axes):
    features, unit_direction = bounded_source(positive, direction)
    if hasattr(block, "memory_transport"):
        h = horizontal_frame(block.transport, features, unit_direction, axes[0][0])
        return (dense_frame(h), None), None, features, unit_direction
    controller = block.v60_transport
    controls_by_axis = controller(features).unflatten(-1, (2, 2)).unbind(-2)
    basis = None
    frames = []
    for raw, axis in zip(controls_by_axis, axes, strict=True):
        if controller.kind == "diagonal":
            xi, phase, _ = controls(raw, axis[0])
            entry = torch.polar((.5 * xi).exp(), -.5 * phase)
            frames.append(torch.diag_embed(torch.stack((entry, entry.reciprocal()), -1)))
        else:
            frames.append(dense_frame(input_frame(raw, axis[0], unit_direction)))
    if controller.kind == "diagonal":
        basis = dense_frame(unitary(.5 * controller.axis.to(direction), global_phase=False, reverse=False))
    return tuple(frames), basis, features, unit_direction


def dense_scan(block, inputs, positive, direction, axes, *, early, coarse, physical=False, measure=True):
    frames, basis, features, unit_direction = geometry(block, positive, direction, axes)
    if basis is not None:
        inputs = basis.mH @ inputs @ basis
    rows = {}
    used_frames = {}

    def run(source, index, dim, reverse, branch=None):
        decay, frequency, delta, _ = axes[index]
        # Absorb scalar attenuation into the spinor diagonal and keep the carrier phase explicit.
        half_phase = .5 * delta
        angles = torch.stack((half_phase, -half_phase), -1)
        carrier = torch.polar(torch.ones_like(frequency[..., 0]), frequency[..., 0])
        diagonal = torch.polar((.5 * decay[..., :2]).exp(), angles)
        _, _, br, bi = zoh(decay, frequency)
        injection = dense(tuple(permute_entries(value, (0, 2, 3, 1)) for value in (br, bi)), 2)
        frame = frames[index]
        if frame is None:
            source_planes = source.real.flatten(-2), source.imag.flatten(-2)
            pair_frame, stats = memory_frame(block.memory_transport, source_planes, features, unit_direction, decay)
            frame = dense_frame(pair_frame)
            if branch is False and not reverse and measure:
                alignment, torque, effective = stats
                rows.update(alignment_mean=float(alignment.mean()), alignment_min=float(alignment.min()),
                            alignment_max=float(alignment.max()), alignment_rms=float(alignment.square().mean().sqrt()),
                            torque_norm_min=float(torque.norm(dim=-1).min()),
                            torque_norm_max=float(torque.norm(dim=-1).max()),
                            torque_norm_rms=float(torque.square().sum(-1).mean().sqrt()),
                            alignment_boost_product=float((alignment * effective).mean()),
                            alignment_boost_mean=float(effective.mean()),
                            alignment_boost_rms=float(effective.square().mean().sqrt()))
        if not reverse and branch is not True:
            used_frames[index] = frame
        if reverse:
            carrier, diagonal, injection, frame = carrier.conj(), diagonal.conj(), injection.conj(), frame.mH
        transfers = frame * diagonal.unsqueeze(-2)
        order = slice(None, None, -1 if reverse else 1)
        state = torch.zeros_like(source.select(dim, 0))
        total = torch.eye(2, dtype=state.dtype, device=state.device)
        output = []
        for write, transfer in zip(source.unbind(dim)[order], transfers.unbind(dim)[order], strict=True):
            filtered = hermitian_congruence(transfer, state) if physical else transfer @ state @ transfer.mH
            state = carrier[..., None, None] * filtered + injection * write
            output.append(state)
            if measure:
                total = transfer @ total
        if measure:
            norm = torch.linalg.svdvals(transfers)[..., 0]
            contraction = float(norm.square().max())
            growth = float((2 * torch.linalg.svdvals(total)[..., 0].log() / len(output)).max())
            determinant = float((torch.linalg.det(frame) - 1).abs().max())
            rows["contraction_max"] = max(rows.get("contraction_max", -math.inf), contraction)
            rows["lyapunov_growth_rate_max"] = max(rows.get("lyapunov_growth_rate_max", -math.inf), growth)
            rows["transport_group_error"] = max(rows.get("transport_group_error", 0.), determinant)
        return torch.stack(output[order], dim)

    horizontal = tuple(run(inputs, 0, 2, x) for x in (False, True))
    vertical = [run(horizontal[int(x)], 1, 1, y, x) for x, y in DIRECTIONS]
    if coarse:
        vertical = [state[:, int(not y)::2, int(not x)::2]
                    for state, (x, y) in zip(vertical, DIRECTIONS, strict=True)]
    state = torch.stack(vertical if early else [vertical[i] for i in SCAN_TO_PAULI], 3)
    if basis is not None:
        state = hermitian_congruence(basis, state) if physical else basis @ state @ basis.mH
    if measure:
        h, v = used_frames[0], used_frames[1]
        loop = torch.linalg.inv(v[:, 1:, :-1]) @ torch.linalg.inv(h[:, 1:, 1:]) @ v[:, 1:, 1:] @ h[:, :-1, 1:]
        eye = torch.eye(2, dtype=state.dtype, device=state.device)
        rows["wilson_curvature_rms"] = float((loop - eye).abs().square().sum((-2, -1)).mean().sqrt())
    return state, rows


def measure(block, drive, write, *, early=False, coarse=False, check_scan=False):
    scan = block if coarse else block.pole_scan
    gain, axis = (write, None) if early else write
    centered, (positive, _, _, direction), _ = source_entries(drive, gain, axis)
    order = [0, 2, 3, 1]
    inputs = dense(tuple(value[..., order] for value in centered), 2)
    free = generators(scan, early=early, full_carrier=early, carrier_free=True)
    eye = torch.eye(2, dtype=inputs.dtype, device=inputs.device)
    physical = inputs + .5 * eye
    state, rows = dense_scan(block, physical, positive, direction, free, early=early, coarse=coarse, physical=True)
    rows["physical_hermiticity_max"] = float((state - state.mH).abs().max())
    rows["physical_eigenvalue_min"] = float(torch.linalg.eigvalsh(state).min())
    axes = generators(scan, early=early, full_carrier=early)
    if hasattr(block, "memory_transport"):
        _, actual = dense_scan(block, inputs, positive, direction, axes, early=early, coarse=coarse)
        rows.update(actual)
    if check_scan:
        double_axes = tuple(tuple(value.double() for value in axis) for axis in free)
        reference, _ = dense_scan(block, physical.to(torch.complex128), positive.double(), direction.double(),
                                  double_axes, early=early, coarse=coarse, measure=False)
        rows["physical_oracle_relative_error"] = float(((state - reference).abs() / (1 + reference.abs())).max())
        expected, _ = dense_scan(block, inputs, positive, direction, axes, early=early, coarse=coarse, measure=False)
        if hasattr(block, "memory_transport"):
            actual = dense(memory_paths(block, centered, axes, positive, direction)[0], 2)
        else:
            actual = dense(tuple(v[..., order] for v in allstage_fields(
                block.v60_transport, centered, positive, direction, axes, early=early, coarse=coarse,
            )), 2)
        rows["scan_error"] = float((actual - expected).abs().max())
        if early:
            def coordinates(state):
                return packed_early(tuple(permute_entries(value.flatten(-2), (0, 3, 1, 2))
                                          for value in (state.real, state.imag)))
            rows["readout_error"] = float((coordinates(actual) - coordinates(expected)).abs().max())
        else:
            rows["readout_error"] = readout_error("sl2", actual, expected, inputs, drive, write)
    return rows
