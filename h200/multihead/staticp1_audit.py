"""Measure the fixed first pass and memory-conditioned second pass on CPU."""
from collections import defaultdict
import math
from unittest.mock import patch

import torch

from architecture import late_blocks
from lorentz import generators
from v63_tile import STATIC_TORQUE, as_complex, pauli
import v63_transport


def measure(args, mode, axis, row):
    write, _, frames, _, packed, features, memory = args
    if frames.numel():
        raise RuntimeError("Static Pass 1 must have no transport frames")
    write = as_complex(write)
    pole, weight = as_complex(packed).unbind(2)
    p, w = (value[:, axis, None] for value in (pole, weight))
    dim = 3 if axis == 0 else 2
    sequence = write.unbind(dim)
    eye = torch.eye(2, dtype=write.dtype)
    row["sites"] += math.prod(write.shape[:-2]) * 2
    for reverse in (False, True):
        state = torch.zeros_like(sequence[0])
        pp, ww = (p.conj(), w.conj()) if reverse else (p, w)
        states = []
        for sample in sequence[::-1] if reverse else sequence:
            state = pp * state + ww * sample
            states.append(state)
        first = torch.stack(states[::-1] if reverse else states, dim)
        row["anti_energy"] += float((.5 * (first - first.mH)).abs().square().sum(dtype=torch.float64))
        row["state_energy"] += float(first.abs().square().sum(dtype=torch.float64))
        a, b = first[..., 0, 1], first[..., 1, 0]
        d0, d1 = first[..., 0, 0].real, first[..., 1, 1].real
        radius = torch.stack((a.real + b.real, b.imag - a.imag, d0 - d1), -1)
        normalized = radius * torch.rsqrt(1 + radius.square().sum(-1, keepdim=True))
        h = features[..., 1:]
        torque = torch.linalg.cross(h, normalized, dim=-1)
        trace = d0 + d1
        inputs = torch.cat((features, (h * normalized).sum(-1, keepdim=True),
                            (trace * torch.rsqrt(1 + trace.square())).unsqueeze(-1)), -1)
        weights = memory[:, None, None, :21].unflatten(-1, (3, 7))
        raw = (inputs.unsqueeze(-2) * weights[..., :6]).sum(-1) + weights[..., 6]
        boost, rotation, precession = raw.unbind(-1)
        if mode == STATIC_TORQUE:
            boost, rotation = torch.zeros_like(boost), torch.zeros_like(rotation)
            precession = memory[:, None, None, 20].expand_as(precession)
        boost = memory[:, None, None, 21] * boost.tanh()
        rotation = math.pi * (rotation / math.pi).tanh()
        precession = math.pi * (precession / math.pi).tanh()
        spin = precession.unsqueeze(-1) * torque
        generator = pauli(.5 * boost.unsqueeze(-1) * h) - .5j * pauli(rotation.unsqueeze(-1) * h + spin)
        for name, magnitude in (("boost", boost.abs()), ("rotation", rotation.abs()),
                                ("precession", precession.abs()), ("torque_generator", spin.norm(dim=-1)),
                                ("generator", generator.abs().square().sum((-2, -1)).sqrt())):
            row[name + "_energy"] += float(magnitude.square().sum(dtype=torch.float64))
            row[name + "_max"] = max(row[name + "_max"], float(magnitude.max()))
        frame = torch.linalg.matrix_exp(generator)
        row["transport_determinant_error"] = max(
            row["transport_determinant_error"], float((torch.linalg.det(frame) - 1).abs().max()),
        )
        cap = pole[:, 1 - axis].abs().amax((-2, -1))[:, None, None]
        bound = torch.linalg.svdvals(frame)[..., 0].square() * cap
        row["pass2_contraction_max"] = max(row["pass2_contraction_max"], float(bound.max()))
        # The fixed first axis has identity frames, leaving adjacent second-axis links in the loop.
        if axis == 0:
            left, right = frame[:, :, :-1, :-1], frame[:, :, :-1, 1:]
        else:
            left, right = frame[:, :, :-1, :-1], frame[:, :, 1:, :-1]
        loop = torch.linalg.solve(left, right) - eye
        row["plaquette_energy"] += float(loop.abs().square().sum(dtype=torch.float64))
        row["plaquettes"] += loop.numel() // 4


def audit(model, run):
    blocks = {id(block): tag for tag, block in late_blocks(model)}
    totals = {tag: defaultdict(float, carrier_abs_min=math.inf) for tag in blocks.values()}
    inputs = v63_transport.inputs

    def observe(block, *values):
        args, mode, axis = inputs(block, *values)
        row = totals[blocks[id(block)]]
        geometry = generators(block.pole_scan, early=False)
        row["dephase_max"] = max(row["dephase_max"], *(float(g[3].abs().max()) for g in geometry))
        row["carrier_abs_min"] = min(row["carrier_abs_min"], *(float(g[1][..., 0].abs().min()) for g in geometry))
        measure(args, mode, axis, row)
        return args, mode, axis

    with torch.inference_mode(), patch.object(v63_transport, "inputs", observe):
        result = run()
    rows = {}
    for tag, row in totals.items():
        stats = {key: value for key, value in row.items() if key.endswith(("_max", "_min", "_error"))}
        stats.update(pass1_anti_hermitian_ratio=math.sqrt(row["anti_energy"] / row["state_energy"]),
                     wilson_plaquette_rms=math.sqrt(row["plaquette_energy"] / row["plaquettes"]))
        for key in ("boost", "rotation", "precession", "torque_generator", "generator"):
            stats[key + "_rms"] = math.sqrt(row[key + "_energy"] / row["sites"])
        rows[tag] = stats
    result["blocks"] = rows
    result["adapter_nonfinite"] = sum(not math.isfinite(value) for row in rows.values() for value in row.values())
    return result
