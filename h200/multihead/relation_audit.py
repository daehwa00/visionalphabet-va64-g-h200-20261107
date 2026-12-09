"""CPU FP32 measurements of the states and directional readout contributions."""

import torch

from alphabet.softball_lindblad_unified import _rates, _sweep, block_coefficients
from alphabet.softball_ref3x3_fast import _grouped_paths, entries, normalize
from pure_relation import (
    DENSITY, fast_states, reference_states, relation, relation_axes, split_query,
)


def density_stats(real, imag):
    a, b, c, d = real.unbind(-1)
    ia, ib, ic, id_ = imag.unbind(-1)
    # Self-adjoint part gives a stable closed-form eigenvalue without a batched solver.
    gap = (a - d).square() + (b + c).square() + (ib - ic).square()
    minimum = .5 * (a + d - gap.sqrt())
    off = (b - c).square() + (ib + ic).square()
    hermiticity = (4 * (ia.square() + id_.square()) + 2 * off).sqrt()
    return dict(hermiticity_max=float(hermiticity.max()), eigenvalue_min=float(minimum.min()),
                diagonal_imag_max=float(torch.maximum(ia.abs(), id_.abs()).max()))


def carrier_statistics(scan, drive):
    query = normalize(drive)
    inputs = tuple(x.unflatten(-1, (32, 8)) for x in entries(query))
    axes = block_coefficients(scan, drive.shape, decouple_carrier=True)
    jump = hasattr(scan, "jump_raw_h")
    horizontal = [_sweep(inputs, axes[0], 2, x, jump) for x in (False, True)]
    vertical = [[_sweep(h, axes[1], 1, y, jump) for h in horizontal] for y in (False, True)]
    errors = [density_stats(r[..., list(DENSITY)], i[..., list(DENSITY)])
              for r, i in (*horizontal, *vertical[0], *vertical[1])]
    states = torch.stack(tuple(torch.stack(tuple(torch.stack(tuple(
        state[plane].flatten(-2) for state in row)) for plane in (0, 1))) for row in vertical))
    density_mask = drive.new_tensor((0, 0, 0, 1, 1, 0, 1, 1)).repeat(32)
    local = _grouped_paths(query, torch.zeros_like(states), drive.dtype)
    full = _grouped_paths(query, states, drive.dtype)
    density = _grouped_paths(query, states * density_mask, drive.dtype) - local
    linear = _grouped_paths(query, states * (1 - density_mask), drive.dtype) - local
    cross = 2 * (density * linear).mean()
    error = (full - local - density - linear).abs().max()
    return dict(
        hermiticity_max=max(row["hermiticity_max"] for row in errors),
        diagonal_imag_max=max(row["diagonal_imag_max"] for row in errors),
        eigenvalue_min=min(row["eigenvalue_min"] for row in errors),
        linear_rms=float((2 * linear.square().mean()).sqrt()),
        density_rms=float((2 * density.square().mean()).sqrt()),
        cross_interference=float(2 * cross),
        cross_decomposition_error=float(error),
    )


def pure_statistics(scan, drive, *, early, coarse):
    inputs = relation(split_query(drive))
    axes = relation_axes(scan, drive.shape, early=early)
    if not early and hasattr(scan, "jump_raw_h"):
        (real, imag), _ = reference_states(inputs, axes, jump=True)
    else:
        (real, imag), _ = fast_states(inputs, axes, coarse=coarse)
    power = real.square() + imag.square()
    pop11, off12, _, pop22 = power.sqrt().unbind(-1)
    ratio = off12 / (pop11 * pop22 + 1e-12).sqrt()
    return dict(coherence_mean=float(ratio.mean()), coherence_max=float(ratio.max()))


def rate_statistics(scan, *, early):
    stats = {}
    for sigma, suffix in zip(scan._damping_fields(), ("h", "v"), strict=True):
        sigma = sigma.flatten()
        if early:
            sigma = sigma.unflatten(-1, (-1, 2)).mean(-1)
            delta = getattr(scan, f"pair_delta_theta_{suffix}")
            eta_raw = getattr(scan, f"pair_eta_raw_{suffix}")
            d = getattr(scan, f"pair_dephase_raw_{suffix}")
            d = torch.stack((d, torch.zeros_like(d)), -1)
            jump = None
        else:
            t1, t2 = getattr(scan, f"theta_{suffix}").unbind(-1)
            delta = t1 - t2
            eta_raw = getattr(scan, f"eta_raw_{suffix}")
            d = getattr(scan, f"dephase_raw_{suffix}", None)
            jump = getattr(scan, f"jump_raw_{suffix}", None)
        a, b, _, d1, d2 = _rates(sigma, eta_raw, d, jump)
        for name, values in (("delta_theta", delta), ("eta", torch.cat((a, b))),
                             ("dephase", .5 * sigma * (d1 - d2).square())):
            stats[f"{name}_{suffix}"] = torch.quantile(values, values.new_tensor((0., .5, 1.))).tolist()
        stats[f"d_{suffix}"] = torch.quantile(torch.cat((d1, d2)), sigma.new_tensor((0., .5, 1.))).tolist()
    return stats
