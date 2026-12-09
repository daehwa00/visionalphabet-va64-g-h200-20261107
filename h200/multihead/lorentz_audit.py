"""Measure physical and centered carrier states on matched CPU inputs."""
import torch

from lorentz import generators, late_lanes, source_entries, states


def matrix_stats(fields, *, early):
    real, imag = fields
    a, b, cross = real[..., :3].unbind(-1)
    ia, ib, phase = imag[..., :3].unbind(-1)
    if early:
        reverse, reverse_phase = cross, -phase
    else:
        reverse, reverse_phase = real[..., 3], imag[..., 3]
    gap = ((a - b).square() + (cross + reverse).square() + (phase - reverse_phase).square()).sqrt()
    residual = 4 * (ia.square() + ib.square()) + 2 * ((cross - reverse).square() + (phase + reverse_phase).square())
    return float(residual.sqrt().max()), float((.5 * (a + b - gap)).min())


@torch.no_grad()
def statistics(scan, drive, write, *, early, coarse, relational):
    gain, axis = (write, None) if early else write
    centered, (a, h, x0, rotated), query = source_entries(drive, gain, axis)
    inputs = centered[0] + drive.new_tensor((.5, .5, 0, 0)), centered[1]
    physical = generators(scan, early=early, carrier_free=True)
    runtime = physical if early else generators(scan, early=False)
    opts = dict(coarse=coarse, early=early, scan=scan)
    projected, _ = states(inputs, physical, **opts)
    actual, _ = states(centered, runtime, **opts)
    runtime_positive, _ = states(inputs, runtime, **opts)
    herm, eig = matrix_stats(projected, early=early)
    centered_herm, centered_eig = matrix_stats(actual, early=early)
    actual_herm, actual_eig = matrix_stats(runtime_positive, early=early)
    length = h.norm(dim=-1)
    ratio = length / x0
    row = dict(a_pos_mean=float(a.mean()), h_norm_mean=float(length.mean()), x0_mean=float(x0.mean()),
               polarization_mean=float(ratio.mean()), purity_mean=float((.5 * (1 + ratio.square())).mean()),
               det4_mean=float((gain.square() * (a.square() + 1e-12)).mean()), g_w_mean=float(gain.mean()),
               rotation_displacement_mean=float((rotated - h).norm(dim=-1).mean()),
               physical_hermiticity_max=herm, physical_eigenvalue_min=eig,
               actual_hermiticity_max=actual_herm, actual_eigenvalue_min=actual_eig,
               centered_hermiticity_max=centered_herm, centered_eigenvalue_min=centered_eig)
    for suffix, (_, _, delta, gamma) in zip(("h", "v"), runtime, strict=True):
        row[f"abs_delta_theta_{suffix}_mean"] = float(delta.abs().mean())
        row[f"gamma_phi_{suffix}_mean"] = float(gamma.mean())
    if early:
        real, imag = actual
        power = torch.stack((real[..., 0], real[..., 1], real[..., 2], imag[..., 2]), -1).square()
    else:
        real, imag = late_lanes(actual, centered, query, relational)
        power = real.square() + imag.square()
    rms = power.flatten(0, -2).mean(0).sqrt()
    row.update({f"lane{index}_rms": value for index, value in enumerate(rms.tolist())})
    return row
