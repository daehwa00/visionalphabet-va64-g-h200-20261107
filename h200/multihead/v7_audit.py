"""Matched clean CPU audit for the controller-free scan."""

import torch
from torch.utils.data import DataLoader, Subset

from pico_golden import raw_evaluation as golden
import v7_transport as v7
from v63_tile import as_complex


def wilson(frame):
    # Relative transport around a cell using the local X/Y edge frame.
    top_left = frame[:, :, :-1, :-1]
    top_right = frame[:, :, :-1, 1:]
    bottom_left = frame[:, :, 1:, :-1]
    wilson_loop = torch.linalg.solve(top_left, torch.linalg.solve(bottom_left, top_right @ top_left))
    eye = torch.eye(2, dtype=frame.dtype)
    return torch.linalg.matrix_norm(wilson_loop - eye)


@torch.inference_mode()
def audit(model, dataset_root, check_stop):
    model.cpu().float().eval()
    dataset = golden.clean_dataset(dataset_root, "val")
    indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(501))[:128]
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=4, num_workers=0)
    return inspect_batches(model, (image for image, _ in loader), check_stop)


@torch.inference_mode()
def inspect_batches(model, batches, check_stop):
    rows = {}
    taps = []
    samples = 0

    def attach(label, block, coarse):
        carrier = v7.scan_axes(block, coarse)
        cap = v7.contraction_cap(carrier)
        mu = cap * block.mu_raw.tanh()
        bound = max(float((a[0].amax(-1) + mu.abs()).exp().max()) for a in carrier)
        reader = block.pole_input_projection if coarse else block.reader
        reader_rows = reader._normalized_kernel().flatten(1)
        singular = torch.linalg.svdvals(reader_rows.double())
        row = dict(heads=mu.numel(), mu_eff=mu.tolist(), lam=block.lam.tolist(), contraction_bound=bound,
                   w_pole_kappa=float(singular[0] / singular[-1]))
        rows[label] = row
        sums = row["sums"] = dict(dot=0., cross=0., plaquette=0., anti=0., state=0., count=0, cells=0,
                                  max_contraction=0., max_plaquette=0.)

        def hook(_module, args, drive):
            raw = block.write_adapter.encode(args[0]).unflatten(-1, (block.mu_raw.numel(), 4))
            operands, direction = v7.geometry(block, drive, raw, carrier)
            u, q, frames, coeff = operands
            direction = direction.movedim(3, 1)
            first = v7.native.reference(u, q, frames, coeff, block.unified_query, coarse, audit=True)
            for state in first:
                anti = (state - state.mH) * .5
                hermitian = (state + state.mH) * .5
                a = hermitian[..., 0, 1]
                s = torch.stack((2 * a.real, -2 * a.imag,
                                 (hermitian[..., 0, 0] - hermitian[..., 1, 1]).real), -1)
                sums["dot"] += (direction * s).sum(-1).double().sum().item()
                sums["cross"] += torch.linalg.cross(direction, s, dim=-1).norm(dim=-1).double().sum().item()
                sums["anti"] += anti.abs().square().double().sum().item()
                sums["state"] += state.abs().square().double().sum().item()
                sums["count"] += s.numel() // 3
            frame = as_complex(frames)
            cells = wilson(frame)
            sums["cells"] += cells.numel()
            sums["plaquette"] += cells.double().sum().item()
            sums["max_plaquette"] = max(sums["max_plaquette"], float(cells.max()))
            radius = direction.norm(dim=-1)
            local = (radius * mu[None, :, None, None].abs()).exp()
            pole_max = max(torch.view_as_complex(coeff[:, axis, 0]).abs().amax(-1).view(1, -1, 1, 1)
                           .mul(local).amax().item() for axis in (0, 1))
            sums["max_contraction"] = max(sums["max_contraction"], pole_max)

        taps.append(reader.register_forward_hook(hook))

    try:
        for label, block, coarse, _ in v7.blocks(model):
            attach(label, block, coarse)
        for index, images in enumerate(batches):
            if index % 8 == 0:
                check_stop()
            output = model(images.contiguous(memory_format=torch.channels_last))[0]
            if not torch.isfinite(output).all():
                raise FloatingPointError("Nonfinite CPU audit logits")
            samples += len(images)
    finally:
        for tap in taps:
            tap.remove()
    for row in rows.values():
        s = row.pop("sums")
        row.update(u_dot_s_mean=s["dot"]/s["count"], u_cross_s_norm_mean=s["cross"]/s["count"],
                   wilson_curvature_mean=s["plaquette"]/s["cells"], wilson_curvature_max=s["max_plaquette"],
                   pass1_anti_hermitian_ratio=(s["anti"]/s["state"])**.5,
                   contraction_max=s["max_contraction"])
    return dict(samples=samples, blocks=rows)
