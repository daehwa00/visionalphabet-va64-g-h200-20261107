"""Inspect V8 writes on the same 128 clean examples used by the CPU spectral audit."""

import torch

from alphabet.softball_lindblad_unified import block_coefficients
from alphabet.softball_ref3x3_fast import entries, normalize
from architecture import early_blocks, late_blocks
from pico_golden import raw_evaluation as golden
from v8_backbone import _cpu_wavefront, _pair, _quadrants

import evaluation


class WriteStatistics:
    def __init__(self, poles):
        # Rank lanes within each quadrant by the geometric mean of X/Y pole moduli.
        # The upper half has longer retention. Stable ordering resolves ties.
        retention = torch.view_as_complex(poles.contiguous())[..., :2].abs().prod(-1).sqrt()
        order = retention.argsort(dim=0, stable=True)
        self.groups = order.tensor_split(2, dim=0)
        self.total = torch.zeros(6, dtype=torch.float64)

    def observe(self, quadrant, live, memory, feedback):
        memory, feedback = memory[:, live], feedback[:, live]
        interference = 2 * (memory.conj() * feedback).real
        self.total[0] += interference.clamp_min(0).double().sum()
        self.total[1] += (-interference).clamp_min(0).double().sum()
        for group, lanes in enumerate(self.groups):
            values = feedback.index_select(-1, lanes[:, quadrant])
            self.total[2 + group] += values.abs().square().double().sum()
            self.total[4 + group] += values.numel()

    def metrics(self):
        constructive, destructive, short, long, short_count, long_count = self.total.tolist()
        total = constructive + destructive
        return dict(constructive_interference=constructive, destructive_interference=destructive,
                    constructive_fraction=constructive / total if total else 0.0,
                    destructive_fraction=destructive / total if total else 0.0,
                    short_range_feedback_rms=(short / short_count)**.5,
                    long_range_feedback_rms=(long / long_count)**.5)


def operands(block, drive, early, transition, heads):
    if early:
        scan = block if transition else block.pole_scan
        px, py = scan.pole_coefficients((*drive.shape[:-1], heads * 4))
        u = torch.stack(drive.float().chunk(2, -1), -1)
        return u, _quadrants(_pair(*px[:2]), _pair(*py[:2]), _pair(*px[2:]), _pair(*py[2:])), 4
    axes = block_coefficients(block.pole_scan, (*drive.shape[:-1], 256))
    x, y = (axis[:, :8].reshape(-1, 2) for axis in axes)
    ones = torch.stack((torch.ones_like(x[:, 0]), torch.zeros_like(x[:, 0])), -1)
    return torch.stack(entries(normalize(drive)), -1), _quadrants(x, y, ones, ones), 8


@torch.inference_mode()
def audit(model, dataset_root, check_stop):
    model.cpu().float().eval()
    rows, handles = {}, []

    def hook(tag, block, early, transition, heads):
        row = rows[tag] = {}
        controller = block.v8_controls
        collapse = getattr(block, "path_collapse", None)
        if collapse is not None and hasattr(collapse, "delta_re"):
            pole = torch.complex(collapse.delta_re, collapse.delta_im)
            condition = torch.linalg.cond(pole + torch.eye(pole.shape[-1]))
            row["w_pole_kappa"] = condition.max().item()
            row["w_pole_kappa_by_direction"] = condition.tolist()

        def measure(_module, _inputs, drive):
            u, poles, lanes = operands(block, drive, early, transition, heads)
            controls = controller(u, poles, lanes)
            if "statistics" not in row:
                row["statistics"] = WriteStatistics(poles)
                effective = controls[::lanes]
                if controller.mode == 0:
                    effective[:, 3] = 1.0
                for name, value in zip(("b_eff", "d_eff", "phi", "tau"), effective.T, strict=True):
                    row[name] = value.tolist()
                row.update(control_mode=controller.mode, b_max=controller.b_max, d_max=controller.d_max,
                           b_saturated_heads=int((effective[:, 0].abs() >= 0.95 * controller.b_max).sum()),
                           d_saturated_heads=int((effective[:, 1].abs() >= 0.95 * controller.d_max).sum()))
            _cpu_wavefront(u, poles, controls, controller.mode, False, observe=row["statistics"].observe)

        handles.append(block.write_adapter.register_forward_hook(measure))

    for tag, block, transition, heads in early_blocks(model):
        hook(tag, block, True, transition, heads)
    for tag, block in late_blocks(model):
        hook(tag, block, False, False, 32)
    try:
        summary = golden.spectral_audit(model, dataset_root, check_stop, matrices=evaluation.spectral_matrices)
    finally:
        for handle in handles:
            handle.remove()
    for row in rows.values():
        row.update(row.pop("statistics").metrics())
    return dict(**summary, blocks=rows)
