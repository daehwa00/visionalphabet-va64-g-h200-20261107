"""Matched FP32 per-layer parameter and activation audit."""

import math

import torch
from torch.nn.functional import silu

from alphabet.lm.evolution import quadrature_coupling


def span(values):
    f = values.detach().float()
    return dict(minimum=float(f.min()), mean=float(f.mean()), maximum=float(f.max()))


def nonfinite(values):
    return int(values.isnan().sum()), int(values.isinf().sum())


def layer_parameters(block):
    params = tuple(block.parameters())
    counts = [nonfinite(p) for p in params]
    return dict(parameters=sum(p.numel() for p in params),
                parameter_l2=math.sqrt(sum(float(p.detach().float().square().sum()) for p in params)),
                parameter_nan=sum(v[0] for v in counts), parameter_inf=sum(v[1] for v in counts))


def symmetric_matrix(entries):
    a, b, d = entries
    return torch.stack((a, b, b, d), dim=-1).unflatten(-1, (2, 2))


class RecurrentAudit:
    def __init__(self, block):
        device = block.evolution.phi.device
        poles = block.config.poles
        self.minimum = torch.full((3, poles), math.inf, device=device)
        self.maximum = torch.full((3, poles), -math.inf, device=device)
        self.moments = torch.zeros((3, poles), dtype=torch.float64, device=device)
        self.inverted = torch.zeros((2, poles), dtype=torch.int64, device=device)
        self.totals = torch.zeros(4, dtype=torch.float64, device=device)
        self.max_defect = torch.zeros((), device=device)
        self.samples = self.observations = 0
        self.invalid = torch.zeros(2, dtype=torch.int64, device=device)

    def add(self, block, inputs, states):
        evo = block.evolution
        source, _ = block._causal_context(inputs)
        write, delta, theta = block._project_evolution(source)
        base = block.W_u(source).unflatten(-1, (block.config.heads, block.config.complex_channels, 2))
        base = base.unsqueeze(3).expand_as(write)
        residual = write - base
        # The parallel and perpendicular eigenangles follow the radial weighting.
        radial = write.square().sum(-1)
        theta1, theta2 = theta.unbind(-1)
        parallel = torch.lerp(theta2.unsqueeze(-1), theta1.unsqueeze(-1), radial / (radial + .01))
        c, d = map(symmetric_matrix, quadrature_coupling(
            *write.unbind(-1), theta1.unsqueeze(-1), theta2.unsqueeze(-1), evo.phi.unsqueeze(-1)))
        defect = torch.linalg.matrix_norm(
            c @ c.mT + d @ d.mT - torch.eye(2, device=c.device), ord="fro")
        self.max_defect = torch.maximum(self.max_defect, defect.max())
        values = torch.stack((delta, theta1, theta2))
        dims = (1, 2, 3)
        self.minimum = torch.minimum(self.minimum, values.amin(dims))
        self.maximum = torch.maximum(self.maximum, values.amax(dims))
        self.moments += values.sum(dims, dtype=torch.float64)
        self.inverted[0] += (parallel.cos() < 0).sum((0, 1, 2, 4))
        self.inverted[1] += (theta2.cos() < 0).sum((0, 1, 2)) * write.shape[-2]
        self.samples += delta.numel() // delta.shape[-1]

        pole_major = states.transpose(-4, -3).flatten(-3, -2)
        lr, li, qr, qi = block.readout.pole_major_components(torch.cat(pole_major.unbind(-1), dim=-1))
        self.observations += lr.numel()
        self.totals += torch.stack((residual.square().sum(dtype=torch.float64),
                                    base.square().sum(dtype=torch.float64),
                                    (qr.square() + qi.square()).sum(dtype=torch.float64),
                                    (lr.square() + li.square()).sum(dtype=torch.float64)))
        for value in (write, values, defect, lr, li, qr, qi):
            self.invalid[0] += value.isnan().sum()
            self.invalid[1] += value.isinf().sum()

    def summarize(self, block):
        values = {}
        half_lives = math.log(2) / block.evolution.rates()
        minimum, means, maximum = (self.minimum.tolist(), (self.moments / self.samples).tolist(),
                                    self.maximum.tolist())
        inversion = (self.inverted / (self.samples * block.config.complex_channels)).tolist()
        for pole in range(block.config.poles):
            row = {name: dict(minimum=minimum[i][pole], mean=means[i][pole], maximum=maximum[i][pole])
                   for i, name in enumerate(("delta", "theta_1", "theta_2"))}
            row.update(cos_parallel_lt_zero_fraction=inversion[0][pole],
                       cos_perpendicular_lt_zero_fraction=inversion[1][pole],
                       half_life=span(half_lives[:, pole]))
            values[f"P{pole}"] = row
        residual, base, q, l = self.totals.tolist()
        skew = block.readout.channel_skew()
        cayley = skew + torch.eye(skew.shape[-1], device=skew.device)
        return dict(poles=values, modal_residual_ratio=math.sqrt(residual / max(base, 1e-30)),
                    max_cc_t_plus_dd_t_defect=float(self.max_defect),
                    q_rms=math.sqrt(q / self.observations), l_rms=math.sqrt(l / self.observations),
                    cayley_kappa=float(torch.linalg.cond(cayley).max()),
                    recurrent_nan=int(self.invalid[0]), recurrent_inf=int(self.invalid[1]))


@torch.inference_mode()
def audit(model, name, batches, report):
    native = name=="alphabet_lm"
    rows, handles, saved, controls = [], [], {}, []
    model.eval()

    def gate_hook(index, alive, value):
        gate = silu(value if native else value.chunk(2, dim=-1)[0])
        alive[index] |= gate.flatten(0,-2).ne(0).any(0)
        nan, inf = nonfinite(gate)
        rows[index]["activation_nan"] += nan
        rows[index]["activation_inf"] += inf

    def output_hook(index, block, inputs, output):
        value = output if native else output[0]
        row = rows[index]
        nan, inf = nonfinite(value)
        row["activation_nan"] += nan
        row["activation_inf"] += inf
        row["max_abs_output"] = max(row["max_abs_output"], float(value.abs().max()))
        if native:
            state = saved.pop(index)
            nan, inf = nonfinite(state)
            row["activation_nan"] += nan
            row["activation_inf"] += inf
            controls[index].add(block, inputs[0], state)

    alive = []
    for i, block in enumerate(model.blocks):
        row = dict(layer=i+1, activation_nan=0, activation_inf=0, max_abs_output=0.0, **layer_parameters(block))
        if native:
            controls.append(RecurrentAudit(block))
            handles.append(block.readout.register_forward_pre_hook(
                lambda _m, inputs, idx=i: saved.__setitem__(idx, inputs[0])))
            gate, hidden = block.ffn.gate, block.ffn.gate.out_features
        else:
            gate, hidden = block.gate_up, block.gate_up.out_features//2
        alive.append(torch.zeros(hidden,dtype=torch.bool,device=next(block.parameters()).device))
        handles.append(gate.register_forward_hook(lambda _m,_x,y,idx=i: gate_hook(idx,alive,y)))
        handles.append(block.register_forward_hook(lambda m,x,y,idx=i: output_hook(idx,m,x,y)))
        rows.append(row)
    tokens = 0
    try:
        for batch in batches:
            logits = model(batch)
            value = logits if native else logits[0]
            if value.dtype != torch.float32 or not value.isfinite().all():
                raise FloatingPointError("Invalid FP32 audit output")
            tokens += batch.numel()
    finally:
        for handle in handles:
            handle.remove()
    for i, (row, active) in enumerate(zip(rows, alive, strict=True)):
        row.update(tokens=tokens, gates=active.numel(), dead_gates=int((~active).sum()))
        if native:
            row.update(controls[i].summarize(model.blocks[i]))
        if any(value for key, value in row.items() if key.endswith(("_nan", "_inf"))):
            raise FloatingPointError(f"Invalid audit layer {row['layer']}")
        report("deep_audit_layer",row)
    return rows
