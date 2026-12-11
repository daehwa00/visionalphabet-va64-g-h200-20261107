"""FP32 per-layer parameter, recurrent control, and activation audit."""

import math

import torch
from torch.nn.functional import silu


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


class RecurrentAudit:
    def __init__(self, block):
        evo = block.evolution
        device = evo.phi.device
        self.poles = evo.phi.shape[-1]
        self.beta_moments = torch.zeros((5, self.poles), dtype=torch.float64, device=device)
        self.moments = torch.zeros(5, dtype=torch.float64, device=device)
        self.extrema = torch.tensor([math.inf, -math.inf, 0., 0.], device=device)
        self.beta_count = self.channel_count = self.delta_count = self.readout_count = 0

    def add(self, block, inputs, states):
        evo = block.evolution
        source, _ = block._causal_context(inputs)
        write, delta, beta = block._project_evolution(source)

        f00, f01, f11 = evo.erase_matrix(write, beta)
        # The affected eigenvalue is 1 - beta * ||u||² / (1 + ||u||²).
        power = write.square().sum(-1)
        r_eff = 1 - beta.unsqueeze(-1) * (power / (1 + power)).unsqueeze(-2)
        f_norm = torch.maximum(torch.ones_like(r_eff), r_eff.abs())
        matrix, _ = evo(write, delta, beta)
        a, b, c, d = matrix.flatten(-2).unbind(-1)
        m_norm = (torch.hypot(a + d, b - c) + torch.hypot(a - d, b + c)) * .5
        decay = (-evo.rates() * delta.unsqueeze(-1)).exp().unsqueeze(-1)
        # The ratio is the spectral norm of F even when the FP32 decay underflows.
        ratio = torch.where(decay > torch.finfo(decay.dtype).tiny, m_norm / decay, f_norm)
        poles = states.transpose(-4, -3).flatten(-3, -2)
        lr, li, qr, qi = block.readout.pole_major_components(torch.cat(poles.unbind(-1), dim=-1))
        delta64 = delta.to(torch.float64)
        beta64 = beta.to(torch.float64)
        self.beta_moments += torch.stack((
            beta64.sum((0, 1, 2)), beta64.square().sum((0, 1, 2)),
            (beta < .01).sum((0, 1, 2)), (beta > 1).sum((0, 1, 2)),
            (r_eff < 0).sum((0, 1, 2, 4)),
        ))
        self.moments += torch.stack((
            delta64.sum(), delta64.square().sum(),
            (qr.square() + qi.square()).sum(dtype=torch.float64),
            (lr.square() + li.square()).sum(dtype=torch.float64),
            sum((~v.isfinite()).sum() for v in (beta, delta, f00, f01, f11, ratio, lr, li, qr, qi)),
        ))
        extrema = torch.stack((delta.min(), delta.max(), f_norm.max(), ratio.max()))
        self.extrema[0] = torch.minimum(self.extrema[0], extrema[0])
        self.extrema[1:] = torch.maximum(self.extrema[1:], extrema[1:])
        self.beta_count += beta.numel() // self.poles
        self.channel_count += r_eff.numel() // self.poles
        self.delta_count += delta.numel()
        self.readout_count += lr.numel()

    def summarize(self, block):
        delta_sum, delta_squares, q_squares, l_squares, invalid = self.moments.tolist()
        if invalid:
            raise FloatingPointError("Nonfinite FP32 recurrent controls")
        delta_mean = delta_sum / self.delta_count
        delta_min, delta_max, f_max, ratio_max = self.extrema.tolist()
        half_lives = math.log(2) / block.evolution.rates()
        skew = block.readout.channel_skew()
        cayley = torch.eye(skew.shape[-1], device=skew.device) + skew
        by_pole = {}
        for pole, (total, squares, near, above, negative) in enumerate(self.beta_moments.T.tolist()):
            mean = total / self.beta_count
            by_pole[f"P{pole}"] = dict(
                beta_mean=mean, beta_std=math.sqrt(max(0., squares / self.beta_count - mean**2)),
                beta_near_zero_fraction=near / self.beta_count, beta_above_one_fraction=above / self.beta_count,
                r_eff_negative_fraction=negative / self.channel_count,
                half_life=span(half_lives[:, pole]),
            )
        return dict(
            poles=by_pole, beta_near_zero_threshold=.01,
            r_eff_negative_fraction=float(self.beta_moments[4].sum()) / (self.poles * self.channel_count),
            delta_min=delta_min, delta_max=delta_max, delta_mean=delta_mean,
            delta_std=math.sqrt(max(0., delta_squares / self.delta_count - delta_mean**2)),
            max_f_spectral_norm=f_max, max_m_norm_over_decay=ratio_max,
            phi=span(block.evolution.phi), q_rms=math.sqrt(q_squares / self.readout_count),
            l_rms=math.sqrt(l_squares / self.readout_count), cayley_kappa=float(torch.linalg.cond(cayley).max()),
        )


@torch.inference_mode()
def audit(model, name, batches, report):
    native = name == "alphabet_lm"
    rows, handles, saved, alive, controls = [], [], {}, [], []
    model.eval()

    def gate_hook(index, value):
        gate = silu(value if native else value.chunk(2, dim=-1)[0])
        alive[index] |= gate.flatten(0, -2).ne(0).any(0)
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
            states = saved.pop(index)
            if states.dtype != torch.float32:
                raise RuntimeError("Expected FP32 recurrent state")
            nan, inf = nonfinite(states)
            row["activation_nan"] += nan
            row["activation_inf"] += inf
            controls[index].add(block, inputs[0], states)

    for i, block in enumerate(model.blocks):
        row = dict(layer=i+1, activation_nan=0, activation_inf=0, max_abs_output=0.0, **layer_parameters(block))
        if native:
            controls.append(RecurrentAudit(block))
            handles.append(block.readout.register_forward_pre_hook(
                lambda _m, inputs, idx=i: saved.__setitem__(idx, inputs[0])))
            gate, hidden = block.ffn.gate, block.ffn.gate.out_features
        else:
            gate, hidden = block.gate_up, block.gate_up.out_features // 2
        alive.append(torch.zeros(hidden, dtype=torch.bool, device=next(block.parameters()).device))
        handles.append(gate.register_forward_hook(lambda _m, _x, y, idx=i: gate_hook(idx, y)))
        handles.append(block.register_forward_hook(lambda m, x, y, idx=i: output_hook(idx, m, x, y)))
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
        if any(row[key] for key in ("parameter_nan", "parameter_inf", "activation_nan", "activation_inf")):
            raise FloatingPointError(f"Invalid audit layer {row['layer']}")
        report("deep_audit_layer", row)
    return rows
