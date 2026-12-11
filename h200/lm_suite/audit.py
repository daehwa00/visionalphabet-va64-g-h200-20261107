"""Matched FP32 per-layer parameter and activation audit."""

import math

import torch
from torch.nn.functional import silu

from alphabet.lm.evolution import complex_zoh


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


def alphabet_controls(block):
    evo = block.evolution
    b, d, phase = evo.b_raw.tanh(), 0.5*evo.d_raw.tanh(), evo.phi
    half_lives = math.log(2)/evo.rates()
    re, im = block.readout.channel_weights()
    mix = torch.complex(re, im) + torch.eye(re.shape[-1], device=re.device)
    gram = mix.mH @ mix
    observe = block.readout.observable_parameters()
    return dict(b_eff=span(b), d_eff=span(d), b_near_cap=int((b.abs()>=.95).sum()),
                d_near_cap=int((d.abs()>=.475).sum()), phi=span(phase),
                phase_circular_spread=1-float(torch.polar(torch.ones_like(phase),phase).mean().abs()),
                carrier=span(evo.omega), half_life_by_pole=[span(p) for p in half_lives.unbind(-1)],
                channel_kappa=float(torch.linalg.cond(mix).max()),
                channel_unitary_defect=float(torch.linalg.matrix_norm(
                    gram-torch.eye(gram.shape[-1], device=gram.device)).max()),
                observation_norm=span((observe[2].square()+observe[3].square()).sum((-1,-2)).sqrt()))


def write_interaction(block, x, states):
    # Audit adapter for the native recurrence. Winning changes can update this function.
    source, _ = block._causal_context(x)
    projected = block._project_evolution(source)
    delta = projected[1]
    transition, write = block.evolution(*projected)
    prior = states[:, :-1]
    zr, zi, _, _ = complex_zoh(block.evolution.rates(),block.evolution.omega,delta[:,1:].unsqueeze(-1))
    zr, zi = zr.unsqueeze(-1), zi.unsqueeze(-1)
    re, im = prior.unbind(-1)
    open_transport = torch.stack((zr*re-zi*im, zi*re+zr*im),-1)
    active_transport = torch.einsum("...ij,...j->...i",transition[:,1:],prior)
    correction = active_transport-open_transport
    agreement = (correction * write[:,1:]).sum(-1)
    bounds = dict(delta_min=float(delta.min()),delta_max=float(delta.max()))
    moments = dict(delta_sum=float(delta.double().sum()),delta_sum_sq=float(delta.double().square().sum()),
                   delta_count=delta.numel(),constructive=int((agreement>1e-7).sum()),
                   destructive=int((agreement< -1e-7).sum()),neutral=int((agreement.abs()<=1e-7).sum()))
    return bounds,moments


@torch.inference_mode()
def audit(model, name, batches, report):
    native = name=="alphabet_lm"
    rows, handles, saved = [], [], {}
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
            extrema, totals = write_interaction(block, inputs[0], state)
            row["delta_min"] = min(row["delta_min"], extrema["delta_min"])
            row["delta_max"] = max(row["delta_max"], extrema["delta_max"])
            for key, value in totals.items():
                row[key] += value

    alive = []
    for i, block in enumerate(model.blocks):
        row = dict(layer=i+1, activation_nan=0, activation_inf=0, max_abs_output=0.0, **layer_parameters(block))
        if native:
            row.update(alphabet_controls(block), delta_min=math.inf, delta_max=-math.inf, delta_sum=0.,
                       delta_sum_sq=0.,delta_count=0,constructive=0,destructive=0,neutral=0)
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
    for row, active in zip(rows,alive,strict=True):
        row.update(tokens=tokens, gates=active.numel(), dead_gates=int((~active).sum()))
        if native:
            count=row.pop("delta_count")
            avg=row.pop("delta_sum")/count
            row.update(delta_mean=avg,delta_std=math.sqrt(max(0.,row.pop("delta_sum_sq")/count-avg**2)))
            mass=sum(row[k] for k in ("constructive","destructive","neutral"))
            for key in ("constructive","destructive","neutral"):
                row[key+"_fraction"]=row[key]/mass
        if any(row[key] for key in ("parameter_nan","parameter_inf","activation_nan","activation_inf")):
            raise FloatingPointError(f"Invalid audit layer {row['layer']}")
        report("deep_audit_layer",row)
    return rows
