"""FP64 parity and independent physical-source release checks."""
import argparse
import json
from itertools import product
from pathlib import Path

import torch

from v83 import _cpu_states, _matrix, encode, reference, scan
from lorentz import zoh

def gpu_guard():
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible CUDA device")


def inputs(size, active, seed):
    rng = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=rng, dtype=torch.float64)
    site = rand(2, size, size, 2, 3, 4)*.17
    site[..., 2, 3] = 0
    site[..., 2, :3] /= site[..., 2, :3].norm(dim=-1, keepdim=True)
    poles = rand(2, 4, 3, 4)*.03
    poles[..., :3] += .64
    poles[..., 2, :3] += .12
    b, d = (.35, .15) if active else (0., 0.)
    control = torch.tensor((b, d, 1., 0.), dtype=torch.float64).repeat(2, 1)
    return site, poles, control


def parity():
    rows = []
    for n, active, bf16, seed in product((7, 14), (False, True), (False, True), (501, 919)):
        raw_site, *raw_common = inputs(n, active, seed)
        site_type = torch.bfloat16 if bf16 else torch.float32
        site = raw_site.to(site_type)
        common = [v.float() for v in raw_common]
        cpu = [v.double().requires_grad_() for v in (site, *common)]
        device = [v.float().cuda().requires_grad_() for v in (site, *common)]
        oracle = reference(*cpu)
        precast = scan(*device)
        observed = precast
        if bf16:
            observed = scan(*device, True)
            expected = oracle.bfloat16()
        else:
            expected = oracle
        upstream = torch.sin(torch.arange(oracle.numel()).reshape(oracle.shape))*0.01
        upstream = upstream.to(site_type)
        cg = torch.autograd.grad(oracle, cpu, grad_outputs=upstream.double())
        dg = torch.autograd.grad(observed, device, grad_outputs=upstream.cuda())
        fp_grad = torch.autograd.grad(precast, device, grad_outputs=upstream.float().cuda()) if bf16 else dg
        kinds = (site_type, torch.float32, torch.float32)
        grad = [(g.detach().cpu().to(kind).double()-e.to(kind).double()).abs().max().item()
                for g, e, kind in zip(dg, cg, kinds, strict=True)]
        error = (observed.detach().cpu().double()-expected.detach().double()).abs().max().item()
        precast_forward = (precast.detach().cpu().double()-oracle.detach()).abs().max().item()
        precast_adjoint = [(g.detach().cpu().double()-e).abs().max().item()
                           for g, e in zip(fp_grad, cg, strict=True)]
        native_forward = (observed.float() - precast.to(site_type).float()).abs().max().item() if bf16 else 0.
        native_adjoint = max((g-r).abs().max().item() for g,r in zip(dg,fp_grad,strict=True))
        rows.append(dict(native_forward_delta=native_forward,native_adjoint_delta=native_adjoint,size=n, active=active, io=str(site_type), seed=seed, forward=error, adjoint=grad,
                         precast_forward=precast_forward, precast_adjoint=precast_adjoint))
    return rows


@torch.no_grad()
def physical():
    # This site receives a small full-rank state from its left neighbor. The next
    # site's spin points against the prior's Bloch vector. Scales follow exact ZOH.
    n = 7
    drive = torch.zeros((1, n, n, 4))
    drive[0, 0, 0, 3] = 1.0
    drive[0, 0, 1, 1] = 1.0
    gain = torch.full((1, n, n, 1), .01)
    gain[0, 0, 1, 0] = .0001
    full = torch.tensor([[.35, .15, 0., 1.]])
    source = encode(drive, gain, None, full, physical=True).double()
    decay = torch.full((1, 4), -torch.log(torch.tensor(2.0)), dtype=torch.float64)
    ar, _, wr, _ = zoh(decay, torch.zeros_like(decay))
    a = torch.cat((ar[:, :3], ar[:, 3:]*0), -1)
    w = torch.cat((wr[:, :3].square(), wr[:, 3:]*0), -1)
    poles = torch.stack((a, a, w), -2)[:, None].expand(-1, 4, -1, -1)
    eig = torch.linalg.eigvalsh(_matrix(source[..., 0, :])).min().item()
    result = {"min_source_eigenvalue": eig, "cell": [0, 1]}
    for name, controls in (("open", [[0., 0., 1., 0.]]), ("active", [[.35, .15, 1., 0.]])):
        matrices = [_matrix(v) for v in _cpu_states(source,poles,torch.tensor(controls,dtype=torch.float64))]
        eigen = torch.linalg.eigvalsh(torch.stack(matrices)).min().item()
        witness = torch.linalg.eigvalsh(matrices[0][0, 0, 1, 0]).tolist()
        residual = max((m-m.mH).norm().item()/m.norm().item() for m in matrices)
        args = (source,poles,torch.tensor(controls,dtype=torch.float64))
        observed = scan(*(v.float().cuda() for v in args)).cpu()
        cuda_error = (reference(*args).float()-observed).abs().max().item()
        # At the witness site the first component of the spinor is zero.
        # Recover the upper entry from RelRead, and populations from trace and z.
        trace, g, _, z = observed[:, 0, 0, 1, 0]
        u, spin, _ = source[0, 0, 1, 0].unbind(0)
        upper = (torch.complex(*g)/spin[2] + torch.complex(*u[2:]))*.5
        cuda_eigs = torch.linalg.eigvalsh(_matrix(torch.stack(
            (trace[0]+z[0],trace[0]-z[0],upper.real,upper.imag)
        ))).tolist()
        result[name] = dict(min_eigenvalue=eigen, cell_eigenvalues=witness, residual=residual,
                            cuda_observation_abs_max=cuda_error, cuda_cell_eigenvalues=cuda_eigs)
    return result


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    gpu_guard()
    torch.set_num_threads(1)
    standalone = parity()
    psd = physical()
    standalone_pass = all(max(v["precast_forward"], *v["precast_adjoint"], v["native_forward_delta"], v["native_adjoint_delta"]) <= 1e-5 for v in standalone)
    physical_pass = psd["min_source_eigenvalue"] > 0 and all(
        psd[mode]["min_eigenvalue"] > 0 and psd[mode]["residual"] < 1e-6
        and psd[mode]["cuda_observation_abs_max"] <= 1e-5 for mode in ("open", "active"))
    results = dict(standalone_pass=standalone_pass, physical_pass=physical_pass,
                   standalone=standalone, physical=psd)
    args.output.write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results), flush=True)
    if not standalone_pass or any(psd[mode]["residual"] != 0 for mode in ("open", "active")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
