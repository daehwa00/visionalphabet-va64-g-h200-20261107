"""One fresh process per geometry and microbatch."""

import sys, statistics, json
from pathlib import Path
import torch
from .core import RECIPES, Engine, DropPath, batch, build


def vec(tensors):
    return torch.cat([p.detach().flatten() for p in tensors])


def bench(name, n):
    torch.manual_seed(501)
    cfg = RECIPES[name]
    m = build(cfg)
    phases = [l.phi for l in m.modules() if hasattr(l, "phi")]
    axial = max(float(torch.exp(2j * p.detach()).mean().abs()) for p in phases)
    assert axial < 1e-6
    e = Engine(m, cfg, n, 4)
    e.capture()
    data = batch(n)

    def replay():
        e.micro_step(data, 0)
        return e.logits.detach().clone()

    replay()
    e.opt_step()
    first = replay()
    good = sum(bool(p.grad.isfinite().all() & p.grad.ne(0).any()) for p in e.params)
    assert good == len(e.params)
    grad1 = vec(p.grad for p in e.params)
    second = replay()
    diff = float((first - second).abs().max())
    accum_error = None
    if not cfg["drop_path"]:
        grad2 = vec(p.grad for p in e.params)
        accum_error = float((grad2 - 2 * grad1).norm() / grad1.norm())
        assert accum_error < 1e-5
    e.opt_step()
    for _ in range(2):
        for i in range(4):
            e.micro_step(data, i)
        e.opt_step()
    events = []
    for _ in range(6):
        a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        a.record()
        for i in range(4):
            e.micro_step(data, i)
        b.record()
        norm = e.opt_step()
        c.record()
        events.append((a, b, c))
    torch.cuda.synchronize()
    assert norm.isfinite() and e.loss.isfinite()
    ms = statistics.median(a.elapsed_time(c) for a, b, c in events)
    result = dict(
        name=name,
        batch=n,
        params=sum(p.numel() for p in e.params),
        grad=good,
        tensors=len(e.params),
        repeated_gradient_rel=accum_error,
        axial=axial,
        controls=len(phases),
        breaks=e.breaks,
        logit_delta=diff,
        micro_ms=statistics.median(a.elapsed_time(b) / 4 for a, b, c in events),
        opt_ms=statistics.median(b.elapsed_time(c) for a, b, c in events),
        ips=4000 * n / ms,
        allocated=torch.cuda.max_memory_allocated() / 2**30,
        reserved=torch.cuda.max_memory_reserved() / 2**30,
        total=torch.cuda.get_device_properties(0).total_memory / 2**30,
    )
    drops = [l for l in m.modules() if isinstance(l, DropPath)]
    if drops:
        assert diff > 0
        t = torch.ones(n, 1, 1, 1, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mask = drops[-1](t)
        g.replay()
        prev = mask.clone()
        g.replay()
        result["mask_changes"] = int((mask != prev).sum())
        assert result["mask_changes"] > 0
        m.eval()
        assert all(l(t) is t for l in drops)
        result["eval_identity"] = True
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            a, b = m(data[0][:8])[0], m(data[0][:8])[0]
            result["eval_repeat_delta"] = float((a - b).abs().max())
            assert torch.equal(a, b)
    return result


if __name__ == "__main__":
    name, n = sys.argv[1:]
    result = bench(name, int(n))
    print(result)
    Path(f"run/{name}-{n}.json").write_text(json.dumps(result))
