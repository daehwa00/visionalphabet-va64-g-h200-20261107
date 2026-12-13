"""Separate running-statistic decay from the live, batch-dependent Jacobian."""

import gc
from .verify import vec
import torch, json
from pathlib import Path
from .core import RECIPES, Engine, batch, build


def compare(x, y):
    return dict(
        rel=float((x - y).norm() / y.norm()),
        max_abs=float((x - y).abs().max()),
        cosine=float(torch.nn.functional.cosine_similarity(x, y, dim=0)),
    )


def run():
    result = {}
    ref = {}
    torch.manual_seed(501)
    x, y, *_ = batch(32)
    cfg = RECIPES["VA-Nano"]
    for k in (1, 4, 8):
        m = build(cfg)
        n = 32 // k
        e = Engine(m, cfg, n, k)
        e.capture()
        init = {key: t.clone() for key, t in m.state_dict().items()}
        base = vec(e.params)
        row = result[str(k)] = dict(
            m_eff=e.rms.momentum, decay=(1 - e.rms.momentum) ** k, breaks=e.breaks
        )
        for case, inputs in (("unique", x), ("balanced", x[:4].repeat(8, 1, 1, 1))):
            m.load_state_dict(init)
            e.opt.state.clear()
            for i in range(k):
                labels = y[i * n : (i + 1) * n]
                e.micro_step(
                    (inputs[i * n : (i + 1) * n], labels, labels, e.slot[3], e.slot[4]),
                    i,
                )
            grad = vec(p.grad for p in e.params)
            norm = e.opt_step()
            assert torch.isfinite(norm)
            values = dict(
                grad=grad,
                update=vec(e.params) - base,
                running_ms=vec([e.rms.running_ms]),
            )
            if k == 1:
                ref[case] = values
            row[case] = dict(
                grad_l2=float(norm),
                update_l2=float(values["update"].norm()),
                weight=float(e.rms.ema_weight),
                **{key: compare(v, ref[case][key]) for key, v in values.items()},
            )
            assert abs(row[case]["weight"] - 0.05) < 1e-7
        print(k, row, flush=True)
        del e, m
        gc.collect()
        torch.cuda.empty_cache()
    Path("run/parity.json").write_text(json.dumps(result))


if __name__ == "__main__":
    run()
