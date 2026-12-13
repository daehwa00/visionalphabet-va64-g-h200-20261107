"""Full validation and clean training statistics without distributed padding."""

from contextlib import contextmanager
import torch
import torch.distributed as dist
from alphabet.image_layers import fold_terminal_rms_for_inference
import architecture
from .safety import require_all, finite_tree


def total(x):
    if dist.is_initialized():
        dist.all_reduce(x)
    return x


def batches(loader, check):
    # Only poll collectively on steps present on every rank, including
    # evaluation shards whose last batch does not require padding.
    common = len(loader)
    if dist.is_initialized():
        length = torch.tensor(common, device="cuda")
        dist.all_reduce(length, op=dist.ReduceOp.MIN)
        common = int(length)
    for i, batch in enumerate(loader):
        if check and i < common and i % 100 == 0:
            check()
        yield i, batch


@contextmanager
def probe(model, output):
    block = dict(architecture.late_blocks(model))["S4.2"]
    try:
        output["s42_projection_cond"] = float(
            torch.linalg.cond(block.memory_projection.weight.float())
        )
    except torch.linalg.LinAlgError:
        output["s42_projection_cond"] = float("inf")
    poles = []

    def observe(module, args):
        poles.append(args[1][:, 0, :2].float().norm(dim=-1).flatten())

    handles = [
        m.register_forward_pre_hook(observe)
        for m in model.modules()
        if hasattr(m, "phi")
    ]

    def readout(states, params):
        # Capture the input to the native polynomial, after pole mixing.
        fields = states.movedim(0, -1).float().reshape(-1, 4, 256)
        z = torch.complex(*fields.chunk(2, -1))
        a = torch.complex(*params[:2])
        w = torch.complex(*params[2:])
        linear = (a.conj() * z).sum(1)
        quadratic = torch.einsum("bim,mij,bjm->bm", z.conj(), w, z)
        output["s42_q_over_l"] = float(
            quadratic.norm() / linear.norm().clamp_min(1e-12)
        )
        output["s42_anchor_norm"] = float(a.norm())

    block.path_collapse.health_probe = readout
    try:
        yield
        output["long_pole_fraction"] = float((torch.cat(poles) > 0.95).float().mean())
    finally:
        del block.path_collapse.health_probe
        for h in handles:
            h.remove()


@torch.no_grad()
def clean(model, loader, fold, health=None, check=None):
    model.eval()
    rms = model.classifier.affine.standardizer
    moments = torch.zeros_like(rms.running_ms, dtype=torch.float64)
    valid = torch.ones((), device="cuda", dtype=torch.bool)
    counts = torch.zeros(2, device="cuda", dtype=torch.float64)
    for i, (x, y) in batches(loader, check):
        x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if i == 0 and health is not None:
                with probe(model, health):
                    model(x[:4])
            pred, *_, desc = model(x)
        valid &= pred.isfinite().all() & desc.isfinite().all()
        counts[0] += (pred.argmax(1) == y.cuda(non_blocking=True)).sum()
        counts[1] += len(y)
        if fold:
            a, b = desc.double().chunk(2, -1)
            moments += (a.square() + b.square()).sum(0)
    correct, n = total(counts)
    require_all(valid & (n > 0) & finite_tree(health), "nonfinite_health")
    if fold:
        mean = total(moments) / n
        require_all(mean.isfinite().all(), "nonfinite_health")
        rms.running_ms.copy_(mean)
        rms.ema_weight.fill_(1)
        rms.running_mean.zero_()
        fold_terminal_rms_for_inference(model)
    return dict(clean_train_top1=float(100 * correct / n), samples=int(n))


@torch.no_grad()
def validate(model, loader, check=None):
    model.eval()
    scores = torch.zeros(5, device="cuda", dtype=torch.float64)
    calibration = []
    valid = torch.ones((), device="cuda", dtype=torch.bool)
    bins = torch.zeros(3, 15, device="cuda", dtype=torch.float64)
    for i, (x, y) in batches(loader, check):
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(
                x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            )[0].float()
        prob = logits.softmax(1)
        conf, pred = prob.max(1)
        hits = pred.eq(y)
        scores[0] += len(y)
        scores[1] += hits.sum()
        scores[2] += (logits.topk(5, 1).indices == y[:, None]).any(1).sum()
        scores[3] += torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        scores[4] += prob.gather(1, y[:, None]).double().sum()
        valid &= logits.isfinite().all() & prob.isfinite().all()
        calibration.append((conf, hits))
    # Decide collectively after all unpadded shards, before any scatter.
    n, top1, top5, ce, true = total(scores)
    require_all(valid & scores.isfinite().all() & (n > 0), "nonfinite_val")
    for conf, hits in calibration:
        ids = (conf * 15).long().clamp(0, 14)
        bins.scatter_add_(
            1,
            ids.expand(3, -1),
            torch.stack((torch.ones_like(conf), hits, conf)).double(),
        )
    _, hits, confidence = total(bins)
    return dict(
        n=int(n),
        top1=float(100 * top1 / n),
        top5=float(100 * top5 / n),
        ce=float(ce / n),
        ece15=float((hits - confidence).abs().sum() / n),
        p_true=float(true / n),
    )
