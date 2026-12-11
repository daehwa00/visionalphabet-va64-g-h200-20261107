"""Compare full-model autocast logits and live gradients with Pass 4."""
import argparse
from itertools import combinations, product
from math import atanh
import json
import os
from unittest.mock import patch

import torch
from torch.nn import functional as F

import recipe
import v8_fused
import v8_wavefront
from architecture import Polar, early_blocks, late_blocks
from alphabet.bdg_nambu_readout import _GroupedResidualPoleMix
from alphabet.grouped_pole_gemm import grouped_pole_residual
from pass4_bf16_verify import inputs


def model_result(library, image, target, active, use_candidate):
    os.environ["ALPHABET_V8_LIBRARY"] = library
    v8_fused._entry.cache_clear()
    v8_fused._late_entry.cache_clear()
    v8_wavefront._entry.cache_clear()
    model = recipe.build("V8.2-Feedback", image.device, classes=1000).train()
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, Polar):
                module.fuse_write_gain = use_candidate
        if active:
            for _, block, *_ in (*early_blocks(model), *late_blocks(model)):
                control = block.v8_controls
                control.b_max, control.d_max = 1.5, 0.5
                control.b_raw.fill_(atanh(1.35 / control.b_max))
                control.d_raw.fill_(atanh(0.45 / control.d_max))
                control.phi.fill_(0.23)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(image)[0]
        loss = F.cross_entropy(logits.float(), target)
    loss.backward()
    gradients = {name: p.grad.detach() for name, p in model.named_parameters()}
    assert all(value.isfinite().all() for value in (logits, *gradients.values()))
    return logits.detach(), gradients


def legacy_pole_backward(ctx, grad):
    source, weight = ctx.saved_tensors
    dy = grad.reshape_as(source)
    block = ctx.tile
    dw = torch.stack([
        torch.bmm(
            source[g].reshape(-1, block, 64).transpose(1, 2),
            dy[g].reshape(-1, block, 64).bfloat16(),
            out_dtype=torch.float32,
        ).sum(0)
        for g in range(4)
    ])
    dx = grouped_pole_residual(dy, weight.transpose(1, 2), True)
    return dx.reshape(ctx.path_shape), dw, None, None


def gradient_error(actual, expected):
    differences = {name: (value - expected[name]).abs().max().item()
                   for name, value in actual.items()}
    delta_square = sum((value.double() - expected[name]).square().sum()
                       for name, value in actual.items())
    ref_square = sum(value.double().square().sum() for value in expected.values())
    relative_l2 = (delta_square / ref_square).sqrt().item()
    return max(differences.values()), relative_l2, sorted(differences.items(),key=lambda row: -row[1])[:5]


def verify(baseline, candidate):
    torch.manual_seed(812)
    images = torch.randn(2, 3, 224, 224, device="cuda").contiguous(memory_format=torch.channels_last)
    targets = torch.tensor([9, 625], device=images.device)
    for active in (False, True):
        with patch.object(_GroupedResidualPoleMix, "backward", staticmethod(legacy_pole_backward)):
            references = [model_result(baseline, images, targets, active, False) for _ in range(4)]
        observed, live = model_result(candidate, images, targets, active, True)
        assert all(live.keys() == reference.keys() for _, reference in references)
        expected = references[0][0]
        forward = max((observed.float() - logits.float()).abs().max().item() for logits, _ in references)
        maximum, relative_l2, worst = gradient_error(live,references[0][1])
        ref_distances = [gradient_error(left,right)
                         for (_, left), (_, right) in combinations(references,2)]
        repeat_max = max(row[0] for row in ref_distances)
        repeat_l2 = max(row[1] for row in ref_distances)
        nearest = min((gradient_error(live,reference) for _, reference in references),
                      key=lambda row: row[1])
        print(json.dumps(dict(active=active,forward=forward,exact_logits=torch.equal(observed,expected),
                              baseline_exact_logits=all(torch.equal(logits,expected) for logits,_ in references),
                              gradient=maximum,gradient_relative_l2=relative_l2,
                              nearest_gradient=nearest[0],nearest_relative_l2=nearest[1],
                              baseline_repeat_gradient=repeat_max,baseline_repeat_relative_l2=repeat_l2,
                              tensors=len(live),worst=worst)),flush=True)
        assert forward <= 1e-5
        # The directional CUDA adjoints atomically accumulate into shared outputs.
        # Measure the reference's own variation before judging the BF16 model.
        assert nearest[0] <= max(5e-4,repeat_max) and nearest[1] <= max(5e-4,repeat_l2)


def verify_operators(baseline, candidate):
    torch.manual_seed(501)
    device = torch.device("cuda:0")
    cases = ((False,56,False),(False,56,True),(False,28,False),(False,28,True),
             (False,14,True),(True,14,False),(True,7,False))
    for (late,n,crop), active in product(cases, ((0.,0.),(.70,.35),(1.35,.45))):
        args = tuple(v.requires_grad_() for v in inputs(n,late,active,device))
        m = n//2 if crop else n
        inverse = .4 + torch.rand(m,m,3,4,device=device)
        seed = None
        values = []
        for path in (baseline, candidate):
            os.environ["ALPHABET_V8_LIBRARY"] = path
            v8_fused._entry.cache_clear()
            v8_fused._late_entry.cache_clear()
            if late:
                observed = v8_fused.late_fused(*args,2,True,True)
            else:
                observed = v8_fused.early_fused(*args,inverse,2,crop,True)
            if seed is None:
                seed = (torch.randn(observed.shape,device=device)/observed.numel()).to(observed.dtype)
            values.append((observed,*torch.autograd.grad(observed,args,seed)))
        errors = [(a.float()-b.float()).abs().max().item() for a,b in zip(*values,strict=True)]
        print(json.dumps(dict(operator="late" if late else "early",size=n,crop=crop,
                              controls=active,forward=errors[0],adjoint=max(errors[1:]))),flush=True)
        assert errors[0] <= 1e-5 and max(errors[1:]) <= 5e-4


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--operators-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_operators(args.baseline, args.candidate)
    if not args.operators_only:
        verify(args.baseline, args.candidate)
