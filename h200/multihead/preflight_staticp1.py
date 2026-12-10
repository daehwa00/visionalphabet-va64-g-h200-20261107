import hashlib
import os

import torch
from architecture import SL2, STATIC_P1_VARIANTS, build_model, early_blocks, late_blocks
from recipe import build_optimizer
from torch._dynamo.utils import counters

def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    rng = torch.Generator().manual_seed(501)
    x = torch.randn(2, 3, 224, 224, generator=rng).contiguous(memory_format=torch.channels_last)
    baseline = build_model(SL2).to(memory_format=torch.channels_last)
    with torch.no_grad():
        expected = baseline.eval()(x)[0]
    digest = hashlib.sha256(expected.contiguous().numpy().tobytes()).hexdigest()
    assert digest == os.environ["VA_PINNED_STEP0_SHA256"], digest
    print("Pinned 5f823357a288 Step 0 SHA-256", digest, flush=True)
    counts = ((2169540, 2631240), (2163780, 2625480), (2169540, 2631240))
    for variant, wanted in zip(STATIC_P1_VARIANTS, counts, strict=True):
        model = build_model(variant).to(memory_format=torch.channels_last)
        measured = tuple(sum(p.numel() for p in instance.parameters()) for instance in (model, build_model(variant, 1000)))
        assert measured == wanted, measured
        print(variant, "counts", *measured, flush=True)
        for (_, block, coarse, _), (_, original, _, _) in zip(early_blocks(model), early_blocks(baseline), strict=True):
            assert block._forward_packed.__func__ is original._forward_packed.__func__
            assert all(torch.equal(value, original.state_dict()[key]) for key, value in block.state_dict().items())
        assert [block.late_first_axis for _, block in late_blocks(model)] == [0,1,0,1,0,1,0,1,0]
        assert all(not hasattr(block, "transport") for _, block in late_blocks(model))
        with torch.no_grad():
            logits = model.eval()(x)[0]
            if variant != STATIC_P1_VARIANTS[-1]:
                assert torch.equal(logits.view(torch.int32), expected.view(torch.int32)), (logits - expected).abs().max()
                print("Step 0 bitwise equal", flush=True)
        torch._dynamo.reset()
        counters.clear()
        compiled = torch.compile(model.train(), backend="eager", fullgraph=True, dynamic=False)
        optimizer = build_optimizer(model)
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(compiled(x)[0], torch.arange(x.size(0))).backward()
            for name, p in model.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), name
            optimizer.step()
        zero = [name for name, p in model.named_parameters() if p.requires_grad and not torch.count_nonzero(p.grad)]
        print("zero_grad_tensors", zero, flush=True)
        assert not zero, zero
        assert sum(counters["graph_break"].values()) == 0
        print("backward 2 finite nonzero across every learned tensor, graph breaks 0", flush=True)

if __name__ == "__main__":
    main()
