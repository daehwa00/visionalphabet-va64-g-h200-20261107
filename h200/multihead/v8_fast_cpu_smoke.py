"""CPU smoke test for the full post-E100 audit and both affine fold paths."""

import json
import sys

from cpu_preflight import install_cpu_import_shim


def main(variant):
    install_cpu_import_shim()

    import torch
    from alphabet.image_layers import fold_terminal_rms_for_inference
    from architecture import AXIAL_VARIANTS, N2LATE, N2LATE_CAP10
    import evaluation
    import recipe
    from v8_deep_audit import audit, golden

    torch.set_num_threads(1)
    torch.manual_seed(902)

    class Images:
        def __len__(self):
            return 128

        def __getitem__(self, index):
            rng = torch.Generator().manual_seed(501 + index)
            return torch.randn(3, 224, 224, generator=rng), index % 100

    golden.clean_dataset = lambda *_: Images()
    model = recipe.build(variant, torch.device("cpu"))
    caps = (1.0, .5) if variant == N2LATE_CAP10 else (.5, .25)
    counts = {}
    for classes in (100, 1000):
        current = model if classes == 100 else recipe.build(variant, torch.device("cpu"), classes=classes)
        counts[classes] = sum(p.numel() for p in current.parameters())
    optimizer = recipe.build_optimizer(model)
    ids = [id(p) for entry in optimizer.param_groups for p in entry["params"]]
    assert len(ids) == len(set(ids)) and set(ids) == {id(p) for p in model.parameters()}
    images = torch.stack([Images()[i][0] for i in range(4)]).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        for block in model.modules():
            if hasattr(block, "b_raw"):
                assert (block.b_max, block.d_max) == caps
                block.b_raw.fill_(.2)
                block.d_raw.fill_(.1)
                block.phi.fill_(.23)
        model.train()(images)
        model.eval()
        metrics = {}
        for precision in ("fp32", "bf16"):
            candidate = recipe.build(variant, torch.device("cpu"))
            candidate.load_state_dict(model.state_dict(), strict=True)
            candidate.eval()
            with evaluation.descriptor_precision(candidate, precision):
                descriptor = candidate(images)[-1]
            assert descriptor.dtype == torch.float32 and descriptor.isfinite().all()
            if precision == "bf16":
                assert torch.equal(descriptor, descriptor.bfloat16().float())
            frozen = evaluation.score_affines(candidate, descriptor)
            fold_terminal_rms_for_inference(candidate)
            folded = evaluation.score_affines(candidate, descriptor)
            errors = [(left-right).abs().max().item() for left,right in zip(frozen, folded)]
            assert max(errors) <= 1e-5
            metrics[precision] = dict(fp64=errors[0], native256=errors[1])
            if precision == "fp32":
                rows = audit(candidate, None, lambda: None)
    assert rows["samples"] == 128 and len(rows["blocks"]) == 14
    assert not any(rows[k] for k in ("nan", "inf", "dead_gates"))
    assert rows["terminal_g_kappa"] <= 20.086 and rows["scaled_g_spectrum_error"] <= 1e-4
    expected = {"axial":14} if variant == AXIAL_VARIANTS[1] else {"wavefront":5,"hermitian":9}
    from collections import Counter
    assert Counter(row["write_law"] for row in rows["blocks"].values()) == expected
    for tag, row in rows["blocks"].items():
        if tag.startswith(("S3.", "S4.")):
            assert len(row["w_pole_kappa_by_direction"]) == 4
        assert row["short_range_feedback_rms"] > 0 and row["long_range_feedback_rms"] > 0
    json.dumps(rows, allow_nan=False)
    print(json.dumps(dict(variant=variant, parameters=counts, caps=caps, fold_errors=metrics,
                          audit_images=rows["samples"], audit_blocks=len(rows["blocks"]),
                          write_laws=expected, dead_gates=rows["dead_gates"], nan=rows["nan"], inf=rows["inf"])),
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
