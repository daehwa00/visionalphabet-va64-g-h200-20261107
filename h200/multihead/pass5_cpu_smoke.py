"""Exercise Pass 5 origin and the post-E100 CPU audit and affine folds."""

import json

from cpu_preflight import install_cpu_import_shim


def main():
    install_cpu_import_shim()
    import torch
    from alphabet.image_layers import fold_terminal_rms_for_inference
    from architecture import SCALED, early_blocks, late_blocks
    import evaluation
    import recipe
    from v8_backbone import FAST56, ZERO_PHASE, ZERO_PHASE_MODE
    from v8_deep_audit import audit, golden

    torch.set_num_threads(1)
    device = torch.device("cpu")

    class Images:
        def __len__(self):
            return 128

        def __getitem__(self, index):
            rng = torch.Generator().manual_seed(501 + index)
            return torch.randn(3,224,224,generator=rng), index % 100

    golden.clean_dataset = lambda *_: Images()
    images = torch.stack([Images()[i][0] for i in range(4)]).contiguous(memory_format=torch.channels_last)
    baseline = recipe.build(SCALED, device).train()
    with torch.inference_mode():
        expected = baseline(images)[0]
    for variant in (FAST56,ZERO_PHASE):
        model = recipe.build(variant, device).train()
        parameters = {classes: sum(p.numel() for p in recipe.build(variant,device,classes).parameters())
                      for classes in (100,1000)}
        optimizer = recipe.build_optimizer(model)
        links = [id(p) for group in optimizer.param_groups for p in group["params"]]
        assert len(links) == len(set(links)) and set(links) == {id(p) for p in model.parameters()}
        assert all(p.requires_grad for p in model.parameters())
        controls = [(tag,block.v8_controls) for tag,block,*_ in early_blocks(model)] + [
            (tag,block.v8_controls) for tag,block in late_blocks(model)]
        assert len(controls)==14 and all((c.b_max,c.d_max)==(1.,.5) for _,c in controls)
        assert [tag for tag,c in controls if c.mode==0]==(["S1"] if variant==FAST56 else [])
        if variant==ZERO_PHASE:
            assert all(c.mode==ZERO_PHASE_MODE and not hasattr(c,"phi") for _,c in controls)
        with torch.inference_mode():
            assert torch.equal(model(images)[0].view(torch.int32),expected.view(torch.int32))
            for _, c in controls:
                if c.mode:
                    c.b_raw.fill_(.2)
                    c.d_raw.fill_(.1)
                    if hasattr(c,"phi"):
                        c.phi.fill_(.23)
            model(images)
            folds={}
            for precision in ("fp32","bf16"):
                candidate=recipe.build(variant,device).eval()
                candidate.load_state_dict(model.state_dict(),strict=True)
                with evaluation.descriptor_precision(candidate,precision):
                    descriptor=candidate(images)[-1]
                assert descriptor.isfinite().all() and descriptor.dtype==torch.float32
                if precision=="bf16":
                    assert torch.equal(descriptor,descriptor.bfloat16().float())
                a=evaluation.score_affines(candidate,descriptor)
                fold_terminal_rms_for_inference(candidate)
                b=evaluation.score_affines(candidate,descriptor)
                errors=[(x-y).abs().max().item() for x,y in zip(a,b,strict=True)]
                assert max(errors)<=1e-5
                folds[precision]={"fp64":errors[0],"native256":errors[1]}
                if precision=="fp32":
                    report=audit(candidate,None,lambda:None)
        assert report["samples"]==128 and len(report["blocks"])==14
        assert not any(report[k] for k in ("nan","inf","dead_gates"))
        assert report["terminal_g_kappa"] <= 20.086 and report["scaled_g_spectrum_error"]<=1e-4
        for tag,row in report["blocks"].items():
            is_static=variant==FAST56 and tag=="S1"
            assert (row["short_range_feedback_rms"]==0)==is_static
            assert (row["long_range_feedback_rms"]==0)==is_static
            if variant==ZERO_PHASE:
                assert all(x==0 for x in row["phi"])
            if tag.startswith(("S3.","S4.")):
                assert len(row["w_pole_kappa_by_direction"])==4
        json.dumps(report,allow_nan=False)
        print(json.dumps(dict(variant=variant,parameters=parameters,raw_optimizer_tensors=len(links),
                              bitwise_origin=True,audit_blocks=14,audit_images=128,fold_errors=folds,
                              dead_gates=report["dead_gates"],nan=report["nan"],inf=report["inf"])),flush=True)


if __name__=="__main__":
    main()
