"""Audit 128 deterministic synthetic CPU inputs per architecture."""
import copy
import json
import torch
from torch.utils.data import TensorDataset

from alphabet.image_layers import fold_terminal_rms_for_inference
from architecture import STATIC_P1_VARIANTS, build_model, late_blocks
import evaluation
from staticp1_parity import check_query


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    rng = torch.Generator().manual_seed(501)
    images = torch.randn(128, 3, 224, 224, generator=rng)
    labels = torch.arange(len(images)) % 100
    evaluation.golden.clean_dataset = lambda *_: TensorDataset(images, labels)
    for variant in STATIC_P1_VARIANTS:
        model = build_model(variant).to(memory_format=torch.channels_last).eval()
        for _, block in late_blocks(model):
            for parameter in block.memory_transport.parameters():
                parameter.copy_(.01 * torch.randn(parameter.shape, generator=rng))
        audit = evaluation.spectral_audit(model, None, lambda: None)
        assert audit["samples"] == 128 and audit["w_ch_mixers"] == 288
        assert not any(audit[key] for key in ("nan", "inf", "dead_gates", "adapter_nonfinite"))
        assert all(row["wilson_plaquette_rms"] > 0 and row["pass1_anti_hermitian_ratio"] > 0
                   and row["dephase_max"] == 0 and row["carrier_abs_min"] > 0
                   and row["transport_determinant_error"] <= 1e-5
                   and row["pass2_contraction_max"] <= .99501 for row in audit["blocks"].values())
        evaluations = {}
        for precision in ("fp32", "bf16"):
            current = copy.deepcopy(model)
            head = current.classifier.affine
            with evaluation.descriptor_precision(current, precision):
                descriptor = current(images[:8].contiguous(memory_format=torch.channels_last))[-1]
            real, imag = descriptor.double().chunk(2, -1)
            head.standardizer.running_ms.copy_((real.square() + imag.square()).mean(0))
            head.standardizer.ema_weight.fill_(1)
            frozen = evaluation.score_affines(current, descriptor)
            fold_terminal_rms_for_inference(current)
            folded = evaluation.score_affines(current, descriptor)
            fold64, fold32 = (float((a - b).abs().max()) for a, b in zip(frozen, folded, strict=True))
            assert max(fold64, fold32) <= 1e-5, (precision, fold64, fold32)
            evaluations[precision] = dict(fold_fp64=fold64, fold_fp32_native_256=fold32)
        print(json.dumps(dict(architecture=variant, evaluations=evaluations, **audit), allow_nan=False), flush=True)


if __name__ == "__main__":
    check_query()
    main()
