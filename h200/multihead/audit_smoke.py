"""Exercise the delivered E100 audit and fold gate on matched synthetic inputs."""
import json

import torch
from torch.nn.functional import linear
from torch.utils.data import TensorDataset

from alphabet.image_layers import fold_terminal_rms_for_inference
from architecture import TRAIN_VARIANTS, build_model, late_blocks
import evaluation


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    generator = torch.Generator().manual_seed(501)
    images = torch.randn(128, 3, 224, 224, generator=generator).contiguous(memory_format=torch.channels_last)
    labels = torch.arange(len(images)) % 100
    evaluation.golden.clean_dataset = lambda *_: TensorDataset(images, labels)
    for variant in TRAIN_VARIANTS:
        model = build_model(variant).to(memory_format=torch.channels_last).eval()
        for _, block in late_blocks(model):
            if hasattr(block, "transport"):
                block.transport.weight.copy_(.01 * torch.randn(block.transport.weight.shape, generator=generator))
                block.transport.bias.copy_(.01 * torch.randn(block.transport.bias.shape, generator=generator))
        head = model.classifier.affine
        standardizer = head.standardizer
        first = images[:8].contiguous(memory_format=torch.channels_last)
        descriptor = model(first)[-1]
        real, imag = descriptor.double().chunk(2, -1)
        standardizer.running_ms.copy_((real.square() + imag.square()).mean(0))
        standardizer.ema_weight.fill_(1)
        weight, bias = head.linear.weight.double(), head.linear.bias.double()
        exact_frozen = linear(descriptor.double() * standardizer.eval_full_scales().double(), weight, bias)
        native_frozen = model(first)[0]
        fold_terminal_rms_for_inference(model)
        exact_folded = linear(descriptor.double(), head.linear.weight.double(), bias)
        native_folded = model(first)[0]
        err = float((exact_frozen - exact_folded).abs().max())
        native = float((native_frozen - native_folded).abs().max())
        audit = evaluation.spectral_audit(model, None, lambda: None)
        assert audit["samples"] == 128 and audit["w_ch_mixers"] == 288
        assert not any(audit[key] for key in ("nan", "inf", "dead_gates", "adapter_nonfinite"))
        assert len(audit["blocks"]) == 9
        assert all(audit["blocks"][tag]["wilson_curvature_rms"] > 0 for tag in ("S4.1", "S4.2"))
        for tag in ("S4.1", "S4.2"):
            row = audit["blocks"][tag]
            if "static_contraction_error" in row:
                assert row["static_contraction_error"] < 1e-6, (tag, row)
            else:
                assert row["contraction_max"] <= .995, (tag, row)
        for tag, row in audit["blocks"].items():
            if "physical_hermiticity_max" in row:
                assert row["physical_hermiticity_max"] < 1e-6 and row["physical_eigenvalue_min"] >= -1e-6, (tag, row)
        assert err < 1e-6 and native < 1e-6, (err, native)
        record = dict(architecture=variant, max_fold_logit_error=err,
                      max_fold_logit_error_native_fp32=native, fold_audit_passed=True, spectral_audit=audit)
        encoded = json.dumps(record, separators=(",", ":"), allow_nan=False)
        assert len(encoded) + 4096 < 32768
        print(encoded, flush=True)


if __name__ == "__main__":
    main()
