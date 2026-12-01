"""Regression test for pico's post-training full-split RMS freeze."""

from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, TensorDataset

from alphabet.image_layers import LivePolewiseComplexRMS


class DescriptorModel(nn.Module):
    def __init__(self, scale: int) -> None:
        super().__init__()
        self.scale = scale
        self.rms = LivePolewiseComplexRMS(4)
        self.classifier = SimpleNamespace(affine=SimpleNamespace(standardizer=self.rms))

    def forward(self, inputs: Tensor) -> tuple[Tensor]:
        return (self.scale * inputs.flatten(1),)


def test_full_dataset_rms_freeze_uses_no_shared_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "h200" / "pico"))
    monkeypatch.setenv("LNET_DATALOADER_WORKERS", "8")
    calibrated = import_module("h200.pico.calibrated_evaluation")
    descriptors = torch.arange(20, dtype=torch.float32).view(5, 1, 2, 2)
    dataset = TensorDataset(descriptors, torch.zeros(5, dtype=torch.long))
    models = [DescriptorModel(1), DescriptorModel(2)]
    for model in models:
        model.rms.running_mean.fill_(3.0)
        model.rms.running_ms.fill_(0.5)
        model.rms.ema_weight.fill_(0.5)

    with (
        patch.object(calibrated, "ImageFolder", return_value=dataset),
        patch.object(calibrated, "DataLoader", wraps=DataLoader) as loader,
    ):
        results = calibrated.freeze_full_dataset_rms(
            models,
            tmp_path,
            torch.device("cpu"),
            batch_size=2,
            precision="float32",
            channels_last=False,
        )

    loader.assert_called_once_with(dataset, batch_size=2, num_workers=0, pin_memory=False)
    for model, (moments, count, stats) in zip(models, results, strict=True):
        real, imag = (model.scale * descriptors.flatten(1)).double().chunk(2, dim=-1)
        expected = (real.square() + imag.square()).mean(0).float()
        rms = (expected + model.rms.eps**2).sqrt()
        torch.testing.assert_close(moments, expected, rtol=0, atol=0)
        torch.testing.assert_close(model.rms.running_ms, expected, rtol=0, atol=0)
        assert model.rms.ema_weight.item() == 1.0
        assert model.rms.running_mean.count_nonzero().item() == 0
        assert count == 5
        assert stats == {
            "sample_count": 5,
            "poles": 2,
            "min": rms.min().item(),
            "median": rms.median().item(),
            "max": rms.max().item(),
            "frac_pole_rms_lt_eps": 0.0,
        }
