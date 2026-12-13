"""Small deterministic loader checks, independent of the model benchmark."""

from pathlib import Path
from types import SimpleNamespace
import json
import torch
from torchvision.transforms import functional as F, InterpolationMode
from .core import RECIPES
from .data import loaders
import recipe


class ForceCut:
    def random(self):
        return 0.0

    def beta(self, a, b):
        assert a == b and a > 0
        self.alpha = a
        return 0.5

    def integers(self, n):
        return n // 2


def main():
    args = SimpleNamespace(
        micro_batch_size=8,
        batch_size=16,
        synthetic=True,
        preflight=False,
        workers=2,
        prefetch_factor=2,
    )
    result = {}
    for name, cfg in RECIPES.items():
        _, train, evaluate = loaders(args, cfg, 0, 1, 1000)
        active = train(285, True)
        cooled = train(286, False)
        assert active.loader is cooled.loader and active.loader.persistent_workers
        assert active.ra == cfg["randaugment"] and cooled.ra is None
        assert active.loader.dataset.crop.scale == (cfg["rrc_min"], 1.0)

        def fetch(loader):
            it = iter(loader)
            try:
                x, y = next(it)
                return x.clone(), y.clone()
            finally:
                it.close()

        a, y = fetch(train(285, True))
        b, z = fetch(train(285, True))
        assert torch.equal(a, b) and torch.equal(y, z)
        c, _ = fetch(train(285, False))
        assert not torch.equal(a, c)
        d, _ = fetch(train(286, False))
        assert not torch.equal(c, d)
        clean = evaluate("val")
        val, labels = fetch(clean)
        source = clean.loader.dataset.dataset.source
        image, label = source[0]
        ref = F.center_crop(
            F.resize(
                F.to_pil_image(image), 256, interpolation=InterpolationMode.BICUBIC
            ),
            224,
        )
        ref = F.normalize(
            F.to_tensor(ref), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        err = float((val[0].cpu() - ref).abs().max())
        assert err < 1e-6 and int(labels[0]) == label
        recipe.MIXUP_ALPHA, recipe.CUTMIX_ALPHA = (
            cfg["mixup_alpha"],
            cfg["cutmix_alpha"],
        )
        recipe.SWITCH_PROB = 1.0
        dec = ForceCut()
        generator = torch.Generator(device="cuda").manual_seed(8)
        recipe.mix_batch(a, y, dec, generator, True)
        assert dec.alpha == (cfg["cutmix_alpha"] or cfg["mixup_alpha"])
        assert recipe.mix_batch(a, y, dec, generator, False)[2] == 1.0
        result[name] = dict(
            rrc_min=cfg["rrc_min"],
            ra=active.ra,
            cooldown_disabled_ra=True,
            disabled_mixing=True,
            forced_beta_alpha=dec.alpha,
            repeat_exact=True,
            persistent=True,
            validation_max_abs=err,
        )
        print(name, result[name], flush=True)
        del train, evaluate, active, cooled, clean
    Path("run/loader_checks.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
