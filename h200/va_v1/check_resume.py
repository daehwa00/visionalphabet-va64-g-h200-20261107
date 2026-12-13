"""Compare two trusted, local synthetic test runs on the training host."""

from pathlib import Path
import json
import numpy as np
import torch


def compare(a, b):
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(compare(a[key], b[key]) for key in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(compare(x, y) for x, y in zip(a, b))
    return a == b


def read(folder):
    path = Path("run") / folder
    assert {f.name for f in path.glob("*.pt")} == {"best.pt", "latest.pt"}
    return torch.load(path / "latest.pt", map_location="cpu", weights_only=False)


if __name__ == "__main__":
    x, y = read("full"), read("split")
    result = {k: compare(x[k], y[k]) for k in x}
    result.update(
        epoch=y["epoch"],
        global_step=y["global_step"],
        best=y["best_top1"],
        model_max_abs=max(
            float((v.float() - x["model"][k].float()).abs().max())
            for k, v in y["model"].items()
        ),
    )
    print(result)
    Path("run/resume.json").write_text(json.dumps(result))
    assert all(compare(x[k], y[k]) for k in x)
