"""Construct the flagship Even42 model and its five production AdamW groups."""
import os
import torch
from alphabet.nambu_readout import EarlyBogoliubovNambuReadout
from alphabet.nosoftnorm import NoSoftNormReadout
from alphabet_model_builder import build_optimizer
from v3_even42 import build_v3_even42

SEED = 501
RECIPE = dict(learning_rate=0.004, weight_decay=0.05, modal_learning_rate_multiplier=1/3,
              pole_geometry_learning_rate_multiplier=1.0, fused_optimizer=True)
GROUPS = {
    "standard": (157, 1_622_048),
    "bias_norm": (43, 4_040),
    "modal_analysis": (1, 4_096),
    "pole_geometry": (72, 3_584),
    "obs_direction": (17, 32_768),
}


def build(device):
    torch.manual_seed(SEED)
    import inspect
    kw = dict(full_nambu=False, experimental_fusion=True, post_ratio=float(os.getenv("H2_RATIO", "1.75")))
    if "depth" in inspect.signature(build_v3_even42).parameters:
        kw["depth"] = (2, 2, 5, 3)
    model = build_v3_even42(1000, **kw)
    return model.to(device=device, memory_format=torch.channels_last)


def optimizer_contract(model):
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    early = [m for m in model.modules() if type(m) is EarlyBogoliubovNambuReadout]
    late = [m for m in model.modules() if isinstance(m, NoSoftNormReadout)]
    extra = model.backbone.extra_same_resolution_blocks
    depths = [1 + (len(extra[k]) if k in extra else 0) for k in ("56", "28", "14", "7")]
    assert len(early) == 5 and len(late) == sum(depths[2:])
    assert all(m.norm_mode == "rms" for m in late)
    count = sum(p.numel() for p in params.values())
    assert count == (2487720 if os.getenv("H2_DEPTH") else 1663464)

    optimizer = build_optimizer(model, RECIPE)
    # Follow the production launcher, which moves direction, magnitude and geometry
    # tensors after applying the generic builder's grouping rules.
    for name, group in zip(tuple(GROUPS)[:4], optimizer.param_groups, strict=True):
        group["name"] = name
    optimizer.add_param_group(dict(params=[], name="obs_direction", lr=RECIPE["learning_rate"],
                                   weight_decay=0.0))
    direction = {id(m.obs_dir) for m in early} | {
        id(p) for m in late for p in (m.obs_dir_re, m.obs_dir_im)
    }
    geometry = {id(p) for name, p in params.items() if name.endswith((
        ".pole_scan.theta_h", ".pole_scan.theta_v", ".pole_scan.eta_raw_h", ".pole_scan.eta_raw_v",
    ))}
    magnitude = {id(p) for name, p in params.items() if name.endswith(".obs_rho_raw")}
    overrides = dict(standard=magnitude, pole_geometry=geometry, obs_direction=direction)
    overridden = direction | geometry | magnitude
    seen = set()
    result = {}
    for group in optimizer.param_groups:
        name = group["name"]
        group["params"] = [p for p in group["params"] if id(p) not in overridden]
        group["params"].extend(p for p in params.values() if id(p) in overrides.get(name, ()))
        group["capturable"] = next(model.parameters()).is_cuda
        group_ids = {id(p) for p in group["params"]}
        assert len(group_ids) == len(group["params"]) and not seen.intersection(group_ids)
        seen.update(group_ids)
        counts = len(group["params"]), sum(p.numel() for p in group["params"])
        if name == "standard":
            assert all(id(m.channel_cayley_raw) in group_ids for m in late)
        assert group["lr"] == RECIPE["learning_rate"] * (1/3 if name == "modal_analysis" else 1)
        assert group["weight_decay"] == (RECIPE["weight_decay"] if name == "standard" else 0.0)
        assert group["fused"]
        result[name] = dict(tensors=counts[0], coordinates=counts[1], lr=group["lr"],
                            weight_decay=group["weight_decay"], fused=group["fused"])
    assert seen == {id(p) for p in params.values()}
    return optimizer, dict(parameters=count, parameter_tensors=len(params),
                           same_resolution_depths=depths, optimizer_groups=result,
                           early_nambu_readouts=len(early), late_rms_readouts=len(late))
