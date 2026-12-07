"""Use a measured launch only on the device geometry that produced the selection."""
import json
import os
from functools import cache

import torch


@cache
def _choices():
    return json.loads(os.environ.get("ALPHABET_QUALIFIED_KERNELS", "{}"))


@cache
def device_geometry(index):
    p = torch.cuda.get_device_properties(index)
    return [p.major, p.minor, p.multi_processor_count, p.shared_memory_per_block_optin]


def selected(op, height, width, backward, device=None):
    choices = _choices()
    if not choices:
        return False
    device = torch.cuda.current_device() if device is None else device
    if choices.get("device") != device_geometry(device):
        return False
    return choices.get(f"{op}/{height}/{width}/{int(backward)}", choices.get("trial", False))
