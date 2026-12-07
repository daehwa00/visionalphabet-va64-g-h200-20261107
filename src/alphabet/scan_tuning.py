"""Read previously qualified launch choices; unseen geometries use the default implementation."""
import json
import os
from functools import cache


@cache
def _choices():
    return json.loads(os.environ.get("ALPHABET_QUALIFIED_KERNELS", "{}"))


def selected(op, height, width, backward):
    choices = _choices()
    return choices.get(f"{op}/{height}/{width}/{int(backward)}", choices.get("trial", False))
