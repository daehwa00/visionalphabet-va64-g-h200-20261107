"""Reproducible geometry-dependent tile policy."""
from contextvars import ContextVar
from contextlib import contextmanager

_geometry = ContextVar("tile_geometry", default=None)


@contextmanager
def shape_scope(model, batch):
    """Bind logical dimensions before compilation; physical strides further refine the key."""
    g = getattr(model, "geometry", None)
    if g is None:
        yield
        return
    token = _geometry.set((g.channels, g.hidden, tuple(
        m.output_modes for m in model.modules() if hasattr(m, "output_modes")
        and isinstance(m.output_modes, int)), tuple(batch.shape[-2:]), batch.shape[0]))
    try:
        yield
    finally:
        _geometry.reset(token)



def choose(family, tensors, candidates, run):
    # Fix reduction grouping for a given geometry, including after restart.
    # Callers have already bounded plans by strides, shape and SM count.
    if family == "reader_dx" and "slide" in candidates:
        return "slide"
    return candidates[0]
