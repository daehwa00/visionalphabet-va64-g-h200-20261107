"""Exercise the paired Triton loop bodies on CPU with array-backed pointers."""

import numpy as np
import torch

import v60_paired_cuda as paired
import v60_scalar_cuda as scalar


class Vector(np.ndarray):
    def to(self, dtype):
        return self.astype(dtype)


class Pointer:
    def __init__(self, array, offset=0):
        self.data = array.reshape(-1)
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.data, self.offset + offset)

    def __sub__(self, offset):
        return Pointer(self.data, self.offset - offset)


class Language:
    int64 = np.int64
    float32 = np.float32
    where = staticmethod(np.where)

    def program_id(self, axis):
        return self.grid[axis]

    def arange(self, start, stop):
        return np.arange(start, stop).view(Vector)

    def full(self, shape, value, dtype):
        return np.full(shape, value, dtype=dtype)

    def range(self, stop, *, loop_unroll_factor):
        return range(stop)

    @staticmethod
    def load(pointer, active, other):
        offsets = np.asarray(pointer.offset)
        active = np.broadcast_to(active, offsets.shape)
        result = np.full(offsets.shape, other, dtype=np.float32)
        assert np.all(offsets[active] >= 0)
        result[active] = pointer.data[offsets[active]]
        return result

    @staticmethod
    def store(pointer, value, active):
        offsets = np.asarray(pointer.offset)
        active = np.broadcast_to(active, offsets.shape)
        assert np.all(offsets[active] >= 0)
        pointer.data[offsets[active]] = value[active]


def launch(kernel, inputs, outputs, shape, axis, coarse, language):
    directions, b, h, w, heads, lanes = shape
    c = heads * lanes
    tile = 64
    lines = h if axis == 2 else w
    pointers = tuple(Pointer(t.detach().numpy()) for t in (*inputs, *outputs))
    for line in range((b * lines * c + tile - 1) // tile):
        for direction in range(directions):
            language.grid = (line, direction)
            kernel(*pointers, b, h, w, c, axis, coarse, tile)


def checked():
    language = Language()
    scalar.tl = paired.tl = language
    generator = torch.Generator().manual_seed(501)
    errors = []
    for length in (56, 28, 14, 7):
        for axis in (1, 2):
            directions = 2 if axis == 2 else 4
            spatial = (4, length) if axis == 2 else (length, 4)
            shape = (directions, 2, *spatial, 3, 4)
            poles = tuple((.2 * torch.randn((2, *shape[1:]), generator=generator)).requires_grad_()
                          for _ in range(2))
            drive = tuple((.08 * torch.randn(shape, generator=generator)).requires_grad_() for _ in range(2))
            for coarse in ((False, True) if axis == 1 and length % 2 == 0 else (False,)):
                ref = paired.paired_reference(*poles, *drive, axis, coarse)
                result = tuple(torch.full_like(t, float("nan")) for t in ref)
                launch(paired._forward, (*poles, *drive), result, shape, axis, coarse, language)
                states = tuple(torch.full(shape, float("nan")) for _ in range(2)) if coarse else result
                if coarse:
                    launch(paired._forward, (*poles, *drive), states, shape, axis, False, language)
                incoming = tuple(torch.randn(t.shape, generator=generator) * .04 for t in ref)
                gradient = tuple(torch.full(shape, float("nan")) for _ in range(4))
                launch(paired._backward, (*poles, *states, *incoming), gradient, shape, axis, coarse, language)
                if axis == 1:
                    gradient = (gradient[0][::2] + gradient[0][1::2],
                                gradient[1][::2] + gradient[1][1::2], *gradient[2:])
                expected = torch.autograd.grad(ref, (*poles, *drive), incoming)
                forward = max(float((a - b.detach()).abs().max()) for a, b in zip(result, ref, strict=True))
                adjoint = max(float((a - b).abs().max()) for a, b in zip(gradient, expected, strict=True))
                assert forward < 1e-5 and adjoint < 1e-5, (axis, coarse, length, forward, adjoint)
                errors.append((forward, adjoint))
    print(f"{len(errors)} CPU loop-body cases, maximum forward {max(x[0] for x in errors):.8g}, "
          f"maximum adjoint {max(x[1] for x in errors):.8g}")


if __name__ == "__main__":
    checked()
