"""Origin-regularized directional transport for the two finest Late blocks."""

import math

import torch
from torch import nn

from alphabet.anchored_fullrank_observable import SCAN_TO_PAULI
from pure_relation import DIRECTIONS


class Transport(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        width = {"sl2": 4, "su2": 6, "u2": 8}[kind]
        self.weight = nn.Parameter(torch.zeros(32, width, 4))
        self.bias = nn.Parameter(torch.zeros(32, width))

    def forward(self, features):
        with torch.autocast(features.device.type, enabled=False):
            coordinates = (features.unsqueeze(-2) * self.weight).sum(-1) + self.bias
        return coordinates.unflatten(-1, (2, -1)).unbind(-2)


def mul(a, b):
    ar, ai = a
    br, bi = b
    return ar * br - ai * bi, ar * bi + ai * br


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def conj(a):
    return a[0], -a[1]


def pair(value):
    return value, torch.zeros_like(value)


def pauli(vector):
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return ((z, zero), (x, -y), (x, y), (-z, zero))


def unitary(coordinates, *, global_phase, reverse):
    if global_phase:
        phase, coordinates = coordinates[..., 0], coordinates[..., 1:]
    squared = coordinates.square().sum(-1)
    small = squared < 1e-6
    radius = torch.where(small, 1., squared).sqrt()
    sinc = torch.where(small, 1 - squared / 6 + squared.square() / 120, radius.sin() / radius)
    cosine = torch.where(small, 1 - squared / 2 + squared.square() / 24, radius.cos())
    sign = 1 if reverse else -1
    factor = (torch.zeros_like(sinc), sign * sinc)
    matrix = [mul(factor, entry) for entry in pauli(coordinates)]
    for i in (0, 3):
        matrix[i] = add(matrix[i], pair(cosine))
    if global_phase:
        scalar = (phase.cos(), -sign * phase.sin())
        matrix = [mul(scalar, entry) for entry in matrix]
    return tuple(matrix)


def lorentz(coordinates, direction, half_log_decay, *, reverse):
    boost, rotation = coordinates.unbind(-1)
    squared = direction.square().sum(-1)
    radius = squared.clamp_min(1e-12).sqrt()
    # The actual boost exponent has magnitude bounded by the available margin.
    margin = (math.log(.995) - half_log_decay).clamp_min(0.)
    real = margin * boost.tanh()
    imag = (.5 if reverse else -.5) * rotation
    angle_real, angle_imag = real * radius, imag * radius
    tiny = squared * (real.square() + imag.square()) < 1e-6
    cosh = (angle_real.cosh() * angle_imag.cos(), angle_real.sinh() * angle_imag.sin())
    argument = (real, imag)
    angle_squared = tuple(p * squared for p in mul(argument, argument))
    fourth = mul(angle_squared, angle_squared)
    series = add(argument, mul(argument, tuple(p / 6 + q / 120 for p, q in zip(angle_squared, fourth, strict=True))))
    sinhc = (angle_real.sinh() * angle_imag.cos() / radius, angle_real.cosh() * angle_imag.sin() / radius)
    factor = tuple(torch.where(tiny, t, f) for t, f in zip(series, sinhc, strict=True))
    matrix = [mul(factor, entry) for entry in pauli(direction)]
    for i in (0, 3):
        matrix[i] = add(matrix[i], cosh)
    return tuple(matrix)


def matrix_product(left, right, size):
    def entry(row, column):
        result = mul(left[row * size], right[column])
        for index in range(1, size):
            result = add(result, mul(left[row * size + index], right[index * size + column]))
        return result

    return tuple(entry(row, col) for row in range(size) for col in range(size))


def congruence(state, matrix, size):
    if size == 2:
        adjoint = tuple(conj(matrix[i]) for i in (0, 2, 1, 3))
        return matrix_product(matrix_product(matrix, state, 2), adjoint, 2)
    a, b, c, d = matrix
    lower = (state[4], state[5], state[7], state[8])
    block = congruence(lower, matrix, 2)
    top1 = add(mul(state[1], conj(a)), mul(state[2], conj(b)))
    top2 = add(mul(state[1], conj(c)), mul(state[2], conj(d)))
    left1 = add(mul(a, state[3]), mul(b, state[6]))
    left2 = add(mul(c, state[3]), mul(d, state[6]))
    return (state[0], top1, top2, left1, block[0], block[1], left2, block[2], block[3])


def sweep(inputs, coefficients, matrix, dim, reverse, *, weights=None):
    real, imag = inputs
    size = 2 if real.shape[-1] == 4 else 3
    order = slice(None, None, -1 if reverse else 1)
    ar, ai = coefficients
    if reverse:
        ai = -ai
    pole = tuple(zip(ar.unbind(-1), ai.unbind(-1), strict=True))
    zero = torch.zeros_like(real.select(dim, 0)[..., 0])
    state = ((zero, zero),) * (size * size)
    frames = None if matrix is None else tuple(
        zip(*(value.unbind(dim)[order] for entry in matrix for value in entry), strict=True)
    )
    if weights is not None:
        br, bi = weights
        if reverse:
            bi = -bi
        real, imag = mul((br, bi), (real, imag))
    result = []
    for index, (r, i) in enumerate(zip(real.unbind(dim)[order], imag.unbind(dim)[order], strict=True)):
        filtered = tuple(mul(coef, element) for coef, element in zip(pole, state, strict=True))
        if frames is not None:
            frame = frames[index]
            filtered = congruence(filtered, tuple(zip(frame[::2], frame[1::2], strict=True)), size)
        state = tuple(add(t, p) for t, p in zip(filtered, zip(r.unbind(-1), i.unbind(-1), strict=True), strict=True))
        result.append(tuple(torch.stack(plane, -1) for plane in zip(*state, strict=True)))
    return tuple(torch.stack(plane, dim) for plane in zip(*result[order], strict=True))


def paths(inputs, poles, frames, weights=(None, None)):
    horizontal = [sweep(inputs, poles[0], frames[0][index], 2, reverse, weights=weights[0])
                  for index, reverse in enumerate((False, True))]
    vertical = [sweep(horizontal[int(x)], poles[1], frames[1][int(y)], 1, y, weights=weights[1])
                for x, y in DIRECTIONS]
    return tuple(torch.stack(plane, 3) for plane in zip(*(vertical[i] for i in SCAN_TO_PAULI), strict=True))


def identity_paths(inputs, poles, frames, weights=(None, None)):
    # Use the same arithmetic for the identity comparison, including signed zeros.
    identity = tuple(pair(torch.ones_like(value[0]) if i in (0, 3) else torch.zeros_like(value[0]))
                     for i, value in enumerate(frames[0][0]))
    return paths(inputs, poles, ((identity, identity), (identity, identity)), weights)
