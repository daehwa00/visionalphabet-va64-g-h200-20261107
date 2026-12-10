#pragma once

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#define INLINE __device__ __forceinline__
using Packed = __nv_bfloat16;
INLINE float widen(Packed x) { return __bfloat162float(x); }
INLINE Packed narrow(float x) { return __float2bfloat16_rn(x); }
INLINE unsigned packed_index(Packed x) { return __bfloat16_as_ushort(x); }
INLINE float reciprocal_sqrt(float x) { return rsqrtf(x); }
#else
#include <cmath>
#include <cstdint>
#include <cstring>
#define INLINE inline
using Packed = uint16_t;
INLINE unsigned packed_index(Packed x) { return x; }
INLINE float reciprocal_sqrt(float x) { return 1.f / sqrtf(x); }
INLINE float widen(Packed x) {
    uint32_t bits = uint32_t(x) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
INLINE Packed narrow(float x) {
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return Packed((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
#endif

namespace compact_diagonal {

struct Complex { float r, i; };
INLINE Complex operator+(Complex a, Complex b) { return {a.r + b.r, a.i + b.i}; }
INLINE Complex operator*(Complex a, Complex b) {
    return {a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r};
}
INLINE Complex operator*(Complex a, float b) { return {a.r * b, a.i * b}; }
INLINE Complex conj(Complex a) { return {a.r, -a.i}; }
INLINE float dot(Complex a, Complex b) { return a.r * b.r + a.i * b.i; }

struct Matrix { Complex e[4]; };
INLINE Matrix operator+(Matrix a, Matrix b) {
    return {{a.e[0] + b.e[0], a.e[1] + b.e[1], a.e[2] + b.e[2], a.e[3] + b.e[3]}};
}
INLINE Matrix operator*(Matrix a, Matrix b) {
    return {{
        a.e[0] * b.e[0] + a.e[1] * b.e[2],
        a.e[0] * b.e[1] + a.e[1] * b.e[3],
        a.e[2] * b.e[0] + a.e[3] * b.e[2],
        a.e[2] * b.e[1] + a.e[3] * b.e[3],
    }};
}
INLINE Matrix adjoint(Matrix m) {
    return {{conj(m.e[0]), conj(m.e[2]), conj(m.e[1]), conj(m.e[3])}};
}

struct Controls { float exp, inv, cosine, sine; };
struct Site { Matrix write; Controls axis[2]; };
struct Samples { Packed entry[4]; };
struct Projected { float entry[4]; };
struct Partial { Complex linear, quadratic; float power; };

struct Parameters {
    const Packed* drive;
    const float* gain;
    const float* positive_table;
    const float* controller;
    const float* bias;
    const float* cap;
    const float* basis;
    const float* poles;
    const float* observable;
};

INLINE Matrix load_basis(const Parameters& p, int head) {
    const float* w = p.basis + 8 * head;
    return {{{w[0], w[1]}, {w[2], w[3]}, {w[4], w[5]}, {w[6], w[7]}}};
}

INLINE Site prepare(const Parameters& p, int pixel, int head, int heads, Matrix basis) {
    const Packed* input = p.drive + pixel * 4 * heads + 2 * head;
    float positive = p.positive_table[packed_index(input[0])];
    float b = widen(input[2 * heads]);
    float c = widen(input[1]);
    float d = widen(input[2 * heads + 1]);
    float h2 = (b * b + c * c) + d * d;
    float norm = reciprocal_sqrt(1.f + h2);
    float scalar = positive * reciprocal_sqrt(1.f + positive * positive);
    const float features[] = {scalar, b * norm, c * norm, d * norm};
    constexpr float pi = 3.14159265358979323846f;
    Site site;
    for (int axis = 0; axis < 2; ++axis) {
        float values[2];
        for (int out = 0; out < 2; ++out) {
            const int index = (head * 4 + axis * 2 + out);
            const float* w = p.controller + index * 4;
            float l = features[0] * w[0] + features[1] * w[1];
            float r = features[2] * w[2] + features[3] * w[3];
            values[out] = (l + r) + p.bias[index];
        }
        float xi = p.cap[axis * heads + head] * tanhf(values[0]);
        float rotation = pi * tanhf(values[1] / pi);
        site.axis[axis] = {expf(xi), expf(-xi), cosf(rotation), sinf(rotation)};
    }
    float gain = p.gain[pixel * heads + head];
    float amplitude = .5f * gain;
    float midpoint = .5f * (gain * sqrtf(positive * positive + h2 + 1.e-12f) - 1.f);
    float x = b * amplitude, y = c * amplitude, z = d * amplitude;
    Matrix write = {{{midpoint + z, 0.f}, {x, -y}, {x, y}, {midpoint - z, 0.f}}};
    site.write = (adjoint(basis) * write) * basis;
    return site;
}

INLINE Complex advance(const Parameters& p, Controls control, int axis, bool reverse,
                       int head, int heads, int lane, Complex state, Complex source) {
    const float* w = p.poles + axis * 16 * heads + head * 4 + lane;
    const int stride = heads * 4;
    float sign = reverse ? -1.f : 1.f;
    Complex pole = {w[0], sign * w[stride]};
    Complex weight = {w[2 * stride], sign * w[3 * stride]};
    Complex factor = {
        lane == 0 ? control.exp : lane == 3 ? control.inv : control.cosine,
        lane == 1 ? -sign * control.sine : lane == 2 ? sign * control.sine : 0.f,
    };
    return (pole * factor) * state + weight * source;
}

struct StepGradient { Complex state, source, pole, weight, factor; };

// Pull back the complex recurrence using the real inner product. Conjugate
// the pole, weight and factor cotangents again when preparing a reverse path.
INLINE StepGradient advance_adjoint(Complex pole, Complex weight, Complex factor,
                                    Complex state, Complex source, Complex incoming) {
    Complex coefficient = pole * factor;
    Complex d_coefficient = incoming * conj(state);
    return {incoming * conj(coefficient), incoming * conj(weight), d_coefficient * conj(factor),
            incoming * conj(source), d_coefficient * conj(pole)};
}

INLINE Projected project_float(Matrix basis, Matrix state) {
    Matrix left = basis * state;
    Matrix right = adjoint(basis);
    Complex upper = left.e[0] * right.e[0] + left.e[1] * right.e[2];
    Complex cross = left.e[0] * right.e[1] + left.e[1] * right.e[3];
    Complex lower = left.e[2] * right.e[1] + left.e[3] * right.e[3];
    return {{upper.r, cross.r, lower.r, cross.i}};
}

INLINE Samples pack(Projected p) {
    return {{narrow(p.entry[0]), narrow(p.entry[1]), narrow(p.entry[2]), narrow(p.entry[3])}};
}

INLINE Samples project(Matrix basis, Matrix state) {
    return pack(project_float(basis, state));
}

struct ProjectGradient { Matrix basis, state; };

INLINE ProjectGradient project_adjoint(Matrix basis, Matrix state, Projected incoming) {
    Matrix grad = {{{incoming.entry[0], 0.f}, {incoming.entry[1], incoming.entry[3]},
                    {0.f, 0.f}, {incoming.entry[2], 0.f}}};
    return {(grad * basis) * adjoint(state) + (adjoint(grad) * basis) * state,
            (adjoint(basis) * grad) * basis};
}

INLINE Complex squeeze(Complex value, float c, float r, float s) {
    return {(c + r) * value.r + s * value.i, s * value.r + (c - r) * value.i};
}

INLINE Partial observable(const Parameters& p, const Samples* fields, int mode, int modes) {
    const int entry = mode % 2;
    const float* w = p.observable + mode;
    Complex z[4], linear{}, anti{};
    float norms[4];
    for (int i = 0; i < 4; ++i) {
        Complex v = {widen(fields[i].entry[entry]), widen(fields[i].entry[entry + 2])};
        const float c = w[(50 + i) * modes], r = w[(54 + i) * modes], s = w[(58 + i) * modes];
        z[i] = squeeze(v, c, r, s);
        norms[i] = z[i].r * z[i].r + z[i].i * z[i].i;
        Complex a = {w[i * modes], -w[(i + 4) * modes]};
        Complex b = {w[(i + 8) * modes], -w[(i + 12) * modes]};
        linear = linear + a * v;
        anti = anti + b * conj(v);
    }
    Complex row[4];
    for (int i = 0; i < 4; ++i) {
        Complex dots{};
        for (int j = 0; j < 4; ++j) {
            const int k = 18 + i * 4 + j;
            dots = dots + Complex{w[k * modes], w[(k + 16) * modes]} * z[j];
        }
        row[i] = conj(z[i]) * dots;
    }
    Complex vacuum = {w[16 * modes], w[17 * modes]};
    return {(linear + anti) + vacuum, (row[0] + row[1]) + (row[2] + row[3]),
            (norms[0] + norms[1]) + (norms[2] + norms[3])};
}

INLINE Complex finish(Partial p, float mean_power, float epsilon) {
    const float power = mean_power + epsilon;
    float scale = power > 0.f ? reciprocal_sqrt(power) : 0.f;
    return {p.linear.r + p.quadratic.r * scale, p.linear.i + p.quadratic.i * scale};
}

// The cross-mode normalizer supplies the derivative with respect to one
// squared sample. Each mode owns its four field cotangents and weight partials.
INLINE void observable_adjoint(const float* w, const Complex (&pre)[4], int modes,
                               Complex incoming, float inv, float power_cotangent,
                               Complex (&source)[4], float (&weights)[62]) {
    Complex z[4], dz[4]{};
    for (int d = 0; d < 4; ++d)
        z[d] = squeeze(pre[d], w[(50 + d) * modes], w[(54 + d) * modes], w[(58 + d) * modes]);
    const Complex dq = incoming * inv;
    weights[16] = incoming.r;
    weights[17] = incoming.i;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int k = 18 + i * 4 + j;
            Complex dw = (z[i] * conj(z[j])) * dq;
            weights[k] = dw.r;
            weights[k + 16] = dw.i;
            Complex alpha = Complex{w[k * modes], w[(k + 16) * modes]} * conj(dq);
            dz[i] = dz[i] + alpha * z[j];
            dz[j] = dz[j] + conj(alpha) * z[i];
        }
    }
    for (int d = 0; d < 4; ++d) {
        Complex a = {w[d * modes], w[(d + 4) * modes]};
        Complex b = {w[(d + 8) * modes], w[(d + 12) * modes]};
        Complex da = pre[d] * conj(incoming);
        Complex db = conj(pre[d]) * conj(incoming);
        weights[d] = da.r;
        weights[4 + d] = da.i;
        weights[8 + d] = db.r;
        weights[12 + d] = db.i;
        Complex delta = dz[d] + z[d] * power_cotangent;
        weights[50 + d] = dot(delta, pre[d]);
        weights[54 + d] = dot(delta, {pre[d].r, -pre[d].i});
        weights[58 + d] = dot(delta, {pre[d].i, pre[d].r});
        source[d] = squeeze(delta, w[(50 + d) * modes], w[(54 + d) * modes], w[(58 + d) * modes])
                    + a * incoming + conj(b * incoming);
    }
}

}  // namespace compact_diagonal

#undef INLINE
