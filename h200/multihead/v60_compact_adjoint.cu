#include "v60_compact_forward.h"

using namespace compact_diagonal;

namespace {

struct Pullback {
    Matrix previous;
    Matrix source;
    Matrix pole;
    Matrix weight;
    Controls factors;
};

struct Transfer { Matrix pole, weight; float sign; };

__device__ __forceinline__ Transfer axis_transfer(const Parameters& p, int axis, bool reverse,
                                                  int h, int heads) {
    Transfer out{};
    out.sign = reverse ? -1.f : 1.f;
    int stride = heads * 4;
    const float* weights = p.poles + axis * 4 * stride + h * 4;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const float* w = weights + lane;
        out.pole.e[lane] = {w[0], out.sign * w[stride]};
        out.weight.e[lane] = {w[2 * stride], out.sign * w[3 * stride]};
    }
    return out;
}

__device__ __forceinline__ Complex factor_for(Controls c, float sign, int lane) {
    return {lane == 0 ? c.exp : lane == 3 ? c.inv : c.cosine,
            lane == 1 ? -sign * c.sine : lane == 2 ? sign * c.sine : 0.f};
}

__device__ __forceinline__ Complex replay_step(const Transfer& transfer, Controls c,
                                              int lane, Complex state, Complex source) {
    return (transfer.pole.e[lane] * factor_for(c, transfer.sign, lane)) * state
           + transfer.weight.e[lane] * source;
}

__device__ __forceinline__ Pullback step_backward(
    const Transfer& transfer, Controls c, Matrix previous, Matrix input, Matrix incoming) {
    Pullback out{};
    float sign = transfer.sign;
    #pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        Complex pole = transfer.pole.e[lane];
        Complex weight = transfer.weight.e[lane];
        Complex factor = factor_for(c, sign, lane);
        StepGradient g = advance_adjoint(pole, weight, factor, previous.e[lane],
                                         input.e[lane], incoming.e[lane]);
        out.previous.e[lane] = g.state;
        out.source.e[lane] = g.source;
        out.pole.e[lane] = {g.pole.r, sign * g.pole.i};
        out.weight.e[lane] = {g.weight.r, sign * g.weight.i};
        if (lane == 0) out.factors.exp = g.factor.r;
        if (lane == 3) out.factors.inv = g.factor.r;
        if (lane == 1 || lane == 2) {
            out.factors.cosine += g.factor.r;
            out.factors.sine += (lane == 1 ? -sign : sign) * g.factor.i;
        }
    }
    return out;
}

__device__ __forceinline__ void write_factors(float* dest, Controls g, bool add) {
    const float values[] = {g.exp, g.inv, g.cosine, g.sine};
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        dest[i] = (add ? dest[i] : 0.f) + values[i];
}

__device__ __forceinline__ void write_parameters(float* dest, Matrix basis, Matrix pole, Matrix weight) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dest[2 * i] = basis.e[i].r;
        dest[2 * i + 1] = basis.e[i].i;
        dest[8 + i] = pole.e[i].r;
        dest[12 + i] = pole.e[i].i;
        dest[16 + i] = weight.e[i].r;
        dest[20 + i] = weight.e[i].i;
    }
}

template<int Width>
__device__ __forceinline__ void stash(float* memory, int row, int lane, Matrix matrix) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        memory[(8 * row + 2 * i) * Width + lane] = matrix.e[i].r;
        memory[(8 * row + 2 * i + 1) * Width + lane] = matrix.e[i].i;
    }
}

template<int Width>
__device__ __forceinline__ Matrix restore(const float* memory, int row, int lane) {
    Matrix matrix;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        matrix.e[i].r = memory[(8 * row + 2 * i) * Width + lane];
        matrix.e[i].i = memory[(8 * row + 2 * i + 1) * Width + lane];
    }
    return matrix;
}

template<int L, int Heads, bool Coarse>
__device__ void vertical_backward(const Parameters& p, const Matrix* horizontal,
    const Packed* projected, Matrix* dh, float* df, float* parameters, float* history) {
    constexpr int Columns = 32 / Heads;
    int tid = threadIdx.x;
    const int b = blockIdx.x, x = blockIdx.y * Columns + tid / Heads, h = tid % Heads;
    const Matrix basis = load_basis(p, h);
    Matrix d_basis{}, d_pole{}, d_weight{};
    constexpr int W = Coarse ? L / 2 : L;
    constexpr int Tile = 7;
    constexpr int Sections = L / Tile;
    static_assert(L % Tile == 0);
    float* tile = history + Sections * 8 * 32;

    const int xrev = blockIdx.z;
    for (int yrev = 0; yrev < 2; ++yrev) {
        const Transfer transfer = axis_transfer(p, 1, yrev, h, Heads);
        Matrix state{};
        for (int t = 0; t < L; ++t) {
            if (t % Tile == 0)
                stash<32>(history, t / Tile, tid, state);
            int y = yrev ? L - 1 - t : t;
            int site = ((b * L + y) * L + x) * Heads + h;
            const float* f = p.factors + site * 8 + 4;
            Matrix source = horizontal[2 * site + xrev];
            #pragma unroll
            for (int lane = 0; lane < 4; ++lane)
                state.e[lane] = replay_step(transfer, {f[0], f[1], f[2], f[3]},
                                            lane, state.e[lane], source.e[lane]);
        }
        Matrix carry{};
        for (int section = Sections - 1; section >= 0; --section) {
            state = restore<32>(history, section, tid);
            for (int i = 0; i < Tile; ++i) {
                int t = section * Tile + i;
                int y = yrev ? L - 1 - t : t;
                int site = ((b * L + y) * L + x) * Heads + h;
                const float* f = p.factors + site * 8 + 4;
                Matrix source = horizontal[2 * site + xrev];
                stash<32>(tile, i, tid, state);
                #pragma unroll
                for (int lane = 0; lane < 4; ++lane)
                    state.e[lane] = replay_step(transfer, {f[0], f[1], f[2], f[3]}, lane, state.e[lane], source.e[lane]);
            }
            for (int i = Tile - 1; i >= 0; --i) {
                int t = section * Tile + i;
                int y = yrev ? L - 1 - t : t;
                int site = ((b * L + y) * L + x) * Heads + h;
                const float* f = p.factors + site * 8 + 4;
                Matrix previous = restore<32>(tile, i, tid);
                Matrix source = horizontal[2 * site + xrev];
                if (!Coarse || (y % 2 == 1 - yrev && x % 2 == 1 - xrev)) {
                    const Packed* g = projected + (((b * W + (Coarse ? y / 2 : y)) * W
                                      + (Coarse ? x / 2 : x)) * 4 + 2 * yrev + xrev) * 4 * Heads + 2 * h;
                    Projected upstream{{widen(g[0]), widen(g[1]), widen(g[2 * Heads]), widen(g[2 * Heads + 1])}};
                    Matrix current = i + 1 < Tile ? restore<32>(tile, i + 1, tid) : state;
                    ProjectGradient q = project_adjoint(basis, current, upstream);
                    carry = carry + q.state;
                    d_basis = d_basis + q.basis;
                }
                Pullback g = step_backward(transfer, {f[0], f[1], f[2], f[3]}, previous, source, carry);
                carry = g.previous;
                int index = 2 * site + xrev;
                dh[index] = yrev ? dh[index] + g.source : g.source;
                write_factors(df + 8 * site + 4 * xrev, g.factors, yrev);
                d_pole = d_pole + g.pole;
                d_weight = d_weight + g.weight;
            }
        }
    }
    write_parameters(parameters + (((b * L + x) * 2 + xrev) * Heads + h) * 24, d_basis, d_pole, d_weight);
}

struct WriteGradient { Matrix basis; float direction[3]; float positive, gain; };

__device__ __forceinline__ WriteGradient pull_write(
    const Parameters& p, Matrix basis, int pixel, int h, int heads, Matrix incoming) {
    int index = pixel * heads + h;
    const Packed* input = p.drive + pixel * 4 * heads + 2 * h;
    float gain = p.gain[index], positive = p.positive[index];
    float a = widen(input[2 * heads]), b = widen(input[1]), c = widen(input[2 * heads + 1]);
    float radius = sqrtf(positive * positive + ((a*a + b*b) + c*c) + 1.e-12f);
    float amplitude = .5f * gain;
    float midpoint = .5f * (gain * radius - 1.f);
    float x = a * amplitude, y = b * amplitude, z = c * amplitude;
    Matrix source = {{{midpoint + z, 0.f}, {x, -y}, {x, y}, {midpoint - z, 0.f}}};
    Matrix read_basis = adjoint(basis);
    Matrix db = (incoming * read_basis) * adjoint(source) + (adjoint(incoming) * read_basis) * source;
    Matrix ds = (basis * incoming) * read_basis;
    float dm = ds.e[0].r + ds.e[3].r;
    float gx = ds.e[1].r + ds.e[2].r;
    float gy = ds.e[2].i - ds.e[1].i;
    float gz = ds.e[0].r - ds.e[3].r;
    float common = dm * amplitude / radius;
    return {adjoint(db), {gx * amplitude + common * a, gy * amplitude + common * b,
                           gz * amplitude + common * c},
            common * positive, .5f * (dm * radius + ((gx * a + gy * b) + gz * c))};
}

template<int L, int Heads>
__device__ void horizontal_replay(const Parameters& p, Matrix* horizontal) {
    int b = blockIdx.x, y = blockIdx.y, h = threadIdx.x % Heads, reverse = threadIdx.x / Heads;
    const Matrix basis = load_basis(p, h);
    const Transfer transfer = axis_transfer(p, 0, reverse, h, Heads);
    Matrix carry{};
    for (int t = 0; t < L; ++t) {
        int x = reverse ? L - 1 - t : t;
        int pixel = (b * L + y) * L + x, site = pixel * Heads + h;
        Site local = prepare(p, pixel, h, Heads, basis);
        #pragma unroll
        for (int lane = 0; lane < 4; ++lane)
            carry.e[lane] = replay_step(transfer, local.axis[0], lane, carry.e[lane], local.write.e[lane]);
        horizontal[2 * site + reverse] = carry;
    }
}

template<int L, int Heads>
__device__ void horizontal_backward(const Parameters& p, const Matrix* horizontal, const Matrix* dh,
    float* direction, float* positive, float* gain, float* df, float* parameters) {
    int b = blockIdx.x, y = blockIdx.y, h = threadIdx.x;
    const Matrix basis = load_basis(p, h);
    Matrix d_basis{}, d_pole{}, d_weight{};
    for (int reverse = 0; reverse < 2; ++reverse) {
        const Transfer transfer = axis_transfer(p, 0, reverse, h, Heads);
        Matrix carry{};
        for (int t = L - 1; t >= 0; --t) {
            int x = reverse ? L - 1 - t : t;
            int pixel = (b * L + y) * L + x, site = pixel * Heads + h;
            int offset = reverse ? Heads : -Heads;
            Matrix previous = t ? horizontal[2 * (site + offset) + reverse] : Matrix{};
            Site local = prepare(p, pixel, h, Heads, basis);
            Pullback g = step_backward(transfer, local.axis[0], previous,
                                       local.write, carry + dh[2 * site + reverse]);
            WriteGradient write = pull_write(p, basis, pixel, h, Heads, g.source);
            carry = g.previous;
            if (!reverse) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    df[8 * site + 4 + j] = df[8 * site + j] + df[8 * site + 4 + j];
            }
            write_factors(df + 8 * site, g.factors, reverse);
            positive[site] = (reverse ? positive[site] : 0.f) + write.positive;
            gain[site] = (reverse ? gain[site] : 0.f) + write.gain;
            #pragma unroll
            for (int i = 0; i < 3; ++i)
                direction[3 * site + i] = (reverse ? direction[3 * site + i] : 0.f) + write.direction[i];
            d_basis = d_basis + write.basis;
            d_pole = d_pole + g.pole;
            d_weight = d_weight + g.weight;
        }
    }
    write_parameters(parameters + ((b * L + y) * Heads + h) * 24, d_basis, d_pole, d_weight);
}

}  // namespace

#define VERTICAL(L, H, C) \
extern "C" __global__ void compact_vertical_backward_##L##_##C( \
    const float* factors, const float* basis, const float* poles, const Matrix* horizontal, \
    const Packed* projected, Matrix* dh, float* df, float* parameters) { \
    __shared__ float history[(L / 7 + 7) * 8 * 32]; \
    vertical_backward<L, H, C>({nullptr, nullptr, nullptr, factors, basis, poles, nullptr}, \
                              horizontal, projected, dh, df, parameters, history); \
}
VERTICAL(56, 16, 0)
VERTICAL(56, 16, 1)
VERTICAL(28, 32, 0)
VERTICAL(28, 32, 1)
#undef VERTICAL

#define REPLAY(L, H) \
extern "C" __global__ void compact_horizontal_replay_##L( \
    const Packed* drive, const float* gain, const float* positive, const float* factors, \
    const float* basis, const float* poles, Matrix* horizontal) { \
    horizontal_replay<L, H>({drive, gain, positive, factors, basis, poles, nullptr}, horizontal); \
}
REPLAY(56, 16)
REPLAY(28, 32)
#undef REPLAY

#define HORIZONTAL(L, H) \
extern "C" __global__ void compact_horizontal_backward_##L( \
    const Packed* drive, const float* source_gain, const float* source_positive, \
    const float* factors, const float* basis, const float* poles, const Matrix* horizontal, \
    const Matrix* dh, float* direction, float* positive, float* gain, float* df, float* parameters) { \
    horizontal_backward<L, H>({drive, source_gain, source_positive, factors, basis, poles, nullptr}, \
                              horizontal, dh, direction, positive, gain, df, parameters); \
}
HORIZONTAL(56, 16)
HORIZONTAL(28, 32)
#undef HORIZONTAL
