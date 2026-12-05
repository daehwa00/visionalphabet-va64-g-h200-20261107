#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {

struct Complex {
    float r, i;
};

__device__ Complex operator+(Complex a, Complex b) {
    return {__fadd_rn(a.r, b.r), __fadd_rn(a.i, b.i)};
}

__device__ Complex operator*(Complex a, Complex b) {
    return {__fsub_rn(__fmul_rn(a.r, b.r), __fmul_rn(a.i, b.i)),
            __fadd_rn(__fmul_rn(a.r, b.i), __fmul_rn(a.i, b.r))};
}

__device__ Complex operator*(Complex a, float b) { return {a.r * b, a.i * b}; }
__device__ Complex conj(Complex a) { return {a.r, -a.i}; }

template <typename T>
__device__ Complex load(const T* data, int index, int stride) {
    return {float(data[index]), float(data[index + stride])};
}

template <typename T>
__device__ void store(T* data, int index, int stride, Complex value) {
    data[index] = T(value.r);
    data[index + stride] = T(value.i);
}

template <typename T>
__device__ Complex round_state(Complex value) {
    return {float(T(value.r)), float(T(value.i))};
}

constexpr int kParameters = 40;
constexpr int kStripes = 64;
constexpr int kPixelsPerBlock = 16;

struct Weights {
    const float *ar, *ai, *ore, *oim;
};

struct Pair {
    Complex h, k;
};

struct Readout {
    Complex anchor[4];
    Complex diagonal[4];
    Pair off_diagonal[6];

    __device__ Readout(Weights weights, int mode, int modes) {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            anchor[a] = {weights.ar[a * modes + mode], weights.ai[a * modes + mode]};
            const int diag = mode * 16 + 5 * a;
            diagonal[a] = {weights.ore[diag], weights.oim[diag]};
        }
        int pair = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a + 1; b < 4; ++b, ++pair) {
                const int ab = mode * 16 + 4 * a + b, ba = mode * 16 + 4 * b + a;
                const Complex plus = {weights.ore[ab], weights.oim[ab]};
                const Complex minus = {weights.ore[ba], -weights.oim[ba]};
                off_diagonal[pair] = {
                    plus * 0.5f + minus * 0.5f,
                    (plus * 0.5f + minus * -0.5f) * Complex{0, -1},
                };
            }
        }
    }

    __device__ Complex quadratic(const Complex (&psi)[4]) const {
        Complex value{};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const float power = psi[a].r * psi[a].r + psi[a].i * psi[a].i;
            value = value + diagonal[a] * power;
        }
        int pair = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a + 1; b < 4; ++b, ++pair) {
                const Complex cross = conj(psi[a]) * psi[b];
                const Pair p = off_diagonal[pair];
                value = value + Complex{(p.h * cross).r, (p.k * cross).r} * 2.0f;
            }
        }
        return value;
    }

    __device__ Complex linear(const Complex (&psi)[4]) const {
        Complex result = conj(anchor[0]) * psi[0];
        #pragma unroll
        for (int a = 1; a < 4; ++a)
            result = result + conj(anchor[a]) * psi[a];
        return result;
    }

    __device__ void backward(const Complex (&psi)[4], Complex (&grad)[4],
                             Complex g, Complex qg, float (&partial)[kParameters]) const {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const float diag = qg.r * diagonal[a].r + qg.i * diagonal[a].i;
            grad[a] = anchor[a] * g + psi[a] * (2 * diag);
            const Complex da = conj(g) * psi[a];
            partial[32 + a] += da.r;
            partial[36 + a] += da.i;
            const float power = psi[a].r * psi[a].r + psi[a].i * psi[a].i;
            partial[5 * a] += qg.r * power;
            partial[16 + 5 * a] += qg.i * power;
        }
        int pair = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a + 1; b < 4; ++b, ++pair) {
                const Pair p = off_diagonal[pair];
                const Complex c = p.h * qg.r + p.k * qg.i;
                grad[a] = grad[a] + (c * psi[b]) * 2;
                grad[b] = grad[b] + (conj(c) * psi[a]) * 2;
                const Complex cross = conj(psi[a]) * psi[b];
                const Complex upper = conj(cross) * qg;
                const Complex lower = cross * qg;
                partial[4 * a + b] += upper.r;
                partial[16 + 4 * a + b] += upper.i;
                partial[4 * b + a] += lower.r;
                partial[16 + 4 * b + a] += lower.i;
            }
        }
    }
};

__device__ float warp_sum(float value) {
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffff, value, stride);
    return value;
}

__device__ float block_sum(float value, float* shared) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0)
        shared[warp] = value;
    __syncthreads();
    float result = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
        if (32 * w < blockDim.x)
            result += shared[w];
    __syncthreads();
    return result;
}

__device__ float softnorm_scale(Complex q, int modes, float* shared) {
    return rsqrtf(1 + block_sum(q.r * q.r + q.i * q.i, shared) / modes);
}

__device__ Complex softnorm_backward(Complex q, Complex g, float inv, int modes, float* shared) {
    const float dot = block_sum(g.r * q.r + g.i * q.i, shared);
    return g * inv + q * (-dot * inv * inv * inv / modes);
}

__device__ void reduce_parameters(
    float* partials, const float (&values)[kParameters], int mode, int modes
) {
    const int offset = ((blockIdx.x % kStripes) * kParameters) * modes + mode;
    #pragma unroll
    for (int i = 0; i < kParameters; ++i)
        atomicAdd(partials + offset + i * modes, values[i]);
}

template <bool Backward>
__device__ void collapse(const float* input, Weights weights, const float* upstream,
                         float* output, float* partials, int pixels, int modes) {
    __shared__ float shared[4];
    const int mode = threadIdx.x;
    const bool active = mode < modes;
    const Readout readout(weights, active ? mode : 0, modes);
    float partial[kParameters]{};
    const int first = int(blockIdx.x) * (Backward ? kPixelsPerBlock : 1);
    const int end = min(pixels, first + (Backward ? kPixelsPerBlock : 1));
    for (int pixel = first; pixel < end; ++pixel) {
        Complex states[4]{};
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            if (active)
                states[a] = load(input, (pixel * 4 + a) * 2 * modes + mode, modes);
        const Complex q = readout.quadratic(states);
        const float inverse = softnorm_scale(q, modes, shared);
        if constexpr (Backward) {
            const Complex g = active ? load(upstream, pixel * 2 * modes + mode, modes) : Complex{};
            const Complex qg = softnorm_backward(q, g, inverse, modes, shared);
            Complex grad[4];
            readout.backward(states, grad, g, qg, partial);
            #pragma unroll
            for (int a = 0; a < 4; ++a)
                if (active)
                    store(output, (pixel * 4 + a) * 2 * modes + mode, modes, grad[a]);
        } else if (active) {
            store(output, pixel * 2 * modes + mode, modes, readout.linear(states) + q * inverse);
        }
    }
    if constexpr (Backward)
        if (active)
            reduce_parameters(partials, partial, mode, modes);
}

struct Pole {
    const float *ar, *ai, *gr, *gi;
};

struct Gain {
    const float *x, *y, *global;
    float epsilon;
    int kind;
};

struct Line {
    int b, x, plane, height, width, modes, mode;
    __device__ int offset(int row) const { return ((b * height + row) * width + x) * modes + mode; }
};

__device__ float inverse_gain(Gain gain, Line line, int row, int slot) {
    if (gain.kind == 1)
        return gain.global[line.mode];
    const int x = (slot / 2) * line.width + line.x;
    const int y = (slot % 2) * line.height + row;
    return rsqrtf(fmaxf(gain.x[x * line.modes + line.mode] *
                       gain.y[y * line.modes + line.mode], gain.epsilon));
}

template <typename T>
__device__ void grid_forward(const T* input, Pole pole, Gain gain, T* output,
                             int batch, int height, int width, int modes) {
    const int mode = blockIdx.y * blockDim.x + threadIdx.x;
    if (mode >= modes)
        return;
    const Line line = {int(blockIdx.x) / width, int(blockIdx.x) % width,
                       batch * height * width * modes, height, width, modes, mode};
    const Complex a = {pole.ar[mode], pole.ai[mode]};
    const Complex g = {pole.gr[mode], pole.gi[mode]};
    #pragma unroll
    for (int rev = 0; rev < 2; ++rev) {
        const Complex ar = rev ? conj(a) : a, gr = rev ? conj(g) : g;
        Complex first{}, second{};
        for (int t = 0; t < height; ++t) {
            const int y = rev ? height - 1 - t : t;
            const int index = line.offset(y), packed = 8 * (index - mode) + mode;
            first = ar * first + gr * load(input, index, line.plane);
            second = ar * second + gr * load(input, index + 2 * line.plane, line.plane);
            store(output, packed + rev * 2 * modes, modes, first * inverse_gain(gain, line, y, rev));
            store(output, packed + (2 + rev) * 2 * modes, modes,
                  second * inverse_gain(gain, line, y, 2 + rev));
        }
    }
}

template <typename T, bool Direct, bool Backward>
__device__ void scan_tile(const T* input, Pole pole, Gain gain, Weights weights,
                         const T* upstream, const float* direct_upstream, T* output,
                         float* collapsed, float* pole_parts, float* param_parts,
                         int batch, int height, int width, int modes) {
    // Each lane owns one mode for a physical column. Raw recurrent states and
    // the direct epilogue's four adjoints only occupy per-CTA shared memory.
    extern __shared__ Complex scratch[];
    __shared__ float reduction[4];
    const int lane = threadIdx.x, lanes = blockDim.x;
    const int mode = Direct ? lane : blockIdx.y * lanes + lane;
    const Line line = {int(blockIdx.x) / width, int(blockIdx.x) % width,
                       batch * height * width * modes, height, width, modes, mode};
    const bool active = mode < modes;
    if constexpr (!Direct)
        if (!active)
            return;
    const Complex a = active ? Complex{pole.ar[mode], pole.ai[mode]} : Complex{};
    const Complex g = active ? Complex{pole.gr[mode], pole.gi[mode]} : Complex{};
    auto state = [&](int slot, int row) -> Complex& {
        return scratch[(slot * height + row) * lanes + lane];
    };
    // The reference casts each directional adjoint to the scan storage
    // dtype before applying inverse gain. Store that rounded value in SRAM.
    T* adjoints = reinterpret_cast<T*>(scratch + 4 * height * lanes);
    auto adjoint_index = [&](int slot, int row) {
        return (slot * height + row) * 2 * lanes + lane;
    };

    #pragma unroll
    for (int rev = 0; rev < 2; ++rev) {
        const Complex ar = rev ? conj(a) : a, gr = rev ? conj(g) : g;
        Complex first{}, second{};
        for (int t = 0; t < height; ++t) {
            const int y = rev ? height - 1 - t : t;
            if (active) {
                const int offset = line.offset(y);
                first = ar * first + gr * load(input, offset, line.plane);
                second = ar * second + gr * load(input, offset + 2 * line.plane, line.plane);
            }
            state(rev, y) = first;
            state(2 + rev, y) = second;
        }
    }
    if constexpr (Direct) {
        const Readout readout(weights, active ? mode : 0, modes);
        float partial[kParameters]{};
        for (int y = 0; y < height; ++y) {
            Complex states[4]{};
            #pragma unroll
            for (int slot = 0; slot < 4; ++slot)
                if (active)
                    states[slot] = round_state<T>(state(slot, y) * inverse_gain(gain, line, y, slot));
            const Complex q = readout.quadratic(states);
            const float inv = softnorm_scale(q, modes, reduction);
            const int packed = 2 * (line.offset(y) - mode) + mode;
            if constexpr (Backward) {
                const Complex dy = active ? load(direct_upstream, packed, modes) : Complex{};
                const Complex qg = softnorm_backward(q, dy, inv, modes, reduction);
                Complex grad[4];
                readout.backward(states, grad, dy, qg, partial);
                #pragma unroll
                for (int slot = 0; slot < 4; ++slot)
                    if (active)
                        store(adjoints, adjoint_index(slot, y), lanes, grad[slot]);
            } else if (active) {
                store(collapsed, packed, modes, readout.linear(states) + q * inv);
            }
        }
        if constexpr (Backward)
            if (active)
                reduce_parameters(param_parts, partial, mode, modes);
    }
    if constexpr (Backward) {
        if (!active)
            return;
        Complex da{}, dg{};
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            #pragma unroll
            for (int rev = 0; rev < 2; ++rev) {
                Complex carry{}, line_da{}, line_dg{};
                const int slot = 2 * side + rev;
                const Complex ar = rev ? a : conj(a), gr = rev ? g : conj(g);
                for (int t = 0; t < height; ++t) {
                    const int y = rev ? t : height - 1 - t;
                    const int prev = rev ? y + 1 : y - 1;
                    const int index = line.offset(y) + 2 * side * line.plane;
                    Complex grad;
                    if constexpr (Direct)
                        grad = load(adjoints, adjoint_index(slot, y), lanes)
                            * inverse_gain(gain, line, y, slot);
                    else
                        grad = load(upstream, 8 * (line.offset(y) - mode) + slot * 2 * modes + mode,
                                    modes) * inverse_gain(gain, line, y, slot);
                    carry = grad + ar * carry;
                    if (prev >= 0 && prev < height)
                        line_da = line_da + carry * conj(state(slot, prev));
                    line_dg = line_dg + carry * conj(load(input, index, line.plane));
                    const Complex dx = gr * carry;
                    // Save the first direction in scratch to avoid a low-precision round trip.
                    if (rev == 0)
                        state(slot, y) = dx;
                    else
                        store(output, index, line.plane, dx + state(slot - 1, y));
                }
                da = da + (rev ? conj(line_da) : line_da);
                dg = dg + (rev ? conj(line_dg) : line_dg);
            }
        }
        const int pos = blockIdx.x * 4 * modes + mode;
        store(pole_parts, pos, modes, da);
        store(pole_parts, pos + 2 * modes, modes, dg);
    }
}

}  // namespace

extern "C" __global__ void observable_forward(
    const float* input, const float* ar, const float* ai, const float* ore, const float* oim,
    int pixels, int modes, float* output
) {
    collapse<false>(input, {ar, ai, ore, oim}, nullptr, output, nullptr, pixels, modes);
}

extern "C" __global__ void observable_backward(
    const float* input, const float* ar, const float* ai, const float* ore, const float* oim,
    int pixels, int modes, const float* dy, float* dx, float* partials
) {
    collapse<true>(input, {ar, ai, ore, oim}, dy, dx, partials, pixels, modes);
}

#define DEFINE_SCAN(T, tag) \
extern "C" __global__ void grid_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, T* output \
) { grid_forward(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, output, b, h, w, m); } \
extern "C" __global__ void grid_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, const T* dy, T* output, float* poles \
) { scan_tile<T, false, true>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, {}, dy, \
                              nullptr, output, nullptr, poles, nullptr, b, h, w, m); } \
extern "C" __global__ void direct_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, const float* wr, const float* wi, \
    const float* ore, const float* oim, float* output \
) { scan_tile<T, true, false>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                               {wr, wi, ore, oim}, nullptr, nullptr, nullptr, output, \
                               nullptr, nullptr, b, h, w, m); } \
extern "C" __global__ void direct_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* dy, T* output, float* poles, float* partials \
) { scan_tile<T, true, true>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                              {wr, wi, ore, oim}, nullptr, dy, output, nullptr, \
                              poles, partials, b, h, w, m); }

DEFINE_SCAN(float, fp32)
DEFINE_SCAN(__nv_bfloat16, bf16)
DEFINE_SCAN(__half, fp16)
