#ifndef UNIFIED_GROUPED_NVRTC
#include "anchored_fullrank_observable.cu"
#endif

// Use the existing Hermitian readout and reduction on the pole mixer's layout.
// Each warp owns 32 contiguous poles of one channel.
namespace unified_grouped {
template <typename T>
struct alignas(4 * sizeof(T)) Directions {
    T values[4];
};

template <typename T, bool Backward, bool Residual = false>
__device__ void collapse_grouped(const float* fields, Weights weights, const T* dy, T* out,
                                 float* dx, float* partials, int pixels,
                                 const T* residual = nullptr, __nv_bfloat16* gemm_grad = nullptr) {
    constexpr int modes = 128;
    __shared__ float shared[4];
    int pole = threadIdx.x % 32, channel = threadIdx.x / 32;
    int mode = 4 * pole + channel;
    const Readout readout(weights, mode, modes);
    float partial[kParameters]{};
    constexpr int tile = Backward ? kPixelsPerBlock : (Residual ? 4 : 1);
    int first = int(blockIdx.x) * tile;
    int end = min(pixels, first + tile);
    for (int pixel = first; pixel < end; ++pixel) {
        int base = (channel * pixels + pixel) * 256 + pole;
        Complex states[4];
        #pragma unroll
        for (int dir = 0; dir < 4; ++dir) states[dir] = load(fields, base + dir * 64, 32);
        if constexpr (Residual) {
            int offset = (channel * 64 + pole) * pixels + pixel;
            const Directions<T>* directions = reinterpret_cast<const Directions<T>*>(residual);
            Directions<T> real = directions[offset], imag = directions[offset + 32 * pixels];
            #pragma unroll
            for (int dir = 0; dir < 4; ++dir) {
                states[dir] = states[dir] + Complex{float(real.values[dir]), float(imag.values[dir])};
            }
        }
        Complex q = readout.quadratic(states);
        float inv = softnorm_scale(q, modes, shared);
        int index = pixel * 2 * modes + mode;
        if constexpr (Backward) {
            Complex g = load(dy, index, modes);
            Complex qg = softnorm_backward(q, g, inv, modes, shared);
            Complex grads[4];
            readout.backward(states, grads, g, qg, partial);
            #pragma unroll
            for (int dir = 0; dir < 4; ++dir) {
                if constexpr (Residual) store(gemm_grad, base + dir * 64, 32, grads[dir]);
                else store(dx, base + dir * 64, 32, grads[dir]);
            }
        } else {
            store(out, index, modes, readout.linear(states) + q * inv);
        }
    }
    if constexpr (Backward) reduce_parameters(partials, partial, mode, modes);
}
}  // namespace unified_grouped

#define UNIFIED_GROUPED_COLLAPSE(T, B, NAME)                                       \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const float* fields, const float* ar, const float* ai, const float* re,         \
    const float* im, const T* dy, T* out, float* dx, float* partials, int pixels) { \
    unified_grouped::collapse_grouped<T, B>(fields, {ar, ai, re, im}, dy, out,      \
                                          dx, partials, pixels);                 \
}

#define UNIFIED_GROUPED_RESIDUAL(T, B, NAME)                                      \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const float* fields, const float* ar, const float* ai, const float* re,        \
    const float* im, const T* dy, T* out, float* dx, float* partials, int pixels,  \
    const T* residual, __nv_bfloat16* gemm_grad) {                                 \
    unified_grouped::collapse_grouped<T, B, true>(fields, {ar, ai, re, im}, dy,     \
                                                  out, dx, partials, pixels,     \
                                                  residual, gemm_grad);          \
}
