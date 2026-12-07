#include <cuda_bf16.h>

// A warp spans 32 modes at one pixel. Only RMS couples adjacent modes.
template<bool Rms>
__device__ float radius_stat(float value, int modes, float* shared) {
    if constexpr (Rms) {
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            value += __shfl_xor_sync(0xffffffff, value, offset);
        if (modes == 32)
            return value / 128;
        if (!(threadIdx.x % 32))
            shared[threadIdx.x / 32] = value;
        __syncthreads();
        float result = (shared[0] + shared[1]) / 256;
        __syncthreads();
        return result;
    } else {
        return value;
    }
}

template<class T, bool Rms, bool Backward>
__device__ void observable(const T* x, const float* w, const T* dy, T* out,
                           float* partials, int pixels, int modes, float epsilon) {
    __shared__ float scratch[2];
    const int mode = threadIdx.x;
    constexpr int tile = Backward ? 32 : 1;
    float dw[Backward ? 40 : 1] = {};
    for (int p = blockIdx.x * tile; p < pixels && p < (blockIdx.x + 1) * tile; ++p) {
        float u[4], v[4], tr[4], ti[4];
        float lr = 0, li = 0, qr = 0, qi = 0, energy = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int offset = (p * 4 + i) * 2 * modes + mode;
            u[i] = float(x[offset]);
            v[i] = float(x[offset + modes]);
            float a = w[i * modes + mode], b = w[(4 + i) * modes + mode];
            lr += a * u[i] + b * v[i];
            li += a * v[i] - b * u[i];
            energy += u[i] * u[i] + v[i] * v[i];
        }
        float power = radius_stat<Rms>(energy, modes, scratch) + epsilon;
        float inv = power > 0 ? rsqrtf(power) : 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            tr[i] = 0;
            ti[i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int offset = (8 + i * 4 + j) * modes + mode;
                float a = w[offset], b = w[offset + 16 * modes];
                tr[i] += a * u[j] - b * v[j];
                ti[i] += a * v[j] + b * u[j];
            }
            qr += u[i] * tr[i] + v[i] * ti[i];
            qi += u[i] * ti[i] - v[i] * tr[i];
        }
        int offset = p * 2 * modes + mode;
        if constexpr (!Backward) {
            out[offset] = T(lr + qr * inv);
            out[offset + modes] = T(li + qi * inv);
        } else {
            float gr = float(dy[offset]), gi = float(dy[offset + modes]);
            float radial = -radius_stat<Rms>((gr * qr + gi * qi) * inv * inv * inv, modes, scratch);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dw[i] += gr * u[i] + gi * v[i];
                dw[4 + i] += gr * v[i] - gi * u[i];
                float a = w[i * modes + mode], b = w[(4 + i) * modes + mode];
                float du = gr * a - gi * b + radial * u[i] + inv * (gr * tr[i] + gi * ti[i]);
                float dv = gr * b + gi * a + radial * v[i] + inv * (gr * ti[i] - gi * tr[i]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int t = (8 + j * 4 + i) * modes + mode;
                    float re = w[t], im = w[t + 16 * modes];
                    float dr = inv * (gr * u[j] - gi * v[j]);
                    float di = inv * (gr * v[j] + gi * u[j]);
                    du += dr * re + di * im;
                    dv += di * re - dr * im;
                    dw[8 + j * 4 + i] += dr * u[i] + di * v[i];
                    dw[24 + j * 4 + i] += di * u[i] - dr * v[i];
                }
                int field_offset = (p * 4 + i) * 2 * modes + mode;
                out[field_offset] = T(du);
                out[field_offset + modes] = T(dv);
            }
        }
    }
    if constexpr (Backward) {
        // Each CTA owns its partials. The final tensor reduction has a fixed order.
        #pragma unroll
        for (int i = 0; i < 40; ++i)
            partials[(blockIdx.x * 40 + i) * modes + mode] = dw[i];
    }
}

#define ENTRY(T, NAME, RMS)                                                                  \
extern "C" __global__ void early_f_##NAME(                                                    \
    const T* x, const float* w, T* y, int pixels, int modes, float epsilon) {                 \
    observable<T, RMS, false>(x, w, nullptr, y, nullptr, pixels, modes, epsilon);             \
}                                                                                             \
extern "C" __global__ void early_b_##NAME(                                                    \
    const T* x, const float* w, const T* dy, T* dx, float* part, int pixels, int modes,       \
    float epsilon) {                                                                          \
    observable<T, RMS, true>(x, w, dy, dx, part, pixels, modes, epsilon);                    \
}

ENTRY(float, fp32_local, false)
ENTRY(float, fp32_rms, true)
ENTRY(__nv_bfloat16, bf16_local, false)
ENTRY(__nv_bfloat16, bf16_rms, true)
