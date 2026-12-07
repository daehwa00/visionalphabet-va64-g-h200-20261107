#include <cuda_bf16.h>

namespace {

#if __CUDA_ARCH__ >= 900
using ElementOffset = long long;
#define WIDE_ELEMENT(value) static_cast<long long>(value)
#else
using ElementOffset = int;
#define WIDE_ELEMENT(value) (value)
#endif

constexpr int channels = 4;
constexpr int poles = 32;
constexpr int modes = channels * poles;
constexpr int directions = 4;
constexpr int tile_pixels = 64;
constexpr int base_coordinates = 48;
constexpr int squeeze_coordinates = 12;
constexpr int holomorphic = 8;
constexpr int normal = 16;

struct Complex {
    float re, im;
};

__device__ __forceinline__ Complex add(Complex a, Complex b) {
    return {a.re + b.re, a.im + b.im};
}

__device__ __forceinline__ Complex scale(Complex a, float b) {
    return {a.re * b, a.im * b};
}

__device__ __forceinline__ float dot(Complex a, Complex b) {
    return a.re * b.re + a.im * b.im;
}

__device__ __forceinline__ Complex mul(Complex a, Complex b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

__device__ __forceinline__ Complex conj(Complex a) {
    return {a.re, -a.im};
}

__device__ __forceinline__ float mean(float value) {
    #pragma unroll
    for (int offset = poles / 2; offset > 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value / poles;
}

__device__ __forceinline__ Complex weight(const float* w, int i, int j) {
    return {w[i * modes], w[j * modes]};
}

__device__ __forceinline__ float squeeze_weight(const float* w, int component, int d) {
    return w[(base_coordinates + component * directions + d) * modes];
}

__device__ __forceinline__ Complex squeeze(Complex z, const float* w, int d) {
    float c = squeeze_weight(w, 0, d);
    float sr = squeeze_weight(w, 1, d);
    float si = squeeze_weight(w, 2, d);
    return {(c + sr) * z.re + si * z.im, si * z.re + (c - sr) * z.im};
}

template<class T> __device__ __forceinline__ T store_scalar(float value);
template<> __device__ __forceinline__ float store_scalar(float value) { return value; }
template<> __device__ __forceinline__ __nv_bfloat16 store_scalar(float value) {
    return __float2bfloat16(value);
}

struct Exchange {
    float re[directions][channels][poles];
    float im[directions][channels][poles];

    __device__ __forceinline__ void store(int d, int g, int p, Complex value) {
        re[d][g][p] = value.re;
        im[d][g][p] = value.im;
    }

    __device__ __forceinline__ Complex load(int d, int g, int p) const {
        return {re[d][g][p], im[d][g][p]};
    }
};

__device__ __forceinline__ ElementOffset field_offset(ElementOffset pixel, ElementOffset pixels, int d, int g, int p,
                                            bool grouped) {
    return grouped ? ((g * pixels + pixel) * directions + d) * (2 * poles) + p
                   : (pixel * directions + d) * (2 * modes) + p * channels + g;
}

template<class T>
__device__ __forceinline__ void load_field(const T* x, int pixel, int pixels, int g, int p,
                                           bool grouped, Complex (&z)[directions], Exchange& shared) {
    int plane = grouped ? poles : modes;
    #pragma unroll
    for (int d = 0; d < directions; ++d) {
        auto offset = field_offset(pixel, pixels, d, g, p, grouped);
        z[d] = {static_cast<float>(x[offset]), static_cast<float>(x[offset + plane])};
        shared.store(d, g, p, z[d]);
    }
}

__device__ __forceinline__ void mix(Complex (&z)[directions], const Exchange& input,
                                    const float* w, int g, int p) {
    Complex correction[directions] = {};
    #pragma unroll
    for (int source = 0; source < channels; ++source) {
        Complex coefficient = conj(weight(w, source, channels + source));
        #pragma unroll
        for (int d = 0; d < directions; ++d)
            correction[d] = add(correction[d], mul(input.load(d, source, p), coefficient));
    }
    #pragma unroll
    for (int d = 0; d < directions; ++d)
        z[d] = add(z[d], correction[d]);
}

__device__ __forceinline__ Complex quadratic(const Complex (&z)[directions],
                                              const float* w) {
    Complex rows[directions];
    #pragma unroll
    for (int i = 0; i < directions; ++i) {
        Complex sum = {};
        #pragma unroll
        for (int j = 0; j < directions; ++j) {
            int index = i * directions + j;
            sum = add(sum, mul(weight(w, normal + index, normal + 16 + index), z[j]));
        }
        rows[i] = mul(conj(z[i]), sum);
    }
    return add(add(rows[0], rows[1]), add(rows[2], rows[3]));
}

__device__ __forceinline__ float inverse_rms(const Complex (&z)[directions], float epsilon) {
    float power = mean((dot(z[0], z[0]) + dot(z[1], z[1])) +
                       (dot(z[2], z[2]) + dot(z[3], z[3]))) / directions;
    return power > 0.0f ? rsqrtf(power + epsilon) : 0.0f;
}

template<class T>
__device__ __forceinline__ void forward(const T* x, const float* weights, int pixels, int grouped,
                                        float epsilon, float* y, Exchange& input) {
    int p = threadIdx.x % poles, g = threadIdx.x / poles;
    int pixel = blockIdx.x;
    const float* w = weights + threadIdx.x;
    Complex z[directions];
    load_field(x, pixel, pixels, g, p, grouped, z, input);
    __syncthreads();
    mix(z, input, w, g, p);
    #pragma unroll
    for (int d = 0; d < directions; ++d)
        z[d] = squeeze(z[d], w, d);

    Complex anchor = {};
    #pragma unroll
    for (int d = 0; d < directions; ++d)
        anchor = add(anchor, mul(conj(weight(w, holomorphic+d, holomorphic+4+d)), z[d]));
    Complex value = add(anchor, scale(quadratic(z, w), inverse_rms(z, epsilon)));
    auto index = WIDE_ELEMENT(pixel) * (2 * modes) + p * channels + g;
    y[index] = value.re;
    y[index + modes] = value.im;
}

template<class T, bool SharedMatrix=false>
__device__ __forceinline__ void backward(const T* x, const float* weights, const float* dy,
                                         int pixels, int grouped, float epsilon, T* dx,
                                         float* partial, Exchange& input, Exchange& grad, float* matrix_sums=nullptr) {
    constexpr int coordinates = base_coordinates + squeeze_coordinates;
    int p = threadIdx.x % poles, g = threadIdx.x / poles;
    const float* w = weights + threadIdx.x;
    float sums[SharedMatrix ? coordinates-32 : coordinates] = {};
    if constexpr (SharedMatrix)
        for(int k=0;k<32;++k) matrix_sums[k*modes+threadIdx.x]=0.f;
    auto acc=[&](int k) -> float& {
        if constexpr (SharedMatrix) {
            if(k>=normal && k<normal+32) return matrix_sums[(k-normal)*modes+threadIdx.x];
            return sums[k<normal ? k : k-32];
        } else return sums[k];
    };
    int first = blockIdx.x * tile_pixels;
    int last = min(pixels, first + tile_pixels);
    for (int pixel = first; pixel < last; ++pixel) {
        Complex z[directions], dz[directions];
        load_field(x, pixel, pixels, g, p, grouped, z, input);
        __syncthreads();
        mix(z, input, w, g, p);
        Complex unsqueezed[directions];
        #pragma unroll
        for (int d = 0; d < directions; ++d) {
            unsqueezed[d] = z[d];
            z[d] = squeeze(z[d], w, d);
        }

        auto index = WIDE_ELEMENT(pixel) * (2 * modes) + p * channels + g;
        Complex upstream = {dy[index], dy[index + modes]};
        float inv = inverse_rms(z, epsilon);
        Complex dq = scale(upstream, inv);
        float coupling = 0.0f;
        #pragma unroll
        for (int i = 0; i < directions; ++i) {
            Complex da = mul(z[i], conj(upstream));
            acc(holomorphic+i) += da.re;
            acc(holomorphic+4+i) += da.im;
            dz[i] = mul(weight(w, holomorphic+i, holomorphic+4+i), upstream);
        }
        #pragma unroll
        for (int i = 0; i < directions; ++i) {
            #pragma unroll
            for (int j = 0; j < directions; ++j) {
                int k = i * directions + j;
                Complex delta = mul(mul(z[i], conj(z[j])), dq);
                acc(normal+k) += delta.re;
                acc(normal+16+k) += delta.im;
                Complex c = mul(weight(w, normal+k, normal+16+k), conj(dq));
                Complex product = mul(c, z[j]);
                coupling += dot(z[i], product);
                dz[i] = add(dz[i], product);
                dz[j] = add(dz[j], mul(conj(c), z[i]));
            }
        }
        // dq already contains one inverse RMS. Reduce d(inv_rms)/dz
        // across all 32 pole lanes before applying the squeeze transpose.
        float d_power = -mean(coupling) * inv * inv / directions;
        #pragma unroll
        for (int d = 0; d < directions; ++d) {
            Complex state = unsqueezed[d];
            Complex delta = add(dz[d], scale(z[d], d_power));
            acc(base_coordinates + d) += dot(delta, state);
            acc(base_coordinates + directions + d) += dot(delta, {state.re, -state.im});
            acc(base_coordinates + 2 * directions + d) += dot(delta, {state.im, state.re});
            // The real two-by-two transform is symmetric.
            dz[d] = squeeze(delta, w, d);
            grad.store(d, g, p, dz[d]);
        }

        __syncthreads();
        // This lane owns the weights for output g. For dx it instead reads
        // the column for every output with g as the input coordinate.
        Complex correction[directions] = {};
        #pragma unroll
        for (int other = 0; other < channels; ++other) {
            Complex dw = {};
            const float* other_out = weights + other * poles + p;
            Complex c = weight(other_out, g, channels + g);
            #pragma unroll
            for (int d = 0; d < directions; ++d) {
                dw = add(dw, mul(input.load(d, other, p), conj(dz[d])));
                correction[d] = add(correction[d], mul(grad.load(d, other, p), c));
            }
            acc(other) += dw.re;
            acc(channels + other) += dw.im;
        }
        int plane = grouped ? poles : modes;
        #pragma unroll
        for (int d = 0; d < directions; ++d) {
            auto offset = field_offset(pixel, pixels, d, g, p, grouped);
            Complex result = add(dz[d], correction[d]);
            dx[offset] = store_scalar<T>(result.re);
            dx[offset + plane] = store_scalar<T>(result.im);
        }
        // Finish reading both exchanges before any warp overwrites them.
        __syncthreads();
    }
    // Store consecutive tiles next to one another for the deterministic warp reduction.
    float* out = partial + (threadIdx.x / 32 * gridDim.x + blockIdx.x) * 32 + threadIdx.x % 32;
    #pragma unroll
    for (int i = 0; i < coordinates; ++i)
        out[WIDE_ELEMENT(i) * gridDim.x * modes] = acc(i);
}

}  // namespace

#define ENTRYPOINTS(T, suffix)                                        \
extern "C" __global__ void r7cd_nosoftnorm_forward_##suffix(                               \
    const T* x, const float* w, int pixels, int grouped, float epsilon, float* y) {       \
    __shared__ Exchange input;                                                         \
    forward<T>(x, w, pixels, grouped, epsilon, y, input);                     \
}                                                                                      \
extern "C" __global__ void r7cd_nosoftnorm_backward_##suffix(                              \
    const T* x, const float* w, const float* dy, int pixels, int grouped, float epsilon, \
    T* dx, float* partial) {                                                            \
    __shared__ Exchange input, grad;                                                   \
    backward<T>(x, w, dy, pixels, grouped, epsilon, dx, partial, input, grad); \
}



ENTRYPOINTS(float, fp32)


ENTRYPOINTS(__nv_bfloat16, bf16)

// Each warp owns 32 consecutive coordinates and a fixed subset of the
// first-stage tiles. This order is independent of CTA scheduling.
extern "C" __global__ void r7cd_nosoftnorm_reduce(const float* partial, int tiles, int width, float* dw) {
    __shared__ float subtotals[8][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int index = blockIdx.x * 32 + lane;
    float value = 0;
    for (int tile = warp; tile < tiles; tile += 8)
        value += partial[(WIDE_ELEMENT(blockIdx.x) * tiles + tile) * 32 + lane];
    subtotals[warp][lane] = value;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int row = 1; row < 8; ++row)
            value += subtotals[row][lane];
        dw[index] = value;
    }
}

extern "C" __global__ void shared_rms_backward(const __nv_bfloat16* x, const float* w,
     const float* dy, int pixels, int grouped, float eps, __nv_bfloat16* dx, float* partial) {
    __shared__ Exchange input, grad;
    __shared__ float matrix_sums[32*modes];
    backward<__nv_bfloat16,true>(x,w,dy,pixels,grouped,eps,dx,partial,input,grad,matrix_sums);
}
