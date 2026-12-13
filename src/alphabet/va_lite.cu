#include <cuda_bf16.h>

namespace {

constexpr int channels = 4;
constexpr int poles = 32;
constexpr int modes = channels * poles;
constexpr int directions = 4;
constexpr int tile_pixels = 16;
constexpr int holomorphic = 0;
constexpr int normal = 8;
constexpr int coordinates = 40;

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

__device__ __forceinline__ Complex weight(const float* w, int i, int j) {
    return {w[i * modes], w[j * modes]};
}


template<class T> __device__ __forceinline__ T store_scalar(float value);
template<> __device__ __forceinline__ float store_scalar(float value) { return value; }
template<> __device__ __forceinline__ __nv_bfloat16 store_scalar(float value) {
    return __float2bfloat16(value);
}

__device__ __forceinline__ int field_offset(int pixel, int pixels, int d, int g, int p,
                                            bool grouped) {
    return grouped ? ((g * pixels + pixel) * directions + d) * (2 * poles) + p
                   : (pixel * directions + d) * (2 * modes) + p * channels + g;
}

template<class T>
__device__ __forceinline__ void load_field(const T* x, int pixel, int pixels, int g, int p,
                                           bool grouped, Complex (&z)[directions]) {
    int plane = grouped ? poles : modes;
    #pragma unroll
    for (int d = 0; d < directions; ++d) {
        int offset = field_offset(pixel, pixels, d, g, p, grouped);
        z[d] = {static_cast<float>(x[offset]), static_cast<float>(x[offset + plane])};
    }
}

__device__ __forceinline__ Complex paired_quadratic(const Complex (&z)[directions],const float* w){
 Complex result{};
 #pragma unroll
 for(int i=0;i<directions;i++){
  int diagonal=i*directions+i;float power=dot(z[i],z[i]);
  result=add(result,scale(weight(w,normal+diagonal,normal+16+diagonal),power));
  #pragma unroll
  for(int j=i+1;j<directions;j++){
   int a=i*directions+j,b=j*directions+i;
   Complex pair=mul(conj(z[i]),z[j]),u=weight(w,normal+a,normal+16+a),v=weight(w,normal+b,normal+16+b);
   result=add(result,{(u.re+v.re)*pair.re+(v.im-u.im)*pair.im,(u.im+v.im)*pair.re+(u.re-v.re)*pair.im});
  }
 }
 return result;
}

template<class T, class Output = float>
__device__ __forceinline__ void forward(const T* x, const float* weights, int pixels, int grouped,
                                        float epsilon, Output* y) {
    int p = threadIdx.x % poles, g = threadIdx.x / poles;
    int pixel = pixels - 1 - blockIdx.x;
    const float* w = weights + threadIdx.x;
    Complex z[directions];
    load_field(x, pixel, pixels, g, p, grouped, z);
    const Complex nr = paired_quadratic(z, w);
    Complex anchor{};
    #pragma unroll
    for (int d = 0; d < directions; ++d)
        anchor = add(anchor, mul(conj(weight(w, holomorphic+d, holomorphic+4+d)), z[d]));
    const Complex value = add(anchor, nr);
    int index = pixel * (2 * modes) + p * channels + g;
    y[index] = store_scalar<Output>(value.re);
    y[index + modes] = store_scalar<Output>(value.im);
}

template<class T, class Output = float>
__device__ __forceinline__ void backward(const T* x, const float* weights, const Output* dy,
                                         int pixels, int grouped, float epsilon, T* dx,
                                         float* partial) {
    int p = threadIdx.x % poles, g = threadIdx.x / poles;
    const float* w = weights + threadIdx.x;
    float sums[coordinates] = {};
    const int tile = pixels >= 16384 ? 64 : pixels >= 4096 ? 32 : tile_pixels;
    int first = blockIdx.x * tile;
    int last = min(pixels, first + tile);
    for (int pixel = first; pixel < last; ++pixel) {
        Complex z[directions], dz[directions];
        load_field(x, pixel, pixels, g, p, grouped, z);
        int index = pixel * (2 * modes) + p * channels + g;
        Complex upstream = {dy[index], dy[index + modes]};
        const Complex dq = upstream;
        #pragma unroll
        for (int i = 0; i < directions; ++i) {
            Complex da = mul(z[i], conj(upstream));
            sums[holomorphic+i] += da.re;
            sums[holomorphic+4+i] += da.im;
            dz[i] = mul(weight(w, holomorphic+i, holomorphic+4+i), upstream);
        }
        #pragma unroll
        for (int i=0; i<directions; ++i) {
            const int diagonal=i*directions+i;
            const float power=dot(z[i],z[i]);
            sums[normal+diagonal] += power*dq.re;
            sums[normal+16+diagonal] += power*dq.im;
            const Complex d=weight(w,normal+diagonal,normal+16+diagonal);
            dz[i]=add(dz[i],scale(z[i],2.f*dot(d,dq)));
            #pragma unroll
            for (int j=i+1; j<directions; ++j) {
                const int ij=i*directions+j, ji=j*directions+i;
                const Complex pair=mul(z[i],conj(z[j]));
                const Complex du=mul(pair,dq), dl=mul(conj(pair),dq);
                sums[normal+ij] += du.re;
                sums[normal+16+ij] += du.im;
                sums[normal+ji] += dl.re;
                sums[normal+16+ji] += dl.im;
                const Complex upper=weight(w,normal+ij,normal+16+ij);
                const Complex lower=weight(w,normal+ji,normal+16+ji);
                const Complex grad=add(mul(upper,conj(dq)),conj(mul(lower,conj(dq))));
                dz[i]=add(dz[i],mul(grad,z[j]));
                dz[j]=add(dz[j],mul(conj(grad),z[i]));
            }
        }
        int plane = grouped ? poles : modes;
        #pragma unroll
        for (int d = 0; d < directions; ++d) {
            int offset = field_offset(pixel, pixels, d, g, p, grouped);
            Complex result = dz[d];
            dx[offset] = store_scalar<T>(result.re);
            dx[offset + plane] = store_scalar<T>(result.im);
        }
    }
    float* out = partial + blockIdx.x * coordinates * modes + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < coordinates; ++i)
        out[i * modes] = sums[i];
}

}  // namespace

#define ENTRYPOINTS(T, suffix, label) \
extern "C" __global__ void bdg_forward_##label##_##suffix(                               \
    const T* x, const float* w, int pixels, int grouped, float epsilon, float* y) {       \
    forward<T>(x, w, pixels, grouped, epsilon, y);             \
}                                                                                      \
extern "C" __global__ void bdg_backward_##label##_##suffix(                              \
    const T* x, const float* w, const float* dy, int pixels, int grouped, float epsilon, \
    T* dx, float* partial) {                                                            \
    backward<T>(x, w, dy, pixels, grouped, epsilon, dx, partial); \
}

ENTRYPOINTS(float, fp32, lite_polynomial)
ENTRYPOINTS(__nv_bfloat16, bf16, lite_polynomial)

extern "C" __global__ void bdg_forward_lite_polynomial_native_bf16(
    const __nv_bfloat16* x, const float* w, int pixels, int grouped, float epsilon, __nv_bfloat16* y) {
    forward<__nv_bfloat16>(x,w,pixels,grouped,epsilon,y);
}

extern "C" __global__ void bdg_backward_lite_polynomial_native_bf16(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, const __nv_bfloat16* __restrict__ dy, int pixels, int grouped,
    float epsilon, __nv_bfloat16* __restrict__ dx, float* __restrict__ partial) {
    backward<__nv_bfloat16>(
        x,w,dy,pixels,grouped,epsilon,dx,partial);
}

// Fix the field layout at compilation when the four paths are grouped.
// The generic entry above still handles ungrouped input.
extern "C" __global__ void bdg_backward_lite_polynomial_grouped_native_bf16(
    const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, const __nv_bfloat16* __restrict__ dy, int pixels, int grouped,
    float epsilon, __nv_bfloat16* __restrict__ dx, float* __restrict__ partial) {
    backward<__nv_bfloat16>(
        x,w,dy,pixels,1,epsilon,dx,partial);
}

// Each warp owns 32 consecutive coordinates and a fixed subset of the
// first-stage tiles. This order is independent of CTA scheduling.
extern "C" __global__ void bdg_lite_reduce(const float* partial, int tiles, int width, float* dw) {
    __shared__ float subtotals[8][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int index = blockIdx.x * 32 + lane;
    float value = 0;
    for (int tile = warp; tile < tiles; tile += 8)
        value += partial[tile * width + index];
    subtotals[warp][lane] = value;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int row = 1; row < 8; ++row)
            value += subtotals[row][lane];
        dw[index] = value;
    }
}
