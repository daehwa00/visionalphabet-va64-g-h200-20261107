// Scalar complex wavefront for the Born-Write recurrence.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>

namespace {

template<class T> struct Complex {
    T re, im;
    __device__ Complex operator+(Complex z) const { return {re + z.re, im + z.im}; }
    __device__ Complex operator-(Complex z) const { return {re - z.re, im - z.im}; }
    __device__ Complex operator*(Complex z) const {
        return {re * z.re - im * z.im, re * z.im + im * z.re};
    }
    __device__ Complex operator*(T a) const { return {re * a, im * a}; }
    __device__ Complex conj() const { return {re, -im}; }
    __device__ T dot(Complex z) const { return re * z.re + im * z.im; }
};

template<class T> struct Measurement {
    Complex<T> m, v;
    T inverse_m, inverse_u, overlap;
};

template<class T>
__device__ Measurement<T> measure(Complex<T> p, Complex<T> u, Complex<T> phase, T tau) {
    const T inverse_m = rsqrt(tau * tau + p.dot(p));
    const T inverse_u = rsqrt(T(1) + u.dot(u));
    const auto m = p * inverse_m;
    const auto v = (phase * u) * inverse_u;
    return {m, v, inverse_m, inverse_u, m.dot(v)};
}

template<int Mode, class T>
__device__ Complex<T> write(Complex<T> p, Complex<T> u, Complex<T> phase, T b, T d, T tau) {
    if constexpr (Mode == 0) return u;
    const auto a = measure(p, u, phase, tau);
    const auto scaled = u * (T(1) + b * a.overlap);
    if constexpr (Mode == 1) return scaled;
    return scaled + a.m * (d * tau * a.overlap);
}

template<class T> __device__ T from_storage(T value) { return value; }
__device__ float from_storage(__nv_bfloat16 value) { return __bfloat162float(value); }

template<class T, class S>
__device__ Complex<T> read_plane(const S* plane, int row, int col, int n) {
    if (row < 0 || row >= n || col < 0 || col >= n) return {};
    const int index = 2 * (row * n + col);
    return {from_storage(plane[index]), from_storage(plane[index + 1])};
}

template<class T, class S>
__device__ void write_plane(S* plane, int row, int col, int n, Complex<T> value) {
    const int index = 2 * (row * n + col);
    plane[index] = static_cast<S>(value.re);
    plane[index + 1] = static_cast<S>(value.im);
}

template<class T>
__device__ void atomic_complex(Complex<T>* pointer, Complex<T> value) {
    atomicAdd(&pointer->re, value.re);
    atomicAdd(&pointer->im, value.im);
}

template<class T>
__device__ T warp_sum(T value) {
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

template<class T>
__device__ void atomic_warp_complex(Complex<T>* pointer, Complex<T> value) {
    const Complex<T> sum = {warp_sum(value.re), warp_sum(value.im)};
    if (threadIdx.x % 32 == 0) atomic_complex(pointer, sum);
}

template<class T>
__device__ void atomic_warp_scalar(T* pointer, T value) {
    const T sum = warp_sum(value);
    if (threadIdx.x % 32 == 0) atomicAdd(pointer, sum);
}

template<class T> struct Parameters {
    Complex<T> x, y, weight;
};

template<class T> struct Control {
    T b, d, phi, tau;
};

template<class T>
__device__ int image_pixel(int image, int row, int col, int q, int n, int head, int heads) {
    const int y = q & 2 ? n - 1 - row : row;
    const int x = q & 1 ? n - 1 - col : col;
    return ((image * n + y) * n + x) * heads + head;
}

template<class T, class S, int N, int Q, int Mode, bool Crop, bool Backward>
__global__ void scan(
    const Complex<T>* input, const Parameters<T>* poles, const Control<T>* controls,
    Complex<T>* output, const Complex<T>* upstream, Complex<T>* grad_input,
    Parameters<T>* grad_poles, Control<T>* grad_controls, int heads
) {
    constexpr int GroupThreads = (N + 31) / 32 * 32;
    constexpr int M = Crop ? N / 2 : N;
    const int group = threadIdx.x / GroupThreads;
    const int row = threadIdx.x % GroupThreads;
    const int quad = blockIdx.y * Q + group;
    const int image = blockIdx.x / heads;
    const int head = blockIdx.x % heads;
    const auto [alpha_x, alpha_y, w] = poles[head * 4 + quad];
    auto [b, d, phi, tau] = controls[head];
    if constexpr (Mode < 2) d = T(0);
    const Complex<T> phase = Mode == 3 ? Complex<T>{T(1), T(0)} : Complex<T>{cos(phi), sin(phi)};
    const auto xy = alpha_x * alpha_y;
    extern __shared__ __align__(16) unsigned char bytes[];
    auto* const ring = reinterpret_cast<Complex<T>*>(bytes) + group * 2 * N;
    S* plane = nullptr;
    if constexpr (Backward)
        plane = reinterpret_cast<S*>(bytes + Q * 2 * N * sizeof(Complex<T>))
              + group * 2 * N * N;

    for (int k = 0; k < 2 * N - 1; ++k) {
        const int col = k - row;
        const bool live = row < N && col >= 0 && col < N;
        const int prev = ((k + 1) & 1) * N;
        const int current = (k & 1) * N;
        Complex<T> state{};
        if (live) {
            const auto left = col > 0 ? ring[prev + row] : Complex<T>{};
            const auto top = row > 0 ? ring[prev + row - 1] : Complex<T>{};
            const auto corner = row > 0 && col > 0 ? ring[current + row - 1] : Complex<T>{};
            const auto p = alpha_x * left + alpha_y * top - xy * corner;
            const int index = image_pixel<T>(image, row, col, quad, N, head, heads);
            state = p + w * write<Mode>(p, input[index], phase, b, d, tau);
            if constexpr (Backward) {
                write_plane(plane, row, col, N, state);
            } else {
                if (!Crop || ((row & 1) && (col & 1))) {
                    const int o = image_pixel<T>(image, Crop ? row / 2 : row, Crop ? col / 2 : col,
                                                 quad, M, head, heads);
                    output[o * 4 + quad] = state;
                }
            }
        }
        __syncthreads();
        if (live) ring[current + row] = state;
        __syncthreads();
    }

    if constexpr (Backward) {
        Parameters<T> gp{};
        Control<T> gc{};
        for (int k = 2 * N - 2; k >= 0; --k) {
            const int col = k - row;
            const bool live = row < N && col >= 0 && col < N;
            const int next = ((k + 1) & 1) * N;
            const int current = (k & 1) * N;
            Complex<T> grad_p{};
            if (live) {
                const int index = image_pixel<T>(image, row, col, quad, N, head, heads);
                Complex<T> g{};
                if (!Crop || ((row & 1) && (col & 1))) {
                    const int o = image_pixel<T>(image, Crop ? row / 2 : row, Crop ? col / 2 : col,
                                                 quad, M, head, heads);
                    g = upstream[o * 4 + quad];
                }
                if (col + 1 < N) g = g + alpha_x.conj() * ring[next + row];
                if (row + 1 < N) g = g + alpha_y.conj() * ring[next + row + 1];
                if (row + 1 < N && col + 1 < N) g = g - xy.conj() * ring[current + row + 1];
                const auto left = read_plane<T>(plane, row, col - 1, N);
                const auto top = read_plane<T>(plane, row - 1, col, N);
                const auto corner = read_plane<T>(plane, row - 1, col - 1, N);
                const auto u = input[index];
                const auto qj = w.conj() * g;
                Complex<T> grad_u = qj, j = u;
                grad_p = g;
                if constexpr (Mode != 0) {
                    const auto p = alpha_x * left + alpha_y * top - xy * corner;
                    const auto a = measure(p, u, phase, tau);
                    const T scale = T(1) + b * a.overlap;
                    const T grad_c = qj.dot(u * b + a.m * (d * tau));
                    const auto grad_m = a.v * grad_c + qj * (d * tau * a.overlap);
                    const auto aligned = phase.conj() * a.m;
                    const auto unit_u = u * a.inverse_u;
                    grad_p = g + (grad_m - a.m * a.m.dot(grad_m)) * a.inverse_m;
                    grad_u = qj * scale
                           + (aligned - unit_u * unit_u.dot(aligned)) * (grad_c * a.inverse_u);
                    gc.b += a.overlap * qj.dot(u);
                    if constexpr (Mode >= 2) gc.d += tau * a.overlap * qj.dot(a.m);
                    if constexpr (Mode != 3) gc.phi += grad_c * a.m.dot({-a.v.im, a.v.re});
                    gc.tau += d * a.overlap * qj.dot(a.m)
                            - tau * a.inverse_m * a.inverse_m * a.m.dot(grad_m);
                    j = u * scale;
                    if constexpr (Mode >= 2) j = j + a.m * (d * tau * a.overlap);
                }
                gp.x = gp.x + (left - alpha_y * corner).conj() * grad_p;
                gp.y = gp.y + (top - alpha_x * corner).conj() * grad_p;
                gp.weight = gp.weight + j.conj() * g;
                atomic_complex(grad_input + index, grad_u);
            }
            __syncthreads();
            if (live) ring[current + row] = grad_p;
            __syncthreads();
        }
        auto* const pg = grad_poles + head * 4 + quad;
        atomic_warp_complex(&pg->x, gp.x);
        atomic_warp_complex(&pg->y, gp.y);
        atomic_warp_complex(&pg->weight, gp.weight);
        if constexpr (Mode != 0) {
            auto* const cg = grad_controls + head;
            atomic_warp_scalar(&cg->b, gc.b);
            if constexpr (Mode >= 2) atomic_warp_scalar(&cg->d, gc.d);
            if constexpr (Mode != 3) atomic_warp_scalar(&cg->phi, gc.phi);
            atomic_warp_scalar(&cg->tau, gc.tau);
        }
    }
}

template<class T, class S, int N, int Mode, bool Crop, bool Backward>
cudaError_t launch(const void* u, const void* poles, const void* controls, void* out,
                   const void* g, void* gu, void* gp, void* gc,
                   int images, int heads, cudaStream_t stream) {
    constexpr int Q = Backward && N == 56 && sizeof(S) > 2 ? 1 : 4;
    constexpr int threads = Q * ((N + 31) / 32) * 32;
    constexpr int shared = Q * (2 * N * sizeof(Complex<T>) + (Backward ? 2 * N * N * sizeof(S) : 0));
    auto implementation = scan<T, S, N, Q, Mode, Crop, Backward>;
    if constexpr (shared > 48 * 1024) {
        const auto status = cudaFuncSetAttribute(implementation, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
        if (status != cudaSuccess) return status;
    }
    implementation<<<dim3(images * heads, 4 / Q), threads, shared, stream>>>(
        static_cast<const Complex<T>*>(u), static_cast<const Parameters<T>*>(poles),
        static_cast<const Control<T>*>(controls), static_cast<Complex<T>*>(out),
        static_cast<const Complex<T>*>(g), static_cast<Complex<T>*>(gu),
        static_cast<Parameters<T>*>(gp), static_cast<Control<T>*>(gc), heads);
    return cudaGetLastError();
}

template<class T, class S, int N, int Mode>
cudaError_t configure(const void* u, const void* p, const void* c, void* o, const void* g,
                      void* gu, void* gp, void* gc, int b, int h, bool crop, cudaStream_t stream) {
    if (g) {
        if (crop) return launch<T, S, N, Mode, true, true>(u,p,c,o,g,gu,gp,gc,b,h,stream);
        return launch<T, S, N, Mode, false, true>(u,p,c,o,g,gu,gp,gc,b,h,stream);
    }
    if (crop) return launch<T, T, N, Mode, true, false>(u,p,c,o,g,gu,gp,gc,b,h,stream);
    return launch<T, T, N, Mode, false, false>(u,p,c,o,g,gu,gp,gc,b,h,stream);
}

template<class T, class S, int N>
cudaError_t select_mode(const void* u, const void* p, const void* c, void* o, const void* g,
                        void* gu, void* gp, void* gc, int b, int h, bool crop, int mode, cudaStream_t stream) {
    switch (mode) {
        case 0: return configure<T, S, N, 0>(u,p,c,o,g,gu,gp,gc,b,h,crop,stream);
        case 1: return configure<T, S, N, 1>(u,p,c,o,g,gu,gp,gc,b,h,crop,stream);
        case 2: return configure<T, S, N, 2>(u,p,c,o,g,gu,gp,gc,b,h,crop,stream);
        case 3: return configure<T, S, N, 3>(u,p,c,o,g,gu,gp,gc,b,h,crop,stream);
        default: return cudaErrorInvalidValue;
    }
}

template<class T, class S>
cudaError_t select_size(const void* u, const void* p, const void* c, void* o, const void* g,
                        void* gu, void* gp, void* gc, int b, int h, bool crop, int mode,
                        int n, cudaStream_t stream) {
    switch (n) {
        case 7: return select_mode<T, S, 7>(u,p,c,o,g,gu,gp,gc,b,h,crop,mode,stream);
        case 14: return select_mode<T, S, 14>(u,p,c,o,g,gu,gp,gc,b,h,crop,mode,stream);
        case 28: return select_mode<T, S, 28>(u,p,c,o,g,gu,gp,gc,b,h,crop,mode,stream);
        case 56: return select_mode<T, S, 56>(u,p,c,o,g,gu,gp,gc,b,h,crop,mode,stream);
        default: return cudaErrorInvalidValue;
    }
}

}  // namespace

extern "C" int alphabet_v8_scan(const void* u, const void* poles, const void* controls,
    void* out, const void* g, void* gu, void* gp, void* gc, int b, int h,
    int crop, int mode, int n, int precision, cudaStream_t stream) {
    switch (precision) {
        case 0: return select_size<float, float>(u,poles,controls,out,g,gu,gp,gc,b,h,crop,mode,n,stream);
        case 1: return select_size<float, __nv_bfloat16>(u,poles,controls,out,g,gu,gp,gc,b,h,crop,mode,n,stream);
        case 2: return select_size<double, double>(u,poles,controls,out,g,gu,gp,gc,b,h,crop,mode,n,stream);
        default: return cudaErrorInvalidValue;
    }
}
