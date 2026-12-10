// Fuse the Late moment contraction. The dense pinned cross-head mixer
// consumes the coherent coordinates after this launch.
#include "v8_early.cu"

namespace {

struct Query {
    C a, b;
};

__device__ C entry_value(Query query, int index) {
    const auto [a, b] = query;
    switch (index) {
        case 0: return a.conj() * 0.5f;
        case 1: return b.conj() * 0.5f;
        case 2: return a * 0.5f;
        case 3: return {0.5f * a.dot(a), 0};
        case 4: return (a * b.conj()) * 0.5f;
        case 5: return b * 0.5f;
        case 6: return (a.conj() * b) * 0.5f;
        default: return {0.5f * b.dot(b), 0};
    }
}

__device__ Query entry_adjoint(Query query, C delta, int index) {
    const auto [a, b] = query;
    const auto half = delta * 0.5f;
    switch (index) {
        case 0: return {half.conj(), {}};
        case 1: return {{}, half.conj()};
        case 2: return {half, {}};
        case 3: return {a * delta.re, {}};
        case 4: return {half * b, half.conj() * a};
        case 5: return {{}, half};
        case 6: return {half.conj() * b, half * a};
        default: return {{}, b * delta.re};
    }
}

struct LateArgs {
    const Query* input;
    const Parameters<float>* poles;
    const Control<float>* controls;
    void* output;
    const void* upstream;
    Query* grad_input;
    Parameters<float>* grad_poles;
    Control<float>* grad_controls;
    int heads;
    bool bf16, promote;
};

__device__ float round_scalar(float value, bool bf16) {
    return bf16 ? __bfloat162float(__float2bfloat16(value)) : value;
}

__device__ C read_observed(const LateArgs& a, int at) {
    if (a.bf16) {
        auto* buffer = static_cast<const __nv_bfloat16*>(a.upstream);
        return {from_storage(buffer[at]), from_storage(buffer[at+a.heads])};
    }
    auto* buffer = static_cast<const float*>(a.upstream);
    return {buffer[at], buffer[at+a.heads]};
}

__device__ void write_observed(const LateArgs& a, int at, C value) {
    if (a.bf16) {
        auto* buffer = static_cast<__nv_bfloat16*>(a.output);
        buffer[at] = __float2bfloat16(value.re);
        buffer[at+a.heads] = __float2bfloat16(value.im);
    } else {
        auto* buffer = static_cast<float*>(a.output);
        buffer[at] = value.re;
        buffer[at+a.heads] = value.im;
    }
}

__device__ int observation_index(int row, int pixel, int q, int head, int pixels, int heads) {
    const int path = (q == 1 || q == 2) ? 3 - q : q;
    return ((row * pixels + pixel) * 4 + path) * 2 * heads + head;
}

__device__ void observe_query(Query query, bool bf16, C (&v)[3], float& norm) {
    constexpr float isqrt2 = 0.7071067811865475f;
    const C a = query.a * isqrt2;
    const C b = query.b * isqrt2;
    v[0] = {round_scalar(isqrt2, bf16), 0};
    v[1] = quantize(a, bf16);
    v[2] = quantize(b, bf16);
    norm = round_scalar(isqrt2 * isqrt2 + a.dot(a) + b.dot(b), bf16);
}

__device__ C observed_product(C z, C v, bool bf16) {
    return quantize({round_scalar(z.re * v.re, bf16) - round_scalar(z.im * v.im, bf16),
                     round_scalar(z.re * v.im, bf16) + round_scalar(z.im * v.re, bf16)}, bf16);
}

template<int N>
__device__ C late_local_adjoint(const LateArgs& a, const float* plane, Query source, int pixel,
                               int row, int col, int q, int entry, int head, int pixels, C& dv) {
    constexpr float isqrt2 = 0.7071067811865475f;
    const int i = (entry + 1) / 3;
    const int j = (entry + 1) % 3;
    const auto up = read_observed(a, observation_index(i, pixel, q, head, pixels, a.heads));
    C v[3];
    float norm;
    observe_query(source, a.bf16, v, norm);
    const C scaled = quantize(up * 2.f, a.bf16);
    C g = scaled * v[j].conj();
    if (entry == 4)
        g = g + read_observed(a, observation_index(3, pixel, q, head, pixels, a.heads));
    if (j > 0) {
        const auto state = quantize(read_plane<float>(plane, row, col, N), a.bf16);
        dv = quantize(state.conj() * scaled, a.bf16) * isqrt2;
    }
    return quantize(g, a.bf16);
}

__device__ Query norm_adjoint(const LateArgs& a, Query source, int pixel, int q, int head, int pixels) {
    constexpr float isqrt2 = 0.7071067811865475f;
    C v[3];
    float norm;
    observe_query(source, a.bf16, v, norm);
    float dn = 0;
    C dv[2]{};
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const auto gy = read_observed(a, observation_index(k,pixel,q,head,pixels,a.heads));
        dn -= gy.dot(v[k]);
        if (k > 0) dv[k-1] = quantize(gy * (-norm), a.bf16) * isqrt2;
    }
    dn = round_scalar(dn, a.bf16);
    return {dv[0] + source.a * dn, dv[1] + source.b * dn};
}

__device__ bool first_coordinate(int entry) {
    return entry == 0 || entry == 2 || entry == 3 || entry == 4 || entry == 6;
}

__device__ float half_sum(float value) {
    for (int offset = 8; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset, 16);
    return value;
}

__device__ void half_complex(C* grad, C value) {
    const C sum{half_sum(value.re), half_sum(value.im)};
    if (threadIdx.x % 16 == 0) atomic_complex(grad, sum);
}

__device__ void half_scalar(float* grad, float value) {
    const float sum = half_sum(value);
    if (threadIdx.x % 16 == 0) atomicAdd(grad, sum);
}

template<int N, int Mode, bool Backward>
__global__ void late_scan(LateArgs a, int batch) {
    constexpr int Threads = 512;
    const int group = threadIdx.x / 16;
    const int q = group / 8;
    const int entry = group % 8;
    const int row = threadIdx.x % 16;
    const int head = blockIdx.x % a.heads;
    const int image = blockIdx.x / a.heads;
    const int lane = head * 8 + entry;
    const int pole = lane * 4 + q;
    const auto [ax, ay, w] = a.poles[pole];
    auto [b, d, phi, tau] = a.controls[lane];
    if constexpr (Mode < 2) d = 0;
    const C phase{cosf(phi), sinf(phi)};
    const auto xy = ax * ay;
    const int pixels = batch * N * N;
    extern __shared__ __align__(16) unsigned char bytes[];
    auto* all = reinterpret_cast<float*>(bytes);
    auto* plane = all + group * 2 * N * N;
    C previous{}, older{};
    for (int k = 0; k < 2 * N - 1; ++k) {
        const int col = k - row;
        auto top = from_above<16>(previous);
        auto corner = from_above<16>(older);
        C state{};
        if (row < N && col >= 0 && col < N) {
            const auto left = col > 0 ? previous : C{};
            if (row == 0) top = {};
            if (row == 0 || col == 0) corner = {};
            const auto p = ax * left + ay * top - xy * corner;
            const int index = image_pixel<float>(image, row, col, q, N, head, a.heads);
            const auto u = entry_value(a.input[index], entry);
            state = p + w * write<Mode>(p,u,phase,b,d,tau);
            write_plane(plane, row, col, N, state);
        }
        older = previous;
        previous = state;
    }
    __syncthreads();

    if constexpr (!Backward) {
        for (int t = threadIdx.x; t < N * N * 16; t += Threads) {
            const int y = t / (N * 16), x = (t / 16) % N;
            const int quad = (t / 4) % 4, out = t % 4;
            const int row_q = quad & 2 ? N-1-y : y;
            const int col_q = quad & 1 ? N-1-x : x;
            const int pixel = (image * N + y) * N + x;
            const auto* block = all + quad * 8 * 2 * N * N;
            C value{};
            if (out == 3) {
                value = quantize(read_plane<float>(block+4*2*N*N, row_q,col_q,N), a.bf16);
            } else {
                C v[3];
                float norm;
                observe_query(a.input[pixel*a.heads + head], a.bf16, v, norm);
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int lane = out * 3 + j - 1;
                    if (lane >= 0) {
                        auto state = quantize(read_plane<float>(block+lane*2*N*N, row_q,col_q,N), a.bf16);
                        value = value + observed_product(state, v[j], a.bf16);
                    }
                }
                value = quantize(value, a.bf16 && !a.promote) * 2.f - quantize(v[out] * norm, a.bf16);
            }
            write_observed(a, observation_index(out,pixel,quad,head,pixels,a.heads), value);
        }
    } else {
        auto* extra = all + 32 * 2 * N * N;
        Parameters<float> gp{};
        Control<float> gc{};
        previous = older = {};
        for (int k = 2 * N - 2; k >= 0; --k) {
            const int col = k - row;
            const bool valid = row < N && col >= 0 && col < N;

            const auto bottom = from_below<16>(previous);
            const auto corner_grad = from_below<16>(older);
            C grad_p{};
            if (valid) {
                const int index = image_pixel<float>(image, row, col, q, N, head, a.heads);
                const auto source = a.input[index];
                C dv{};
                C g = late_local_adjoint<N>(a, plane, source, index / a.heads, row,col,q,entry,head,pixels,dv);
                if (col + 1 < N) g = g + ax.conj() * previous;
                if (row + 1 < N) g = g + ay.conj() * bottom;
                if (row + 1 < N && col + 1 < N) g = g - xy.conj() * corner_grad;
                const auto left = read_plane<float>(plane,row,col-1,N);
                const auto top = read_plane<float>(plane,row-1,col,N);
                const auto corner = read_plane<float>(plane,row-1,col-1,N);
                C du{}, j{};
                grad_p = recur_vjp<Mode>(ax*left + ay*top - xy*corner, entry_value(source,entry), g,
                                         w,phase,b,d,tau,du,j,gc);
                auto dq = entry_adjoint(source,du,entry);
                const int column = (entry + 1) % 3;
                if (column == 1) dq.a = dq.a + dv;
                if (column == 2) dq.b = dq.b + dv;
                write_plane(plane,row,col,N,first_coordinate(entry) ? dq.a : dq.b);
                if (entry == 4 || entry == 6) {
                    auto* secondary = extra + (q*2 + (entry == 6)) * 2*N*N;
                    write_plane(secondary,row,col,N,dq.b);
                }
                gp.x = gp.x + (left - ay * corner).conj() * grad_p;
                gp.y = gp.y + (top - ax * corner).conj() * grad_p;
                gp.weight = gp.weight + j.conj() * g;
            }
            older = previous;
            previous = grad_p;
        }
        __syncthreads();
        for (int t=threadIdx.x; t<N*N; t+=Threads) {
            const int y=t/N, x=t%N;
            const int pixel=image*N*N+t;
            const int at=pixel*a.heads+head;
            Query dq{};
            #pragma unroll
            for (int direction=0; direction<4; ++direction) {
                const int r = direction & 2 ? N-1-y : y;
                const int c = direction & 1 ? N-1-x : x;
                #pragma unroll
                for (int k=0; k<8; ++k) {
                    const C local=read_plane<float>(all+(direction*8+k)*2*N*N,r,c,N);
                    if (first_coordinate(k)) dq.a=dq.a+local;
                    else dq.b=dq.b+local;
                }
                dq.b=dq.b+read_plane<float>(extra+direction*4*N*N,r,c,N)
                           +read_plane<float>(extra+(direction*2+1)*2*N*N,r,c,N);
                const auto offset=norm_adjoint(a,a.input[at],pixel,direction,head,pixels);
                dq.a=dq.a+offset.a;
                dq.b=dq.b+offset.b;
            }
            a.grad_input[at] = dq;
        }
        half_complex(&a.grad_poles[pole].x, gp.x);
        half_complex(&a.grad_poles[pole].y, gp.y);
        half_complex(&a.grad_poles[pole].weight, gp.weight);
        if constexpr (Mode != 0) {
            half_scalar(&a.grad_controls[lane].b, gc.b);
            if constexpr (Mode == 2) half_scalar(&a.grad_controls[lane].d, gc.d);
            half_scalar(&a.grad_controls[lane].phi, gc.phi);
            half_scalar(&a.grad_controls[lane].tau, gc.tau);
        }
    }
}

template<int N, int Mode, bool Backward>
cudaError_t launch_late(LateArgs args, int batch, cudaStream_t stream) {
    constexpr int Shared = (Backward ? 40 : 32) * 2 * N * N * sizeof(float);
    auto kernel = late_scan<N, Mode, Backward>;
    if constexpr (Shared > 48 * 1024) {
        const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shared);
        if (status != cudaSuccess) return status;
    }
    kernel<<<batch * args.heads,512,Shared,stream>>>(args,batch);
    return cudaGetLastError();
}

template<int N>
cudaError_t late_mode(LateArgs args, int batch, int mode, cudaStream_t stream) {
    if (args.upstream) {
        if (mode == 0) return launch_late<N,0,true>(args,batch,stream);
        if (mode == 1) return launch_late<N,1,true>(args,batch,stream);
        if (mode == 2) return launch_late<N,2,true>(args,batch,stream);
    } else {
        if (mode == 0) return launch_late<N,0,false>(args,batch,stream);
        if (mode == 1) return launch_late<N,1,false>(args,batch,stream);
        if (mode == 2) return launch_late<N,2,false>(args,batch,stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace

extern "C" int alphabet_v8_late(const void* input, const void* poles, const void* controls,
    void* output, const void* upstream, void* grad_input, void* grad_poles,
    void* grad_controls, int batch, int n, int heads, int mode, int bf16,
    int promote, cudaStream_t stream) {
    LateArgs args{static_cast<const Query*>(input),static_cast<const Parameters<float>*>(poles),
                  static_cast<const Control<float>*>(controls),output,upstream,static_cast<Query*>(grad_input),
                  static_cast<Parameters<float>*>(grad_poles),static_cast<Control<float>*>(grad_controls),
                  heads,bool(bf16),bool(promote)};
    if (n == 7) return late_mode<7>(args,batch,mode,stream);
    if (n == 14) return late_mode<14>(args,batch,mode,stream);
    return cudaErrorInvalidValue;
}
