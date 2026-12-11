// Fuse the Late moment contraction. The dense pinned cross-head mixer
// consumes the coherent coordinates after this launch.
#include "v8_early.cu"

namespace {

struct alignas(16) Query {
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
    if (!bf16)
        return {z.re * v.re - z.im * v.im, z.re * v.im + z.im * v.re};
    const auto first = __hmul2(__floats2bfloat162_rn(z.re,z.im),__floats2bfloat162_rn(v.re,v.re));
    const auto second = __hmul2(__floats2bfloat162_rn(z.im,z.re),__floats2bfloat162_rn(-v.im,v.im));
    const auto result = __bfloat1622float2(__hadd2(first,second));
    return {result.x,result.y};
}

template<int N>
__device__ C late_local_adjoint(const LateArgs& a, const C* plane, Query source, int pixel,
                               int row, int col, int q, int entry, int head, int pixels, C& dv) {
    constexpr float isqrt2 = 0.7071067811865475f;
    const int i = (entry + 1) / 3;
    const int j = (entry + 1) % 3;
    const auto up = read_observed(a, observation_index(i, pixel, q, head, pixels, a.heads));
    const C selected = j == 0 ? C{round_scalar(isqrt2,a.bf16),0}
                              : quantize((j == 1 ? source.a : source.b)*isqrt2,a.bf16);
    const C scaled = quantize(up * 2.f, a.bf16);
    C g = scaled * selected.conj();
    if (entry == 4)
        g = g + read_observed(a, observation_index(3, pixel, q, head, pixels, a.heads));
    if (j > 0) {
        const auto state = quantize(load_state<N>(plane, row, col), a.bf16);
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

template<int Width>
__device__ float entry_sum(float value) {
    for (int offset = Width / 2; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset, Width);
    return value;
}

template<int Width>
__device__ void entry_complex(C* grad, C value, bool enabled = true) {
    const C sum{entry_sum<Width>(value.re), entry_sum<Width>(value.im)};
    if (enabled && threadIdx.x % Width == 0) atomic_complex(grad, sum);
}

template<int Width>
__device__ void entry_scalar(float* grad, float value, bool enabled = true) {
    const float sum = entry_sum<Width>(value);
    if (enabled && threadIdx.x % Width == 0) atomicAdd(grad, sum);
}

template<int N, int Mode, bool Backward, bool BF16>
__global__ void late_scan(LateArgs a, int batch) {
    constexpr int Width = N <= 8 ? 8 : 16;
    constexpr int PackedHeads = 32 / Width;
    constexpr int Threads = 256;
    const int entry = threadIdx.x / 32;
    const int local_head = threadIdx.x / Width % PackedHeads;
    const int row = threadIdx.x % Width;
    const int q = blockIdx.x % 4;
    const int tiles = (a.heads + PackedHeads - 1) / PackedHeads;
    const int first_head = (blockIdx.x / 4 % tiles) * PackedHeads;
    const int head = first_head + local_head;
    const int image = blockIdx.x / (4 * tiles);
    const bool live_head = head < a.heads;
    const int lane = (live_head ? head : 0) * 8 + entry;
    const int pole = lane * 4 + q;
    a.bf16 = BF16;
    const auto [ax, ay, w] = a.poles[pole];
    auto [b, d, phi, tau] = a.controls[lane];
    if constexpr (Mode < 2) d = 0;
    const C phase = Mode == 3 ? C{1.f, 0.f} : C{cosf(phi), sinf(phi)};
    const auto xy = ax * ay;
    const int pixels = batch * N * N;
    constexpr int Planes = Backward ? 10 : 8;
    __shared__ C all[PackedHeads * Planes * N * N];
    auto* plane = all + (local_head * Planes + entry) * N * N;
    __shared__ Query query[Backward ? 1 : N*N*PackedHeads];
    if constexpr (!Backward) {
        for (int t = threadIdx.x; t < N*N*PackedHeads; t += Threads) {
            const int tile_head = t % PackedHeads, site = t / PackedHeads;
            if (first_head+tile_head < a.heads) {
                const int at = image_pixel<float>(image,site/N,site%N,q,N,first_head+tile_head,a.heads);
                query[t] = a.input[at];
            }
        }
        __syncthreads();
    }
    C previous{}, older{};
    for (int k = 0; k < 2 * N - 1; ++k) {
        const int col = k - row;
        auto top = from_above<Width>(previous);
        auto corner = from_above<Width>(older);
        C state{};
        if (live_head && row < N && col >= 0 && col < N) {
            const auto left = col > 0 ? previous : C{};
            if (row == 0) top = {};
            if (row == 0 || col == 0) corner = {};
            const auto p = ax * left + ay * top - xy * corner;
            Query source;
            if constexpr (Backward) {
                const int at = image_pixel<float>(image,row,col,q,N,head,a.heads);
                source = a.input[at];
            } else {
                source = query[(row*N+col)*PackedHeads+local_head];
            }
            const auto u = entry_value(source,entry);
            state = p + w * write<Mode>(p,u,phase,b,d,tau);
            save_state<N>(plane, row, col, state);
        }
        older = previous;
        previous = state;
    }
    __syncthreads();

    if constexpr (!Backward) {
        for (int t = threadIdx.x; t < N * N * 4 * PackedHeads; t += Threads) {
            const int tile_head = t % PackedHeads;
            const int output_head = first_head + tile_head;
            if (output_head >= a.heads) continue;
            const int site = t / (4 * PackedHeads), out = t / PackedHeads % 4;
            const int row_q = site / N, col_q = site % N;
            const int pixel = image_pixel<float>(image, row_q, col_q, q, N, 0, 1);
            const auto* states = all + tile_head * Planes * N * N;
            C value{};
            if (out == 3) {
                value = quantize(load_state<N>(states + 4 * N * N, row_q, col_q), a.bf16);
            } else {
                C v[3];
                float norm;
                observe_query(query[site*PackedHeads+tile_head],a.bf16,v,norm);
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    int lane = out * 3 + j - 1;
                    if (lane >= 0) {
                        auto state = quantize(load_state<N>(states + lane * N * N, row_q, col_q), a.bf16);
                        value = value + observed_product(state, v[j], a.bf16);
                    }
                }
                value = quantize(value, a.bf16 && !a.promote) * 2.f - quantize(v[out] * norm, a.bf16);
            }
            write_observed(a, observation_index(out,pixel,q,output_head,pixels,a.heads), value);
        }
    } else {
        auto* extra = all + (local_head * Planes + 8) * N * N;
        Parameters<float> gp{};
        Control<float> gc{};
        previous = older = {};
        for (int k = 2 * N - 2; k >= 0; --k) {
            const int col = k - row;
            const bool valid = live_head && row < N && col >= 0 && col < N;

            const auto bottom = from_below<Width>(previous);
            const auto corner_grad = from_below<Width>(older);
            C grad_p{};
            if (valid) {
                const int pixel = image_pixel<float>(image, row, col, q, N, 0, 1);
                const auto source = a.input[pixel*a.heads+head];
                C dv{};
                C g = late_local_adjoint<N>(a, plane, source, pixel, row,col,q,entry,head,pixels,dv);
                if (col + 1 < N) g = g + ax.conj() * previous;
                if (row + 1 < N) g = g + ay.conj() * bottom;
                if (row + 1 < N && col + 1 < N) g = g - xy.conj() * corner_grad;
                const auto left = col > 0 ? load_state<N>(plane, row, col - 1) : C{};
                const auto top = row > 0 ? load_state<N>(plane, row - 1, col) : C{};
                const auto corner = row > 0 && col > 0 ? load_state<N>(plane, row - 1, col - 1) : C{};
                C du{}, j{};
                grad_p = recur_vjp<Mode>(ax*left + ay*top - xy*corner, entry_value(source,entry), g,
                                         w,phase,b,d,tau,du,j,gc);
                auto dq = entry_adjoint(source,du,entry);
                const int column = (entry + 1) % 3;
                if (column == 1) dq.a = dq.a + dv;
                if (column == 2) dq.b = dq.b + dv;
                save_state<N>(plane, row, col, first_coordinate(entry) ? dq.a : dq.b);
                if (entry == 4 || entry == 6)
                    save_state<N>(extra + (entry == 6) * N * N, row, col, dq.b);
                gp.x = gp.x + (left - ay * corner).conj() * grad_p;
                gp.y = gp.y + (top - ax * corner).conj() * grad_p;
                gp.weight = gp.weight + j.conj() * g;
            }
            older = previous;
            previous = grad_p;
        }
        __syncthreads();
        for (int t = threadIdx.x; t < N * N * PackedHeads; t += Threads) {
            const int tile_head = t % PackedHeads;
            const int output_head = first_head + tile_head;
            if (output_head >= a.heads) continue;
            const int site = t / PackedHeads, r = site / N, c = site % N;
            const int pixel = image_pixel<float>(image, r, c, q, N, 0, 1);
            const auto* states = all + tile_head * Planes * N * N;
            Query dq{};
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const C local = load_state<N>(states + k * N * N, r, c);
                if (first_coordinate(k)) dq.a = dq.a + local;
                else dq.b = dq.b + local;
            }
            dq.b = dq.b + load_state<N>(states + 8 * N * N, r, c) + load_state<N>(states + 9 * N * N, r, c);
            const auto offset = norm_adjoint(a, a.input[pixel*a.heads+output_head], pixel, q, output_head, pixels);
            auto& result = a.grad_input[pixel*a.heads+output_head];
            atomic_complex(&result.a,dq.a+offset.a);
            atomic_complex(&result.b,dq.b+offset.b);
        }
        entry_complex<Width>(&a.grad_poles[pole].x, gp.x, live_head);
        entry_complex<Width>(&a.grad_poles[pole].y, gp.y, live_head);
        entry_complex<Width>(&a.grad_poles[pole].weight, gp.weight, live_head);
        if constexpr (Mode != 0) {
            entry_scalar<Width>(&a.grad_controls[lane].b, gc.b, live_head);
            if constexpr (Mode >= 2) entry_scalar<Width>(&a.grad_controls[lane].d, gc.d, live_head);
            if constexpr (Mode != 3) entry_scalar<Width>(&a.grad_controls[lane].phi, gc.phi, live_head);
            entry_scalar<Width>(&a.grad_controls[lane].tau, gc.tau, live_head);
        }
    }
}

template<int N, int Mode, bool Backward>
cudaError_t launch_late(LateArgs args, int batch, cudaStream_t stream) {
    constexpr int PackedHeads = N <= 8 ? 4 : 2;
    const int tiles = (args.heads + PackedHeads - 1) / PackedHeads;
    const int blocks = batch * tiles * 4;
    if (args.bf16)
        late_scan<N, Mode, Backward, true><<<blocks,256,0,stream>>>(args,batch);
    else
        late_scan<N, Mode, Backward, false><<<blocks,256,0,stream>>>(args,batch);
    return cudaGetLastError();
}

template<int N>
cudaError_t late_mode(LateArgs args, int batch, int mode, cudaStream_t stream) {
    if (args.upstream) {
        if (mode == 0) return launch_late<N,0,true>(args,batch,stream);
        if (mode == 1) return launch_late<N,1,true>(args,batch,stream);
        if (mode == 2) return launch_late<N,2,true>(args,batch,stream);
        if (mode == 3) return launch_late<N,3,true>(args,batch,stream);
    } else {
        if (mode == 0) return launch_late<N,0,false>(args,batch,stream);
        if (mode == 1) return launch_late<N,1,false>(args,batch,stream);
        if (mode == 2) return launch_late<N,2,false>(args,batch,stream);
        if (mode == 3) return launch_late<N,3,false>(args,batch,stream);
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
