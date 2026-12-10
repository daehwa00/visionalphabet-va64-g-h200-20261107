// Directional Nambu readout fused with the scalar Early scan.
#include <type_traits>
#include "v8_wavefront.cu"

namespace {

using C = Complex<float>;

template<int Width>
__device__ C from_above(C z) {
    return {__shfl_up_sync(0xffffffff, z.re, 1, Width),
            __shfl_up_sync(0xffffffff, z.im, 1, Width)};
}

template<int Width>
__device__ C from_below(C z) {
    return {__shfl_down_sync(0xffffffff, z.re, 1, Width),
            __shfl_down_sync(0xffffffff, z.im, 1, Width)};
}

template<int N>
__device__ int diagonal_index(int row, int col) {
    const int k = row + col;
    return (k < N ? k : k - N) * N + row;
}

template<int N, class Storage>
__device__ C load_state(const Storage* plane, int row, int col) {
    return plane[diagonal_index<N>(row, col)];
}

template<int N>
__device__ C load_state(const __nv_bfloat162* plane, int row, int col) {
    const auto state = __bfloat1622float2(plane[diagonal_index<N>(row, col)]);
    return {state.x, state.y};
}

template<int N>
__device__ void save_state(C* plane, int row, int col, C state) {
    plane[diagonal_index<N>(row, col)] = state;
}

template<int N>
__device__ void save_state(__nv_bfloat162* plane, int row, int col, C state) {
    plane[diagonal_index<N>(row, col)] = __floats2bfloat162_rn(state.re, state.im);
}

struct EarlyReadout {
    C anchor[4], anti[4], vacuum, squeeze[4], matrix[4][4];
    float scale[4];
};

__device__ C quantize(C field, bool bf16) {
    if (!bf16) return field;
    return {__bfloat162float(__float2bfloat16(field.re)),
            __bfloat162float(__float2bfloat16(field.im))};
}

template<int N, bool Crop, class Storage>
__device__ void load_readout(const Storage* states, const float* inverse, const EarlyReadout& ep,
                            int y, int x, int lane, int lanes, bool bf16, C (&u)[4], C (&z)[4]) {
    constexpr int M = Crop ? N / 2 : N;
    const float* factor = inverse + ((y * M + x) * lanes + lane) * 4;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int row = q & 2 ? M - 1 - y : y;
        const int col = q & 1 ? M - 1 - x : x;
        u[q] = quantize(load_state<N>(states + q * N * N, Crop ? 2*row+1 : row, Crop ? 2*col+1 : col) * factor[q], bf16);
        z[q] = u[q] * ep.scale[q] + ep.squeeze[q] * u[q].conj();
    }
}

template<bool Crop>
__device__ C quadratic(const EarlyReadout& ep, const C (&z)[4]) {
    C rows[4]{};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) rows[i] = rows[i] + ep.matrix[i][j] * z[j];
        rows[i] = z[i].conj() * rows[i];
    }
    return (rows[0] + rows[Crop ? 1 : 2]) + (rows[Crop ? 2 : 1] + rows[3]);
}

template<bool Crop>
__device__ float inverse_rms(const C (&z)[4]) {
    const int p = Crop ? 1 : 2;
    const int q = Crop ? 2 : 1;
    return rsqrtf(0.25f * ((z[0].dot(z[0]) + z[p].dot(z[p])) +
                            (z[q].dot(z[q]) + z[3].dot(z[3]))) + 1e-6f);
}

struct EarlyPartial {
    C anchor, anti, vacuum, squeeze, matrix[4];
    float scale;
};

template<bool Crop>
__device__ C readout_adjoint(const EarlyReadout& ep, const C (&u)[4], const C (&z)[4],
                             C upstream, int q, EarlyPartial& grad) {
    const float inv = inverse_rms<Crop>(z);
    const C dq = upstream * inv;
    const C uq = q < 2 ? (q == 0 ? u[0] : u[1]) : (q == 2 ? u[2] : u[3]);
    const C zq = q < 2 ? (q == 0 ? z[0] : z[1]) : (q == 2 ? z[2] : z[3]);
    C dz = zq * (-0.25f * inv * inv * dq.dot(quadratic<Crop>(ep, z)));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dz = dz + ep.matrix[q][j] * z[j] * dq.conj()
                + ep.matrix[j][q].conj() * z[j] * dq;
        grad.matrix[j] = grad.matrix[j] + zq * z[j].conj() * dq;
    }
    grad.anchor = grad.anchor + uq * upstream.conj();
    grad.anti = grad.anti + (uq * upstream).conj();
    if (q == 0) grad.vacuum = grad.vacuum + upstream;
    grad.squeeze = grad.squeeze + dz * uq;
    grad.scale += dz.dot(uq);
    return dz * ep.scale[q] + ep.squeeze[q] * dz.conj()
           + ep.anchor[q] * upstream + (ep.anti[q] * upstream).conj();
}

__device__ C pixel_shuffle(unsigned mask, C value, int q) {
    return {__shfl_sync(mask, value.re, q, 4), __shfl_sync(mask, value.im, q, 4)};
}

template<bool Crop>
__device__ C striped_readout_adjoint(const EarlyReadout& ep, C u, C z, C upstream, int q,
                             unsigned mask, EarlyPartial& grad) {
    C all_z[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) all_z[j] = pixel_shuffle(mask, z, j);
    C local{};
    #pragma unroll
    for (int j = 0; j < 4; ++j) local = local + ep.matrix[q][j] * all_z[j];
    local = z.conj() * local;

    constexpr int P = Crop ? 1 : 2;
    constexpr int Q = Crop ? 2 : 1;
    const float inv = inverse_rms<Crop>(all_z);
    const C observed = (pixel_shuffle(mask, local, 0) + pixel_shuffle(mask, local, P)) +
                       (pixel_shuffle(mask, local, Q) + pixel_shuffle(mask, local, 3));
    const C dq = upstream * inv;
    C dz = z * (-0.25f * inv * inv * dq.dot(observed));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dz = dz + ep.matrix[q][j] * all_z[j] * dq.conj()
                + ep.matrix[j][q].conj() * all_z[j] * dq;
        grad.matrix[j] = grad.matrix[j] + z * all_z[j].conj() * dq;
    }
    grad.anchor = grad.anchor + u * upstream.conj();
    grad.anti = grad.anti + (u * upstream).conj();
    if (q == 0) grad.vacuum = grad.vacuum + upstream;
    grad.squeeze = grad.squeeze + dz * u;
    grad.scale += dz.dot(u);
    return dz * ep.scale[q] + ep.squeeze[q] * dz.conj()
           + ep.anchor[q] * upstream + (ep.anti[q] * upstream).conj();
}

__device__ float pixel_warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d >= 4; d /= 2)
        v += __shfl_down_sync(0xffffffff, v, d);
    return v;
}

__device__ C pixel_warp_sum(C v) {
    return {pixel_warp_sum(v.re), pixel_warp_sum(v.im)};
}

__device__ EarlyPartial pixel_warp_sum(EarlyPartial v) {
    v.anchor = pixel_warp_sum(v.anchor);
    v.anti = pixel_warp_sum(v.anti);
    v.vacuum = pixel_warp_sum(v.vacuum);
    v.squeeze = pixel_warp_sum(v.squeeze);
    v.scale = pixel_warp_sum(v.scale);
    #pragma unroll
    for (int j = 0; j < 4; ++j) v.matrix[j] = pixel_warp_sum(v.matrix[j]);
    return v;
}


template<int Mode>
__device__ C recur_vjp(C p, C u, C g, C w, C phase, float b, float d, float tau,
                       C& du, C& j, Control<float>& gc) {
    const C qj = w.conj() * g;
    du = qj;
    j = u;
    if constexpr (Mode == 0) return g;
    const auto a = measure(p, u, phase, tau);
    const float scale = 1 + b * a.overlap;
    const float grad_c = qj.dot(u * b + a.m * (d * tau));
    const auto grad_m = a.v * grad_c + qj * (d * tau * a.overlap);
    const auto aligned = phase.conj() * a.m;
    const auto unit_u = u * a.inverse_u;
    du = qj * scale + (aligned - unit_u * unit_u.dot(aligned)) * (grad_c * a.inverse_u);
    gc.b += a.overlap * qj.dot(u);
    if constexpr (Mode == 2) gc.d += tau * a.overlap * qj.dot(a.m);
    gc.phi += grad_c * a.m.dot({-a.v.im, a.v.re});
    gc.tau += d * a.overlap * qj.dot(a.m) - tau * a.inverse_m * a.inverse_m * a.m.dot(grad_m);
    j = u * scale;
    if constexpr (Mode == 2) j = j + a.m * (d * tau * a.overlap);
    return g + (grad_m - a.m * a.m.dot(grad_m)) * a.inverse_m;
}

struct EarlyArgs {
    const C* drive;
    const Parameters<float>* poles;
    const Control<float>* controls;
    const EarlyReadout* readout;
    const float* inverse;
    float* output;
    const float* upstream;
    C* grad_drive;
    Parameters<float>* grad_poles;
    Control<float>* grad_controls;
    EarlyReadout* grad_readout;
    int lanes;
    bool bf16;
};

// Only the sampled endpoints are retained on a crop. Under autocast, round
// after applying the gain inverse, at the same point as the readout.
template<int N, bool Crop, int Mode, class Storage>
__global__ void early_scan_forward_fused(EarlyArgs a) {
    constexpr int Group = ((N + 31) / 32) * 32;
    constexpr int M = Crop ? N / 2 : N;
    constexpr bool Rounded = std::is_same_v<Storage, __nv_bfloat162>;
    const int q = threadIdx.x / Group, row = threadIdx.x % Group;
    const int lane = blockIdx.x % a.lanes, image = blockIdx.x / a.lanes;
    const auto [ax, ay, w] = a.poles[lane * 4 + q];
    auto [b, d, phi, tau] = a.controls[lane];
    if constexpr (Mode < 2) d = 0;
    const C phase{cosf(phi), sinf(phi)};
    const C xy = ax * ay;
    extern __shared__ __align__(16) unsigned char data[];
    auto* states = reinterpret_cast<Storage*>(data);
    auto* plane = states + q * M * M;
    __shared__ C edges[N > 32 ? 4 : 1][3];
    C previous{}, older{};
    for (int k = 0; k < 2 * N - 1; ++k) {
        const int col = k - row;
        C top = from_above<32>(previous);
        C corner = from_above<32>(older);
        if constexpr (N > 32) {
            if (row == 32) {
                if (k >= 1) top = edges[q][(k + 2) % 3];
                if (k >= 2) corner = edges[q][(k + 1) % 3];
            }
        }
        C state{};
        if (row < N && col >= 0 && col < N) {
            const C left = col > 0 ? previous : C{};
            if (row == 0) top = {};
            if (row == 0 || col == 0) corner = {};
            const auto p = ax * left + ay * top - xy * corner;
            const int i = image_pixel<float>(image, row, col, q, N, lane, a.lanes);
            state = p + w * write<Mode>(p, a.drive[i], phase, b, d, tau);
            if (!Crop || ((row & 1) && (col & 1))) {
                const int r = Crop ? row / 2 : row, c = Crop ? col / 2 : col;
                C store = state;
                if constexpr (Rounded) {
                    const int y = q & 2 ? M - 1 - r : r, x = q & 1 ? M - 1 - c : c;
                    store = store * a.inverse[((y * M + x) * a.lanes + lane) * 4 + q];
                }
                save_state<M>(plane, r, c, store);
            }
        }
        older = previous;
        previous = state;
        if constexpr (N > 32) {
            if (row == 31) edges[q][k % 3] = state;
            __syncthreads();
        }
    }
    __syncthreads();

    const auto& ep = a.readout[lane];
    for (int t = threadIdx.x; t < M * M; t += 4 * Group) {
        C u[4], z[4], linear{}, anti{};
        const int y = t / M, x = t % M;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int r = q & 2 ? M - 1 - y : y, c = q & 1 ? M - 1 - x : x;
            u[q] = load_state<M>(states + q * M * M, r, c);
            if constexpr (!Rounded)
                u[q] = u[q] * a.inverse[(t * a.lanes + lane) * 4 + q];
            z[q] = u[q] * ep.scale[q] + ep.squeeze[q] * u[q].conj();
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = Crop || i == 0 || i == 3 ? i : 3 - i;
            linear = linear + ep.anchor[d].conj() * u[d];
            anti = anti + ep.anti[d].conj() * u[d].conj();
        }
        const auto observed = (linear + anti) + ep.vacuum + quadratic<Crop>(ep, z) * inverse_rms<Crop>(z);
        const int o = ((image * M * M + t) * 2 * a.lanes) + lane;
        a.output[o] = observed.re;
        a.output[o + a.lanes] = observed.im;
    }
}

template<int N, bool Crop, int Mode, class Storage>
cudaError_t launch_early_fused(EarlyArgs a, int batch, cudaStream_t stream) {
    constexpr int M = Crop ? N / 2 : N;
    constexpr int Shared = 4 * M * M * sizeof(Storage);
    auto kernel = early_scan_forward_fused<N, Crop, Mode, Storage>;
    if constexpr (Shared > 48 * 1024) {
        const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shared);
        if (status != cudaSuccess) return status;
    }
    kernel<<<batch * a.lanes, 4 * ((N + 31) / 32) * 32, Shared, stream>>>(a);
    return cudaGetLastError();
}

template<int N, bool Crop, int Mode, class Storage, bool Backward, bool StageRound = false>
__global__ void early_scan(EarlyArgs a) {
    constexpr int GroupThreads = ((N + 31) / 32) * 32;
    constexpr int G = 4 * GroupThreads;
    constexpr int M = Crop ? N / 2 : N;
    const int q = threadIdx.x / GroupThreads;
    const int row = threadIdx.x % GroupThreads;
    const int lane = blockIdx.x % a.lanes;
    const int image = blockIdx.x / a.lanes;
    const int pole = lane * 4 + q;
    const auto [ax, ay, w] = a.poles[pole];
    auto [b, d, phi, tau] = a.controls[lane];
    if constexpr (Mode < 2) d = 0;
    const C phase{cosf(phi), sinf(phi)};
    const C xy = ax * ay;
    const EarlyReadout& ep = a.readout[lane];
    extern __shared__ __align__(16) unsigned char bytes[];
    auto* states = reinterpret_cast<Storage*>(bytes);
    auto* plane = states + q * N * N;
    auto* edges = reinterpret_cast<C*>(states + 4 * N * N) + (N > 32 ? q * 3 : 0);
    C previous{}, older{};
    for (int k = 0; k < 2 * N - 1; ++k) {
        const int col = k - row;
        const bool valid = row < N && col >= 0 && col < N;
        C top = from_above<32>(previous);
        C corner = from_above<32>(older);
        if constexpr (N > 32) {
            if (row == 32) {
                if (k >= 1) top = edges[(k + 2) % 3];
                if (k >= 2) corner = edges[(k + 1) % 3];
            }
        }
        C state{};
        if (valid) {
            const C left = col > 0 ? previous : C{};
            if (row == 0) top = {};
            if (row == 0 || col == 0) corner = {};
            const auto p = ax * left + ay * top - xy * corner;
            const int i = image_pixel<float>(image, row, col, q, N, lane, a.lanes);
            state = p + w * write<Mode>(p, a.drive[i], phase, b, d, tau);
            save_state<N>(plane, row, col, state);
        }
        older = previous;
        previous = state;
        if constexpr (N > 32) {
            if (row == 31) edges[k % 3] = state;
            __syncthreads();
        }
    }
    __syncthreads();

    auto* seeds = reinterpret_cast<__nv_bfloat162*>(edges - (N > 32 ? q * 3 : 0) + (N > 32 ? 12 : 0));
    if constexpr (StageRound) {
        const int rq = threadIdx.x % 4;
        const auto* replay = states + rq * N * N;
        auto* seed_plane = seeds + rq * M * M;
        EarlyPartial local{};
        for (int base = 0; base < M * M; base += G / 4) {
            const int t = base + threadIdx.x / 4;
            const unsigned mask = __ballot_sync(0xffffffff, t < M * M);
            if (t < M * M) {
                const int y = t / M, x = t % M;
                const int r = rq & 2 ? M - 1 - y : y;
                const int c = rq & 1 ? M - 1 - x : x;
                const int at = (image * M * M + t) * 2 * a.lanes + lane;
                const C up{a.upstream[at], a.upstream[at + a.lanes]};
                const float factor = a.inverse[(t * a.lanes + lane) * 4 + rq];
                const auto sample = load_state<N>(replay, Crop ? 2 * r + 1 : r, Crop ? 2 * c + 1 : c);
                const C u = quantize(sample * factor, true);
                const C z = u * ep.scale[rq] + ep.squeeze[rq] * u.conj();
                const auto delta = striped_readout_adjoint<Crop>(ep, u, z, up, rq, mask, local);
                save_state<M>(seed_plane, r, c, delta);
            }
        }
        local = pixel_warp_sum(local);
        if (threadIdx.x % 32 < 4) {
            auto* grad = a.grad_readout + lane;
            atomic_complex(&grad->anchor[rq], local.anchor);
            atomic_complex(&grad->anti[rq], local.anti);
            if (rq == 0) atomic_complex(&grad->vacuum, local.vacuum);
            atomic_complex(&grad->squeeze[rq], local.squeeze);
            atomicAdd(&grad->scale[rq], local.scale);
            #pragma unroll
            for (int j = 0; j < 4; ++j) atomic_complex(&grad->matrix[rq][j], local.matrix[j]);
        }
        __syncthreads();
    }

    if constexpr (!Backward) {
        for (int t = threadIdx.x; t < M * M; t += G) {
            C u[4], z[4], linear{}, anti{};
            load_readout<N, Crop>(states, a.inverse, ep, t / M, t % M, lane, a.lanes, a.bf16, u, z);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = Crop || i == 0 || i == 3 ? i : 3 - i;
                linear = linear + ep.anchor[d].conj() * u[d];
                anti = anti + ep.anti[d].conj() * u[d].conj();
            }
            const auto observed = (linear + anti) + ep.vacuum + quadratic<Crop>(ep, z) * inverse_rms<Crop>(z);
            const int o = ((image * M * M + t) * 2 * a.lanes) + lane;
            a.output[o] = observed.re;
            a.output[o + a.lanes] = observed.im;
        }
    } else {
        Control<float> gc{};
        Parameters<float> gp{};
        EarlyPartial ge{};
        previous = older = {};
        for (int k = 2 * N - 2; k >= 0; --k) {
            const int col = k - row;
            const bool valid = row < N && col >= 0 && col < N;
            C bottom = from_below<32>(previous);
            C corner_grad = from_below<32>(older);
            if constexpr (N > 32) {
                if (row == 31) {
                    if (k + 1 < 2 * N - 1) bottom = edges[(k + 1) % 3];
                    if (k + 2 < 2 * N - 1) corner_grad = edges[(k + 2) % 3];
                }
            }
            C grad_p{};
            if (valid) {
                C g{};
                if (!Crop || ((row & 1) && (col & 1))) {
                    const int y = q & 2 ? M - 1 - (Crop ? row / 2 : row) : (Crop ? row / 2 : row);
                    const int x = q & 1 ? M - 1 - (Crop ? col / 2 : col) : (Crop ? col / 2 : col);
                    const float factor = a.inverse[((y * M + x) * a.lanes + lane) * 4 + q];
                    if constexpr (StageRound) {
                        g = load_state<M>(seeds + q * M * M, Crop ? row / 2 : row, Crop ? col / 2 : col) * factor;
                    } else {
                        const int o = ((image * M * M + y * M + x) * 2 * a.lanes) + lane;
                        const C up{a.upstream[o], a.upstream[o + a.lanes]};
                        C u[4], z[4];
                        load_readout<N, Crop>(states, a.inverse, ep, y, x, lane, a.lanes, a.bf16, u, z);
                        const auto delta = readout_adjoint<Crop>(ep, u, z, up, q, ge);
                        g = quantize(delta, a.bf16) * factor;
                    }
                }
                if (col + 1 < N) g = g + ax.conj() * previous;
                if (row + 1 < N) g = g + ay.conj() * bottom;
                if (row + 1 < N && col + 1 < N) g = g - xy.conj() * corner_grad;
                const C left = col > 0 ? load_state<N>(plane, row, col - 1) : C{};
                const C top = row > 0 ? load_state<N>(plane, row - 1, col) : C{};
                const C corner = row > 0 && col > 0 ? load_state<N>(plane, row - 1, col - 1) : C{};
                const int i = image_pixel<float>(image, row, col, q, N, lane, a.lanes);
                C du{}, j{};
                grad_p = recur_vjp<Mode>(ax * left + ay * top - xy * corner, a.drive[i], g, w,
                                         phase, b, d, tau, du, j, gc);
                atomic_complex(a.grad_drive + i, du);
                gp.x = gp.x + (left - ay * corner).conj() * grad_p;
                gp.y = gp.y + (top - ax * corner).conj() * grad_p;
                gp.weight = gp.weight + j.conj() * g;
            }
            older = previous;
            previous = grad_p;
            if constexpr (N > 32) {
                if (row == 32) edges[k % 3] = grad_p;
                __syncthreads();
            }
        }
        if constexpr (!StageRound) {
            auto* ep_grad = a.grad_readout + lane;
            atomic_warp_complex(&ep_grad->anchor[q], ge.anchor);
            atomic_warp_complex(&ep_grad->anti[q], ge.anti);
            if (q == 0) atomic_warp_complex(&ep_grad->vacuum, ge.vacuum);
            atomic_warp_complex(&ep_grad->squeeze[q], ge.squeeze);
            atomic_warp_scalar(&ep_grad->scale[q], ge.scale);
            #pragma unroll
            for (int j = 0; j < 4; ++j) atomic_warp_complex(&ep_grad->matrix[q][j], ge.matrix[j]);
        }
        atomic_warp_complex(&a.grad_poles[pole].x, gp.x);
        atomic_warp_complex(&a.grad_poles[pole].y, gp.y);
        atomic_warp_complex(&a.grad_poles[pole].weight, gp.weight);
        if constexpr (Mode != 0) {
            atomic_warp_scalar(&a.grad_controls[lane].b, gc.b);
            if constexpr (Mode == 2) atomic_warp_scalar(&a.grad_controls[lane].d, gc.d);
            atomic_warp_scalar(&a.grad_controls[lane].phi, gc.phi);
            atomic_warp_scalar(&a.grad_controls[lane].tau, gc.tau);
        }
    }
}

template<int N, bool Crop, int Mode, bool Backward, bool Compressed = false>
cudaError_t launch_early(EarlyArgs args, int batch, cudaStream_t stream) {
    if constexpr (!Backward) {
        if (args.bf16 && (Crop || N <= 28)) return launch_early_fused<N, Crop, Mode, __nv_bfloat162>(args, batch, stream);
        if constexpr (Crop || N <= 28) return launch_early_fused<N, Crop, Mode, C>(args, batch, stream);
    }
    using Storage = std::conditional_t<Backward && Compressed && (N >= 28), __nv_bfloat162, C>;
    constexpr int Shared = 4 * N * N * sizeof(Storage) + (N > 32 ? 12 * sizeof(C) : 0);
    constexpr int Threads = 4 * ((N + 31) / 32) * 32;
    if constexpr (Backward && (N <= 28 || Compressed)) {
        if (args.bf16) {
            constexpr int M = Crop ? N / 2 : N;
            constexpr int StagedShared = Shared + 4 * M * M * sizeof(__nv_bfloat162);
            auto staged = early_scan<N, Crop, Mode, Storage, true, true>;
            if constexpr (StagedShared > 48 * 1024) {
                const auto status = cudaFuncSetAttribute(staged, cudaFuncAttributeMaxDynamicSharedMemorySize, StagedShared);
                if (status != cudaSuccess) return status;
            }
            staged<<<batch * args.lanes, Threads, StagedShared, stream>>>(args);
            return cudaGetLastError();
        }
    }
    auto kernel = early_scan<N, Crop, Mode, Storage, Backward>;
    if constexpr (Shared > 48 * 1024) {
        const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Shared);
        if (status != cudaSuccess) return status;
    }
    kernel<<<batch * args.lanes, Threads, Shared, stream>>>(args);
    return cudaGetLastError();
}

template<int N, bool Crop>
cudaError_t early_mode(EarlyArgs args, int batch, int mode, bool compressed, cudaStream_t stream) {
    if (args.upstream) {
        if constexpr (N >= 28) {
            if (compressed) {
                if (mode == 0) return launch_early<N, Crop, 0, true, true>(args, batch, stream);
                if (mode == 1) return launch_early<N, Crop, 1, true, true>(args, batch, stream);
                if (mode == 2) return launch_early<N, Crop, 2, true, true>(args, batch, stream);
            }
        }
        if (mode == 0) return launch_early<N, Crop, 0, true>(args, batch, stream);
        if (mode == 1) return launch_early<N, Crop, 1, true>(args, batch, stream);
        if (mode == 2) return launch_early<N, Crop, 2, true>(args, batch, stream);
    } else {
        if (mode == 0) return launch_early<N, Crop, 0, false>(args, batch, stream);
        if (mode == 1) return launch_early<N, Crop, 1, false>(args, batch, stream);
        if (mode == 2) return launch_early<N, Crop, 2, false>(args, batch, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace

extern "C" int alphabet_v8_early(const void* drive, const void* poles, const void* controls,
    const void* readout, const void* inverse, void* output, const void* upstream,
    void* grad_drive, void* grad_poles, void* grad_controls, void* grad_readout,
    int batch, int n, int lanes, int mode, int crop, int bf16, int compressed, cudaStream_t stream) {
    EarlyArgs args{static_cast<const C*>(drive), static_cast<const Parameters<float>*>(poles),
                   static_cast<const Control<float>*>(controls), static_cast<const EarlyReadout*>(readout),
                   static_cast<const float*>(inverse), static_cast<float*>(output), static_cast<const float*>(upstream),
                   static_cast<C*>(grad_drive), static_cast<Parameters<float>*>(grad_poles),
                   static_cast<Control<float>*>(grad_controls), static_cast<EarlyReadout*>(grad_readout),
                   lanes,bool(bf16)};
    if (n == 56) return crop ? early_mode<56,true>(args,batch,mode,compressed,stream) : early_mode<56,false>(args,batch,mode,compressed,stream);
    if (n == 28) return crop ? early_mode<28,true>(args,batch,mode,compressed,stream) : early_mode<28,false>(args,batch,mode,compressed,stream);
    if (n == 14 && crop) return early_mode<14,true>(args,batch,mode,compressed,stream);
    return cudaErrorInvalidValue;
}
