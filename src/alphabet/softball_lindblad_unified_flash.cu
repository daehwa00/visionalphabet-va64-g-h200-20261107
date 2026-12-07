#ifndef UNIFIED_NVRTC
#include "softball_ref3x3_flash.cu"
#endif

namespace unified {
template <typename T>
__device__ Pair diagonal_contract_gradient(Pair g, Pair skip, float4 q, Pair s,
                                  int lane, float4* dq, bool valid) {
    int row = (lane + 1) / 3, col = (lane + 1) % 3;
    Pair gy{gather(g.r, row), gather(g.i, row)};
    Pair cm = rounded<T>({2 * gy.r, 2 * gy.i});
    Pair v = rounded<T>(psi(q, col));
    s = rounded<T>(s);
    Pair ds{cm.r * v.r + cm.i * v.i, cm.i * v.r - cm.r * v.i};
    if (valid && lane == 4) {
        ds.r += skip.r;
        ds.i += skip.i;
    }

    // The direct query edge includes both M Psi and -||Psi||² Psi.
    Pair dv{cm.r * s.r + cm.i * s.i, cm.i * s.r - cm.r * s.i};
    Pair u = psi(q, 1), w = psi(q, 2);
    float norm = query_norm<T>(u, w);
    Pair vrow = rounded<T>(psi(q, lane));
    float dn = round_to<T>(group_sum(-g.r * vrow.r - g.i * vrow.i));
    // The shuffle tree for lane zero has only three nonzero leaves per column.
    float dar = (gather(dv.r, 0) + gather(dv.r, 6)) + gather(dv.r, 3) - gather(g.r, 1) * norm;
    float dai = (gather(dv.i, 0) + gather(dv.i, 6)) + gather(dv.i, 3) - gather(g.i, 1) * norm;
    float dbr = gather(dv.r, 4) + (gather(dv.r, 1) + gather(dv.r, 7)) - gather(g.r, 2) * norm;
    float dbi = gather(dv.i, 4) + (gather(dv.i, 1) + gather(dv.i, 7)) - gather(g.i, 2) * norm;
    if (valid && lane == 0) {
        float4 old = *dq;
        *dq = make_float4(
            old.x + (round_to<T>(dar) + 2 * dn * u.r) * kInvSqrtTwo,
            old.y + (round_to<T>(dbr) + 2 * dn * w.r) * kInvSqrtTwo,
            old.z + (round_to<T>(dai) + 2 * dn * u.i) * kInvSqrtTwo,
            old.w + (round_to<T>(dbi) + 2 * dn * w.i) * kInvSqrtTwo);
    }
    return rounded<T>(ds);
}


template <typename T> constexpr bool kNormalizedGrad = true;
template <> constexpr bool kNormalizedGrad<void> = false;

constexpr int Modes = 128;
constexpr int Entries = 9;

// Every lane issues the exchange. The coefficient is zero outside lanes 3 and 7.
__device__ Pair exchange_partner(Pair value) {
    const unsigned mask = 0xffu << (threadIdx.x % 32 / 8 * 8);
    return {__shfl_xor_sync(mask, value.r, 4, 8), __shfl_xor_sync(mask, value.i, 4, 8)};
}

template <bool Jump>
__device__ Pair recurrence(Pair pole, Pair cross, Pair state, Pair input) {
    Pair result = step(pole, state, input);
    if constexpr (Jump) result = step(cross, exchange_partner(state), result);
    return result;
}

__device__ Pair load_pair(const float* plane, int index) {
    return {plane[2 * index], plane[2 * index + 1]};
}

__device__ int pauli(int h, int v) { return 2 * h + v; }

template <int H, int W, typename T, bool Direct, bool Backward>
struct Tile {
    static constexpr int Area = H * W;
    static constexpr int Saved = (H - 1) / 2;
    float4 q[Area];
    Pair h[Area * 8];
    T paths[Direct ? 32 * Area : 1];
    float4 dq[Backward ? Area : 1];
    Pair dh[Backward ? Area * 8 : 1];
    Pair checkpoint[Backward ? Saved * W * 8 : 1];
};

template <int Area, typename T>
__device__ Pair path_value(const T* paths, int p, int mode, int dir) {
    int k = (8 * mode + 2 * dir) * Area + p;
    return {float(paths[k]), float(paths[k + Area])};
}

template <int Area, typename T>
__device__ void save_path(T* paths, Pair value, int p, int mode, int dir) {
    int k = (8 * mode + 2 * dir) * Area + p;
    paths[k] = convert<T>(value.r);
    paths[k + Area] = convert<T>(value.i);
}

__device__ Pair mul(Pair a, Pair b) { return step(a, b, {}); }
__device__ Pair conj(Pair value) { return {value.r, -value.i}; }

struct Weights {
    const float* ar;
    const float* ai;
    const float* ore;
    const float* oim;
    __device__ Pair anchor(int mode, int dir) const {
        int offset = dir * Modes + mode;
        return {ar[offset], ai[offset]};
    }
    __device__ Pair matrix(int mode, int row, int col) const {
        int offset = 16 * mode + 4 * row + col;
        return {ore[offset], oim[offset]};
    }
};

__device__ int pixel_mode(int p, int mode) { return p * 2 * Modes + mode; }
__device__ Pair pixel_value(const float* x, int p, int mode) {
    int i = pixel_mode(p, mode);
    return {x[i], x[i + Modes]};
}
__device__ void save_component(float* x, Pair value, int p, int mode, int pixels) {
    x[mode * pixels + p] = value.r;
    x[(mode + Modes) * pixels + p] = value.i;
}

template <int Area, int Threads, typename T>
__device__ void observable_forward(const T* paths, Weights weights, int mode_base,
                                   float* linear, float* quadratic, int pixels) {
    for (int i = threadIdx.x; i < Area * 4; i += Threads) {
        const int p = i % Area, mode = i / Area, m = mode_base + mode;
        Pair z[4], l{}, q[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            z[j] = path_value<Area>(paths, p, mode, j);
            l = add(l, mul(conj(weights.anchor(m, j)), z[j]));
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            Pair t{};
            #pragma unroll
            for (int k = 0; k < 4; ++k) t = add(t, mul(weights.matrix(m, j, k), z[k]));
            q[j] = mul(conj(z[j]), t);
        }
        save_component(linear, l, p, m, pixels);
        save_component(quadratic, add(add(q[0], q[1]), add(q[2], q[3])), p, m, pixels);
    }
}

template <int Area, int Threads, typename T, typename Grad>
__device__ void observable_backward(T* paths, Weights weights, int mode_base,
                                    const float* dlinear, const float* dquadratic, float* dw,
                                    Pair* staged, Pair* weight_partial, const Grad* dy,
                                    const float* quad, int base_pixel, int pixels) {
    constexpr bool fused = kNormalizedGrad<Grad>;
    if constexpr (Area == 196 || fused) {
        for (int i = threadIdx.x; i < Area * 4; i += Threads) {
            int p = i % Area, m = mode_base + i / Area;
            if constexpr (fused) {
                int pixel = base_pixel + p, input = pixel_mode(pixel, m);
                int component = m * pixels + pixel;
                float inv = dlinear[2 * pixel], radial = dlinear[2 * pixel + 1];
                Pair g{float(dy[input]), float(dy[input + Modes])};
                staged[i] = g;
                staged[i + Area * 4] = {
                    fmaf(radial, quad[component], inv * g.r),
                    fmaf(radial, quad[component + Modes * pixels], inv * g.i)
                };
            } else {
                staged[i] = pixel_value(dlinear, p, m);
                staged[i + Area * 4] = pixel_value(dquadratic, p, m);
            }
        }
        __syncthreads();
    }
    auto upstream = [&](int p, int mode, int component) {
        if constexpr (Area == 196 || fused) return staged[(mode + 4 * component) * Area + p];
        return pixel_value(component ? dquadratic : dlinear, p, mode_base + mode);
    };
    constexpr int warps_per_mode = Threads / 128;
    const int mode = threadIdx.x / (32 * warps_per_mode);
    const int stripe = threadIdx.x / 32 % warps_per_mode;
    const int lane = threadIdx.x % 32, coord = lane / 8;
    for (int param = coord; param < 20; param += 4) {
        Pair gradient{};
        for (int p = lane % 8 + 8 * stripe; p < Area; p += 8 * warps_per_mode) {
            if (param < 4) {
                Pair g = upstream(p, mode, 0);
                gradient = add(gradient, mul(conj(g), path_value<Area>(paths, p, mode, param)));
            } else {
                Pair g = upstream(p, mode, 1);
                Pair u = path_value<Area>(paths, p, mode, (param - 4) / 4);
                Pair v = path_value<Area>(paths, p, mode, (param - 4) % 4);
                gradient = add(gradient, mul(g, mul(u, conj(v))));
            }
        }
        for (int shift = 4; shift; shift /= 2) {
            gradient.r += __shfl_down_sync(0xffffffff, gradient.r, shift, 8);
            gradient.i += __shfl_down_sync(0xffffffff, gradient.i, shift, 8);
        }
        if (lane % 8 == 0) {
            if constexpr (warps_per_mode == 1) {
                dw[mode * 40 + 2 * param] = gradient.r;
                dw[mode * 40 + 2 * param + 1] = gradient.i;
            } else {
                weight_partial[stripe * 80 + mode * 20 + param] = gradient;
            }
        }
    }
    __syncthreads();
    if constexpr (warps_per_mode > 1) {
        if (threadIdx.x < 80) {
            Pair sum{};
            #pragma unroll
            for (int j = 0; j < warps_per_mode; ++j)
                sum = add(sum, weight_partial[j * 80 + threadIdx.x]);
            dw[2 * threadIdx.x] = sum.r;
            dw[2 * threadIdx.x + 1] = sum.i;
        }
    }
    for (int i = threadIdx.x; i < Area * 4; i += Threads) {
        const int p = i % Area, path_mode = i / Area, m = mode_base + path_mode;
        Pair dl = upstream(p, path_mode, 0), dq = upstream(p, path_mode, 1);
        Pair z[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) z[j] = path_value<Area>(paths, p, path_mode, j);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            Pair g = mul(weights.anchor(m, j), dl);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                Pair matrix = add(mul(conj(dq), weights.matrix(m, j, k)),
                                  mul(dq, conj(weights.matrix(m, k, j))));
                g = add(g, mul(matrix, z[k]));
            }
            save_path<Area>(paths, g, p, path_mode, j);
        }
    }
}

template <int H, int W, int Threads, typename T, bool Promote, bool Jump, bool Direct, bool Backward,
          typename Grad = void, bool Grouped = false>
__device__ void scan(Tile<H, W, T, Direct, Backward>& sm, const T* raw,
    const float* x, const float* y, Weights weights, T* readout,
    float* linear, float* quadratic, const T* dreadout, const float* dlinear,
    const float* dquadratic, T* draw, float* da, float* dw) {
    constexpr int Area = H * W, Saved = (H - 1) / 2;
    constexpr bool KeepCheckpoint = H == 14 && W == 14 && Direct && Backward;
    constexpr bool WideForward = H == 14 && W == 14 && Direct && !Backward && Threads == 512;
    constexpr bool CacheDrive = (KeepCheckpoint || WideForward) && !Jump;
    constexpr bool ParallelReplay = WideForward || (KeepCheckpoint && Threads == 512);
#ifdef UNIFIED_CACHE_GROUPED_INPUTS
    constexpr bool CacheGrouped = Grouped && Backward && !Jump;
#else
    constexpr bool CacheGrouped = false;
#endif
    // Keep the original FP32 rounding when these quantities are reused.
    Pair* grouped_amplitude = CacheGrouped ? reinterpret_cast<Pair*>(&sm + 1) : nullptr;
    float* grouped_scale = CacheGrouped ? reinterpret_cast<float*>(grouped_amplitude + Area) : nullptr;
    Pair* alternate = Backward ? sm.dh : reinterpret_cast<Pair*>(&sm + 1);
    Pair* drive_amp = WideForward ? alternate + Area * 8 : nullptr;
    const int image = blockIdx.x / kPoles, pole = blockIdx.x % kPoles, mode = 4 * pole;
    const int group = threadIdx.x / 8, lane = threadIdx.x % 8;
#ifdef UNIFIED_WIDE_OFFSETS
    using Offset = long long;
#else
    using Offset = int;
#endif
    const Offset pixels = static_cast<Offset>(gridDim.x / kPoles) * Area;
    auto readout_offset = [&](int p, int dir, int channel) {
        const Offset pixel = static_cast<Offset>(image) * Area + p;
        if constexpr (Grouped) return ((channel * 64 + pole) * pixels + pixel) * 4 + dir;
        return (pixel * 4 + dir) * 256 + mode + channel;
    };
    const Offset plane_stride = Grouped ? 128 * pixels : Modes;
#ifdef UNIFIED_TRANSPOSE_TRANSFER
    constexpr bool transpose = Grouped && !Direct;
#else
    constexpr bool transpose = false;
#endif
    // Stage component-major groups so adjacent lanes transfer adjacent directions and pixels.
    T* transfer = reinterpret_cast<T*>(reinterpret_cast<char*>(&sm + 1)
                                      + (CacheGrouped ? 12 * Area : 0));
    auto transfer_index = [&](int p, int dir, int k) { return (k * Area + p) * 4 + dir; };
    auto move_group = [&]() {
        if constexpr (transpose) {
#ifdef UNIFIED_VECTOR_TRANSFER
            // Keep each 16-byte transaction within one image and component plane.
            constexpr int bytes = Area * 4 * sizeof(T);
            if constexpr (bytes % 16 == 0 && (!CacheGrouped || 12 * Area % 16 == 0)) {
                constexpr int count = bytes / 16;
                for (int v = threadIdx.x; v < 8 * count; v += Threads) {
                    const int k = v / count;
                    const Offset base = readout_offset(0, 0, k % 4) + (k / 4) * plane_stride;
                    int4* local = reinterpret_cast<int4*>(transfer) + v;
                    if constexpr (Backward) {
                        const int4* src = reinterpret_cast<const int4*>(dreadout + base) + v % count;
#if __CUDA_ARCH__ >= 800
                        unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(local));
                        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src));
#else
                        *local = *src;
#endif
                    } else {
                        int4* dst = reinterpret_cast<int4*>(readout + base) + v % count;
                        *dst = *local;
                    }
                }
#if __CUDA_ARCH__ >= 800
                if constexpr (Backward) asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
#endif
                return;
            }
#endif
            for (int i = threadIdx.x; i < 8 * Area * 4; i += Threads) {
                int k = i / (4 * Area);
                auto pos = readout_offset(0, 0, k % 4) + (k / 4) * plane_stride + i % (4 * Area);
                if constexpr (Backward) transfer[i] = dreadout[pos];
                else readout[pos] = transfer[i];
            }
        }
    };
    if constexpr (transpose && Backward) move_group();
    const bool column_valid = group < W, row_valid = group < H;
    const int column = column_valid ? group : 0, row = row_valid ? group : 0;
    const Pair px = load_pair(x, pole * Entries + lane), py = load_pair(y, pole * Entries + lane);
    const Pair mx = Jump && lane % 4 == 3 ? load_pair(x, pole * Entries + 8) : Pair{};
    const Pair my = Jump && lane % 4 == 3 ? load_pair(y, pole * Entries + 8) : Pair{};
    raw += static_cast<Offset>(image) * Area * 128 + 2 * pole;
    for (int p = threadIdx.x; p < Area; p += Threads) {
        const T* ptr = raw + p * 128;
        float4 q = make_float4(float(ptr[0]), float(ptr[1]), float(ptr[64]), float(ptr[65]));

        float scale = rsqrtf(__fadd_rn(__fadd_rn(diagonal<true>(q.x, q.z),
                                                diagonal<true>(q.y, q.w)), 1.f));
        sm.q[p] = make_float4(scale * q.x, scale * q.y, scale * q.z, scale * q.w);
        if constexpr (CacheGrouped) {
            const float4 normalized = sm.q[p];
            grouped_scale[p] = scale;
            grouped_amplitude[p] = {
                0.5f * diagonal<true>(normalized.x, normalized.z),
                0.5f * diagonal<true>(normalized.y, normalized.w)
            };
        }
        if constexpr (CacheDrive) {
            float4 v = sm.q[p];
            Pair amplitude{0.5f * diagonal<true>(v.x, v.z), 0.5f * diagonal<true>(v.y, v.w)};
            if constexpr (WideForward) drive_amp[p] = amplitude;
            else sm.dq[p] = make_float4(amplitude.r, amplitude.i, 0, 0);
        } else if constexpr (Backward && !KeepCheckpoint) {
            sm.dq[p] = make_float4(0, 0, 0, 0);
        }
    }
    auto slot = [&](int r, int c) { return (r * W + (W == 14 ? c ^ (r & 1) : c)) * 8 + lane; };
    auto horizontal_line = [&](int h, int line, Pair* target, bool cached) {
        if (line < H) {
            Pair a = directional_pole(px, h), b = directional_pole(mx, h), state{};
            for (int n = 0; n < W; ++n) {
                int c = h ? W - n - 1 : n;
                int p = line * W + c;
                Pair input;
                if (cached && lane == 3) input = {WideForward ? drive_amp[p].r : sm.dq[p].x, 0};
                else if (cached && lane == 7) input = {WideForward ? drive_amp[p].i : sm.dq[p].y, 0};
                else if (CacheGrouped && lane == 3) input = {grouped_amplitude[p].r, 0};
                else if (CacheGrouped && lane == 7) input = {grouped_amplitude[p].i, 0};
                else input = drive(sm.q[p], lane);
                state = recurrence<Jump>(a, b, state, input);
                target[slot(line, c)] = state;
            }
        }
    };
    auto horizontal = [&](int h, bool cached) {
        horizontal_line(h, group, sm.h, cached);
        __syncthreads();
    };
    __syncthreads();
    if constexpr (!Backward || Direct) {
        auto vertical = [&](int h, int v, int col, bool valid, const Pair* horizontal_state) {
                Pair a = directional_pole(py, v), b = directional_pole(my, v), state{};
                const int dir = pauli(h, v);
                for (int n = 0; n < H; ++n) {
                    int r = v ? H - n - 1 : n, p = r * W + col;
                    state = recurrence<Jump>(a, b, state, horizontal_state[slot(r, col)]);
                    if constexpr (KeepCheckpoint) {
                        if (h == 1 && v == 1 && (n & 1) && n / 2 < Saved && valid)
                            sm.checkpoint[(n / 2 * W + col) * 8 + lane] = state;
                    }
                    Pair value = contract_value<T, Promote>(sm.q[p], state, lane);
                    if (valid && (lane < 3 || lane == 4)) {
                        int g = lane == 4 ? 3 : lane;
                        if constexpr (Direct) {
                            save_path<Area>(sm.paths, value, p, g, dir);
                        } else {
                            if constexpr (transpose) {
                                transfer[transfer_index(p, dir, g)] = convert<T>(value.r);
                                transfer[transfer_index(p, dir, g+4)] = convert<T>(value.i);
                                continue;
                            }
                            auto offset = readout_offset(p, dir, g);
                            readout[offset] = convert<T>(value.r);
                            readout[offset + plane_stride] = convert<T>(value.i);
                        }
                    }
                }
        };
        if constexpr (ParallelReplay) {
            if (group < 32)
                horizontal_line(group / 16, group % 16, group < 16 ? alternate : sm.h, CacheDrive);
            __syncthreads();
            const int h = group / 32, v = (group / 16) % 2, col = group % 16;
            vertical(h, v, col < W ? col : 0, col < W, h ? sm.h : alternate);
            __syncthreads();
        } else {
            constexpr bool ParallelVertical = Threads >= 256;
            const int first = ParallelVertical ? group / 16 : 0;
            const int end = ParallelVertical ? first + 1 : 2;
            const int col = ParallelVertical ? group % 16 : group;
            for (int h = 0; h < 2; ++h) {
                horizontal(h, CacheDrive);
                if (group < (ParallelVertical ? 32 : 16))
                    for (int v = first; v < end; ++v)
                        vertical(h, v, col < W ? col : 0, col < W, sm.h);
                __syncthreads();
            }
        }
        if constexpr (transpose && !Backward) move_group();
        if constexpr (Direct) {
            const int base = image * Area * 256;
            if constexpr (Backward) {
                constexpr bool fused = kNormalizedGrad<Grad>;
                observable_backward<Area, Threads>(
                    sm.paths, weights, mode, fused ? dlinear : dlinear + base,
                    fused ? nullptr : dquadratic + base, dw + blockIdx.x * 160,
                    sm.dh, KeepCheckpoint ? reinterpret_cast<Pair*>(sm.dq) : sm.checkpoint,
                    reinterpret_cast<const Grad*>(dreadout),
                    quadratic, image * Area, gridDim.x / kPoles * Area);
                __syncthreads();
                if constexpr (KeepCheckpoint) {
                    for (int p = threadIdx.x; p < Area; p += Threads)
                        sm.dq[p] = make_float4(0, 0, 0, 0);
                    __syncthreads();
                }
            } else {
                observable_forward<Area, Threads>(sm.paths, weights, mode,
                                                  linear + image * Area, quadratic + image * Area,
                                                  gridDim.x / kPoles * Area);
            }
        }
    }
    if constexpr (Backward) {
        Pair dx{}, dy{}, dmx{}, dmy{};
        for (int h = 1; h >= 0; --h) {
            if (!Direct || h == 0) horizontal(h, false);
            if (group < 16) for (int vstep = 0; vstep < 2; ++vstep) {
                int v = KeepCheckpoint ? 1 - vstep : vstep;
                const Pair a = directional_pole(py, v), b = directional_pole(my, v);
                const int dir = pauli(h, v);
                // Keep the vertical states in registers for the grouped 14-row adjoint.
                constexpr bool RegisterReplay = Grouped && !Jump && H == 14;
                Pair history[RegisterReplay ? H : 1];
                Pair state{};
                bool reuse = KeepCheckpoint && h == 1 && vstep == 0;
                if (reuse && column_valid)
                    state = sm.checkpoint[((Saved - 1) * W + column) * 8 + lane];
                #pragma unroll (RegisterReplay ? H : 1)
                for (int n = reuse ? 2 * Saved : 0; n < H; ++n) {
                    int r = v ? H - n - 1 : n;
                    state = recurrence<Jump>(a, b, state, sm.h[slot(r, column)]);
                    if constexpr (RegisterReplay) history[n] = state;
                    else if ((n & 1) && n / 2 < Saved && column_valid)
                        sm.checkpoint[(n / 2 * W + column) * 8 + lane] = state;
                }
                Pair adj{}, decay{}, mix{};
                #pragma unroll (RegisterReplay ? H : 1)
                for (int n = H - 1; n >= 0; --n) {
                    int r = v ? H - n - 1 : n, p = r * W + column;
                    Pair g{}, skip{};
                    if (column_valid && (lane < 3 || lane == 4)) {
                        int k = lane == 4 ? 3 : lane;
                        Pair incoming;
                        if constexpr (Direct) incoming = path_value<Area>(sm.paths, p, k, dir);
                        else if constexpr (transpose) {
                            incoming = {float(transfer[transfer_index(p,dir,k)]),
                                        float(transfer[transfer_index(p,dir,k+4)])};
                        } else {
                            auto i = readout_offset(p, dir, k);
                            incoming = {float(dreadout[i]), float(dreadout[i + plane_stride])};
                        }
                        if (lane == 4) skip = incoming;
                        else g = incoming;
                    }
                    Pair local;
                    if constexpr (Grouped && !Jump)
                        local = diagonal_contract_gradient<T>(g, skip, sm.q[p], state, lane, sm.dq + p, column_valid);
                    else
                        local = contract_gradient<T>(g, skip, sm.q[p], state, lane, sm.dq + p, column_valid);
                    adj = recurrence<Jump>(conj(a), conj(b), adj, local);
                    if (column_valid) {
                        Pair prev{};
                        if (n > 0) {
                            int t = n - 1;
                            if constexpr (RegisterReplay) prev = history[t];
                            else {
                                if (t > 0) {
                                    int checkpoint = (t - 1) / 2;
                                    prev = sm.checkpoint[(checkpoint * W + column) * 8 + lane];
                                }
                                if (!(t & 1)) {
                                    int rr = v ? H - t - 1 : t;
                                    prev = recurrence<Jump>(a, b, prev, sm.h[slot(rr, column)]);
                                }
                            }
                            decay = add(decay, pole_gradient(adj, prev));
                            if constexpr (Jump) {
                                mix = add(mix, pole_gradient(adj, exchange_partner(prev)));
                            }
                        }
                        state = prev;
                        int k = slot(r, column);
                        sm.dh[k] = vstep ? add(sm.dh[k], adj) : adj;
                    }
                }
                dy = add(dy, directional_pole(decay, v));
                dmy = add(dmy, directional_pole(mix, v));
            }
            __syncthreads();
            if (row_valid) {
                Pair a = directional_pole(px, h), b = directional_pole(mx, h), adj{}, decay{}, mix{};
                for (int n = W - 1; n >= 0; --n) {
                    int c = h ? W - n - 1 : n, p = row * W + c;
                    adj = recurrence<Jump>(conj(a), conj(b), adj, sm.dh[slot(row, c)]);
                    if (n > 0) {
                        Pair prev = sm.h[slot(row, c + (h ? 1 : -1))];
                        decay = add(decay, pole_gradient(adj, prev));
                        if constexpr (Jump) {
                            mix = add(mix, pole_gradient(adj, exchange_partner(prev)));
                        }
                    }
                    drive_adjoint(sm.q[p], adj, lane, sm.dq + p);
                }
                dx = add(dx, directional_pole(decay, h));
                dmx = add(dmx, directional_pole(mix, h));
            }
            __syncthreads();
        }
        draw += static_cast<Offset>(image) * Area * 128 + 2 * pole;
        for (int p = threadIdx.x; p < Area; p += Threads) {
            const T* ptr = raw + p * 128;
            float scale = CacheGrouped ? grouped_scale[p] : rsqrtf(__fadd_rn(__fadd_rn(diagonal<true>(float(ptr[0]), float(ptr[64])),
                                                    diagonal<true>(float(ptr[1]), float(ptr[65]))), 1.f));
            float4 q = sm.q[p], g = sm.dq[p];
            float dot = q.x * g.x + q.y * g.y + q.z * g.z + q.w * g.w;
            draw[p * 128] = convert<T>(scale * (g.x - q.x * dot));
            draw[p * 128 + 1] = convert<T>(scale * (g.y - q.y * dot));
            draw[p * 128 + 64] = convert<T>(scale * (g.z - q.z * dot));
            draw[p * 128 + 65] = convert<T>(scale * (g.w - q.w * dot));
        }
        auto reduce = [&](Pair local, int feature) {
            for (int shift = 16; shift >= 8; shift /= 2) {
                local.r += __shfl_down_sync(0xffffffff, local.r, shift);
                local.i += __shfl_down_sync(0xffffffff, local.i, shift);
            }
            if (group % 4 == 0) sm.h[8 * (4 * feature + group / 4) + lane] = local;
        };
        if (threadIdx.x < 128) {
            reduce(dx, 0);
            reduce(dy, 1);
            if constexpr (Jump) {
                reduce(dmx, 2);
                reduce(dmy, 3);
            }
        }
        __syncthreads();
        auto sum = [&](int coordinate, int feature) {
            const Pair* s = sm.h + 32 * feature + coordinate;
            return add(add(s[0], s[8]), add(s[16], s[24]));
        };
        if (threadIdx.x < 18) {
            const int axis = threadIdx.x / 9, k = threadIdx.x % 9;
            Pair g{};
            if (k < 8) g = sum(k, axis);
            if constexpr (Jump) {
                if (k == 8) g = add(sum(3, axis + 2), sum(7, axis + 2));
            }
            const int i = (blockIdx.x * 18 + threadIdx.x) * 2;
            da[i] = g.r;
            da[i + 1] = g.i;
        }
    }
}
}  // namespace unified

// Eight pixels per CTA. Lanes load contiguous pixels from the mode-major
// components and reduce eight independent mode sums without a global temporary.
template <typename T, bool Backward, bool ScalarsOnly = false>
__device__ void unified_softnorm(const float* linear, const float* quadratic,
                                 const T* upstream, T* output, float* dl, float* dq,
                                 int pixels) {
    constexpr int Modes = 128;
    constexpr int PixelTile = 8;
    constexpr int ModeTile = 16;
    const int p = blockIdx.x * PixelTile + threadIdx.x % PixelTile;
    const int lane_mode = threadIdx.x / PixelTile;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % PixelTile;
    __shared__ float2 partials[4][PixelTile];
    Pair qs[8], gs[8];
    float power = 0, dot = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int mode = i * ModeTile + lane_mode;
        int off = mode * pixels + p;
        int pos = p * 2 * Modes + mode;
        qs[i] = p < pixels ? Pair{quadratic[off], quadratic[off + Modes * pixels]} : Pair{};
        power = fmaf(qs[i].r, qs[i].r, fmaf(qs[i].i, qs[i].i, power));
        if constexpr (Backward) {
            gs[i] = p < pixels ? Pair{float(upstream[pos]), float(upstream[pos + Modes])} : Pair{};
            dot = fmaf(qs[i].r, gs[i].r, fmaf(qs[i].i, gs[i].i, dot));
        }
    }
    power += __shfl_xor_sync(0xffffffff, power, 8);
    power += __shfl_xor_sync(0xffffffff, power, 16);
    if constexpr (Backward) {
        dot += __shfl_xor_sync(0xffffffff, dot, 8);
        dot += __shfl_xor_sync(0xffffffff, dot, 16);
    }
    if (threadIdx.x % 32 < PixelTile) partials[warp][lane] = make_float2(power, dot);
    __syncthreads();
    float total = (partials[0][lane].x + partials[1][lane].x) +
                  (partials[2][lane].x + partials[3][lane].x);
    float inv = rsqrtf(1 + total / Modes);
    float radial = 0;
    if constexpr (Backward) {
        float sum = (partials[0][lane].y + partials[1][lane].y) +
                    (partials[2][lane].y + partials[3][lane].y);
        radial = -(sum / Modes) * inv * inv * inv;
    }
    if (p >= pixels) return;
    if constexpr (ScalarsOnly) {
        if (lane_mode == 0) {
            dl[2 * p] = inv;
            dl[2 * p + 1] = radial;
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int mode = i * ModeTile + lane_mode;
        int pos = p * 2 * Modes + mode;
        if constexpr (Backward) {
            dl[pos] = gs[i].r;
            dl[pos + Modes] = gs[i].i;
            dq[pos] = fmaf(radial, qs[i].r, gs[i].r * inv);
            dq[pos + Modes] = fmaf(radial, qs[i].i, gs[i].i * inv);
        } else {
            int off = mode * pixels + p;
            output[pos] = convert<T>(fmaf(inv, qs[i].r, linear[off]));
            output[pos + Modes] = convert<T>(fmaf(inv, qs[i].i, linear[off + Modes * pixels]));
        }
    }
}

#define UNIFIED_SOFTNORM(T, B, NAME)                                               \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const float* l, const float* q, const T* dy, T* y, float* dl, float* dq, int p) {\
    unified_softnorm<T, B>(l, q, dy, y, dl, dq, p);                                \
}

#define UNIFIED_NORM_REDUCE(T, NAME)                                               \
extern "C" __global__ __launch_bounds__(128) void NAME(                            \
    const float*, const float* q, const T* dy, T*, float* stats, float*, int p) {   \
    unified_softnorm<T, true, true>(nullptr, q, dy, nullptr, stats, nullptr, p);   \
}

#define UNIFIED_KERNEL_NORM(H, W, R, T, G, J, P, NAME)                              \
extern "C" __global__ __launch_bounds__(R) void NAME(                               \
    const T* raw, const float* x, const float* y, const float* ar, const float* ai,  \
    const float* re, const float* im, T* out, float* l, float* q, const T* dout,      \
    const float* stats, const float* dq, T* draw, float* da, float* dw) {            \
    extern __shared__ __align__(16) unsigned char unified_smem[];                  \
    auto& tile = *reinterpret_cast<unified::Tile<H, W, T, true, true>*>(unified_smem);\
    unified::scan<H, W, R, T, P, J, true, true, G>(tile, raw, x, y, {ar, ai, re, im},\
        out, l, q, dout, stats, dq, draw, da, dw);                                  \
}

#define UNIFIED_KERNEL_GROUPED(H, W, R, T, J, B, P, NAME)                            \
extern "C" __global__ __launch_bounds__(R) void NAME(                               \
    const T* raw, const float* x, const float* y, const float* ar, const float* ai,   \
    const float* re, const float* im, T* out, float* l, float* q, const T* dout,      \
    const float* dl, const float* dq, T* draw, float* da, float* dw) {               \
    extern __shared__ __align__(16) unsigned char unified_smem[];                  \
    auto& tile = *reinterpret_cast<unified::Tile<H, W, T, false, B>*>(unified_smem);  \
    unified::scan<H, W, R, T, P, J, false, B, void, true>(                           \
        tile, raw, x, y, {ar, ai, re, im}, out, l, q, dout, dl, dq, draw, da, dw);    \
}

#define UNIFIED_KERNEL_THREADS(H, W, R, T, J, D, B, P, NAME)                         \
extern "C" __global__ __launch_bounds__(R) void NAME(                               \
    const T* raw, const float* x, const float* y, const float* ar, const float* ai,   \
    const float* re, const float* im, T* out, float* l, float* q, const T* dout,      \
    const float* dl, const float* dq, T* draw, float* da, float* dw) {               \
    extern __shared__ __align__(16) unsigned char unified_smem[];                  \
    auto& tile = *reinterpret_cast<unified::Tile<H, W, T, D, B>*>(unified_smem);      \
    unified::scan<H, W, R, T, P, J, D, B>(tile, raw, x, y, {ar, ai, re, im},          \
        out, l, q, dout, dl, dq, draw, da, dw);                                      \
}
