#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Eight adjacent lanes own the eight nonzero entries of a 3x3 matrix.
// Each group scans a row in H and a column in V. Padding keeps the stride
// between rows odd so the shared-memory transpose distributes across banks.
constexpr int kPoles = 32;
constexpr int kThreads = 128;

struct Pair {
    float r, i;
};

__device__ Pair add(Pair a, Pair b) {
    return {a.r + b.r, a.i + b.i};
}

__device__ Pair step(Pair a, Pair state, Pair input) {
    return {fmaf(a.r, state.r, -a.i * state.i) + input.r,
            fmaf(a.r, state.i, a.i * state.r) + input.i};
}

__device__ Pair pole_gradient(Pair ds, Pair previous) {
    return {fmaf(ds.r, previous.r, ds.i * previous.i),
            fmaf(ds.i, previous.r, -ds.r * previous.i)};
}

template <bool Exact>
__device__ float diagonal(float r, float i) {
    if constexpr (!Exact) return fmaf(r, r, i * i);
    // The checkpoint reference first rounds complex abs to FP32 and then
    // squares. A direct sum of squares skips that rounding boundary.
    float magnitude = hypotf(r, i);
    return magnitude * magnitude;
}

template <bool Exact = true>
__device__ Pair drive(float4 q, int entry) {
    switch (entry) {
        case 0: return {0.5f * q.x, -0.5f * q.z};
        case 1: return {0.5f * q.y, -0.5f * q.w};
        case 2: return {0.5f * q.x, 0.5f * q.z};
        case 3: return {0.5f * diagonal<Exact>(q.x, q.z), 0};
        case 4: return {0.5f * fmaf(q.x, q.y, q.z * q.w),
                        0.5f * fmaf(q.x, -q.w, q.z * q.y)};
        case 5: return {0.5f * q.y, 0.5f * q.w};
        case 6: return {0.5f * fmaf(q.x, q.y, q.z * q.w),
                        -0.5f * fmaf(q.x, -q.w, q.z * q.y)};
        default: return {0.5f * diagonal<Exact>(q.y, q.w), 0};
    }
}

__device__ float gather(float x, int lane) {
    return __shfl_sync(0xffffffff, x, lane, 8);
}

__device__ float group_sum(float x) {
    unsigned mask = 0xffu << (threadIdx.x % 32 / 8 * 8);
    x += __shfl_xor_sync(mask, x, 4, 8);
    x += __shfl_xor_sync(mask, x, 2, 8);
    return x + __shfl_xor_sync(mask, x, 1, 8);
}

__device__ void add_query(float4* dq, int entry, float ar, float br, float ai, float bi) {
    ar = group_sum(ar);
    br = group_sum(br);
    ai = group_sum(ai);
    bi = group_sum(bi);
    if (entry == 0) {
        float4 old = *dq;
        *dq = make_float4(old.x + ar, old.y + br, old.z + ai, old.w + bi);
    }
}

__device__ void drive_adjoint(float4 q, Pair d, int entry, float4* dq) {
    float r = 0.5f * d.r, i = 0.5f * d.i;
    bool cross = entry == 4 || entry == 6;
    float ci = entry == 6 ? -i : i;
    float ar = entry == 0 || entry == 2 ? r : entry == 3 ? 2 * q.x * r :
               cross ? r * q.y - ci * q.w : 0;
    float br = entry == 1 || entry == 5 ? r : entry == 7 ? 2 * q.y * r :
               cross ? r * q.x + ci * q.z : 0;
    float ai = entry == 0 ? -i : entry == 2 ? i : entry == 3 ? 2 * q.z * r :
               cross ? r * q.w + ci * q.y : 0;
    float bi = entry == 1 ? -i : entry == 5 ? i : entry == 7 ? 2 * q.w * r :
               cross ? r * q.z - ci * q.x : 0;
    add_query(dq, entry, ar, br, ai, bi);
}

template <typename T>
__device__ T convert(float x);
template <> __device__ float convert(float x) { return x; }
template <> __device__ __nv_bfloat16 convert(float x) { return __float2bfloat16_rn(x); }
template <> __device__ __half convert(float x) { return __float2half_rn(x); }

template <typename T>
__device__ float round_to(float x) {
    return static_cast<float>(convert<T>(x));
}

constexpr float kInvSqrtTwo = 0.7071067811865475244f;

__device__ Pair psi(float4 q, int column) {
    return {column == 0 ? kInvSqrtTwo : (column == 1 ? q.x : q.y) * kInvSqrtTwo,
            column == 0 ? 0.f : (column == 1 ? q.z : q.w) * kInvSqrtTwo};
}

template <typename T>
__device__ Pair rounded(Pair a) {
    return {round_to<T>(a.r), round_to<T>(a.i)};
}

template <typename T>
__device__ float query_norm(Pair u, Pair w) {
    return round_to<T>(__fadd_rn(
        __fadd_rn(kInvSqrtTwo * kInvSqrtTwo, __fadd_rn(u.r * u.r, u.i * u.i)),
        __fadd_rn(w.r * w.r, w.i * w.i)));
}

template <typename T, bool PromoteSum>
__device__ Pair contract_value(float4 q, Pair s, int lane) {
    const int column = (lane + 1) % 3;
    Pair v = rounded<T>(psi(q, column));
    s = rounded<T>(s);
    float rr = round_to<T>(round_to<T>(s.r * v.r) - round_to<T>(s.i * v.i));
    float ii = round_to<T>(round_to<T>(s.r * v.i) + round_to<T>(s.i * v.r));

    int start = lane == 0 ? 0 : lane * 3 - 1;
    float r0 = gather(rr, start), i0 = gather(ii, start);
    float r1 = gather(rr, start + (lane != 0)), i1 = gather(ii, start + (lane != 0));
    float r2 = gather(rr, start + (lane == 0 ? 1 : 2));
    float i2 = gather(ii, start + (lane == 0 ? 1 : 2));
    if (lane < 3) {
        float norm = query_norm<T>(psi(q, 1), psi(q, 2));
        Pair vrow = rounded<T>(psi(q, lane));
        float rsum = __fadd_rn(lane == 0 ? 0.f : r0, r1) + r2;
        float isum = __fadd_rn(lane == 0 ? 0.f : i0, i1) + i2;
        if (!PromoteSum) {
            rsum = round_to<T>(rsum);
            isum = round_to<T>(isum);
        }
        return {round_to<T>(2 * rsum - round_to<T>(norm * vrow.r)),
                round_to<T>(2 * isum - round_to<T>(norm * vrow.i))};
    }
    return s;
}

template <typename T, bool PromoteSum>
__device__ void contract(T* packed, int stride, float4 q, Pair s, int lane, bool valid) {
    Pair value = contract_value<T, PromoteSum>(q, s, lane);
    if (valid && (lane < 3 || lane == 4)) {
        int mode = lane == 4 ? 3 : lane;
        packed[mode * stride] = convert<T>(value.r);
        packed[mode * stride + 4] = convert<T>(value.i);
    }
}

template <typename T>
__device__ Pair contract_gradient(Pair g, Pair skip, float4 q, Pair s,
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
    float dar = group_sum(col == 1 ? dv.r : 0.f) - gather(g.r, 1) * norm;
    float dai = group_sum(col == 1 ? dv.i : 0.f) - gather(g.i, 1) * norm;
    float dbr = group_sum(col == 2 ? dv.r : 0.f) - gather(g.r, 2) * norm;
    float dbi = group_sum(col == 2 ? dv.i : 0.f) - gather(g.i, 2) * norm;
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

template <typename T>
__device__ Pair contract_adjoint(const T* dy, int stride, float4 q, Pair s,
                                 int lane, float4* dq, bool valid) {
    Pair g{}, skip{};
    if (valid && lane < 3) {
        g = {static_cast<float>(dy[lane * stride]),
             static_cast<float>(dy[lane * stride + 4])};
    }
    if (valid && lane == 4) {
        skip = {static_cast<float>(dy[3 * stride]),
                static_cast<float>(dy[3 * stride + 4])};
    }
    return contract_gradient<T>(g, skip, q, s, lane, dq, valid);
}

template <int Height, int Width, bool Backward>
struct Scratch {
    static constexpr int kPitch = Width | 1;
    float4 q[Height * Width];
    Pair h[Height * kPitch * 8];
    float4 dq[Backward ? Height * Width : 1];
    Pair v[Backward ? Height * kPitch * 8 : 1];
    Pair dh[Backward ? Height * kPitch * 8 : 1];
    float partial[4][4];
};

struct SharedPoleLayout {
    static constexpr bool kShared = true;
    __device__ static int index(int pole, int entry) { return pole; }
};

__device__ Pair directional_pole(Pair pole, int reverse) {
    return {pole.r, reverse ? -pole.i : pole.i};
}

template <int Height, int Width, typename T, bool PromoteSum, bool Backward,
          class PoleLayout = SharedPoleLayout>
__device__ void flash(
    Scratch<Height, Width, Backward>& sm, const float* query, const float* xr,
    const float* xi, const float* yr, const float* yi, int pixels,
    T* packed, const T* dy, float* dq, float* da
) {
    constexpr int area = Height * Width;
    constexpr int pitch = Scratch<Height, Width, Backward>::kPitch;
    const int image = blockIdx.x / kPoles, pole = blockIdx.x % kPoles;
    const int group = threadIdx.x / 8, lane = threadIdx.x % 8;
    const int stride = pixels * 8;
    query += image * area * 128 + 2 * pole;
    if constexpr (Backward) {
        dy += pole * 4 * stride + image * area * 8;
        dq += image * area * 128 + 2 * pole;
    } else {
        packed += pole * 4 * stride + image * area * 8;
    }
    for (int p = threadIdx.x; p < area; p += kThreads) {
        const float* src = query + p * 128;
        float2 re = *reinterpret_cast<const float2*>(src);
        float2 im = *reinterpret_cast<const float2*>(src + 64);
        sm.q[p] = make_float4(re.x, re.y, im.x, im.y);
        if constexpr (Backward) sm.dq[p] = make_float4(0, 0, 0, 0);
    }
    __syncthreads();

    const int coefficient = PoleLayout::index(pole, lane);
    const Pair horizontal_pole{xr[coefficient], xi[coefficient]};
    const Pair vertical_pole{yr[coefficient], yi[coefficient]};
    Pair dx{}, dy_pole{};
    for (int hdir = 0; hdir < 2; ++hdir) {
        Pair ax = directional_pole(horizontal_pole, hdir);
        if (group < Height) {
            Pair state{};
            for (int n = 0; n < Width; ++n) {
                int x = hdir ? Width - n - 1 : n;
                state = step(ax, state, drive(sm.q[group * Width + x], lane));
                sm.h[(group * pitch + x) * 8 + lane] = state;
            }
        }
        __syncthreads();

        // Extra groups still execute warp shuffles. They use column zero
        // and suppress writes, so every subgroup has all eight active lanes.
        bool valid = group < Width;
        int column = valid ? group : 0;
        for (int vdir = 0; vdir < 2; ++vdir) {
            Pair ay = directional_pole(vertical_pole, vdir);
            int direction = vdir * 2 + hdir;
            Pair state{};
            for (int n = 0; n < Height; ++n) {
                int y = vdir ? Height - n - 1 : n;
                int p = y * Width + column, slot = (y * pitch + column) * 8 + lane;
                state = step(ay, state, sm.h[slot]);
                if constexpr (Backward) {
                    if (valid) sm.v[slot] = state;
                } else {
                    contract<T, PromoteSum>(packed + p * 8 + direction,
                                            stride, sm.q[p], state, lane, valid);
                }
            }
            if constexpr (Backward) {
                Pair adj{}, decay{};
                for (int n = 0; n < Height; ++n) {
                    int y = vdir ? n : Height - n - 1;
                    int p = y * Width + column, slot = (y * pitch + column) * 8 + lane;
                    Pair s = valid ? sm.v[slot] : Pair{};
                    Pair local = contract_adjoint(dy + p * 8 + direction, stride,
                                                  sm.q[p], s, lane, sm.dq + p, valid);
                    adj = step({ay.r, -ay.i}, adj, local);
                    if (valid) {
                        if (n + 1 < Height) {
                            Pair previous = sm.v[slot + (vdir ? pitch : -pitch) * 8];
                            decay = add(decay, pole_gradient(adj, previous));
                        }
                        sm.dh[slot] = vdir ? add(sm.dh[slot], adj) : adj;
                    }
                }
                dy_pole = add(dy_pole, {decay.r, vdir ? -decay.i : decay.i});
            }
        }
        __syncthreads();

        if constexpr (Backward) {
            bool row_valid = group < Height;
            int row = row_valid ? group : 0;
            Pair adj{}, decay{};
            for (int n = 0; n < Width; ++n) {
                int x = hdir ? n : Width - n - 1;
                int p = row * Width + x, slot = (row * pitch + x) * 8 + lane;
                adj = step({ax.r, -ax.i}, adj, row_valid ? sm.dh[slot] : Pair{});
                if (row_valid && n + 1 < Width) {
                    Pair previous = sm.h[slot + (hdir ? 8 : -8)];
                    decay = add(decay, pole_gradient(adj, previous));
                }
                // All 8 lanes in each active subgroup participate.
                if (row_valid) drive_adjoint(sm.q[p], adj, lane, sm.dq + p);
            }
            dx = add(dx, {decay.r, hdir ? -decay.i : decay.i});
            __syncthreads();
        }
    }

    if constexpr (Backward) {
        for (int p = threadIdx.x; p < area; p += kThreads) {
            float4 g = sm.dq[p];
            *reinterpret_cast<float2*>(dq + p * 128) = make_float2(g.x, g.y);
            *reinterpret_cast<float2*>(dq + p * 128 + 64) = make_float2(g.z, g.w);
        }
        if constexpr (PoleLayout::kShared) {
            // Reduce over the whole tile before the one partial pole write.
            float vals[4] = {dx.r, dx.i, dy_pole.r, dy_pole.i};
            for (int i = 0; i < 4; ++i) {
                float value = vals[i];
                for (int offset = 16; offset > 0; offset /= 2)
                    value += __shfl_down_sync(0xffffffff, value, offset);
                if (threadIdx.x % 32 == 0) sm.partial[threadIdx.x / 32][i] = value;
            }
            __syncthreads();
            if (threadIdx.x < 4) {
                int i = threadIdx.x;
                da[blockIdx.x * 4 + i] = (sm.partial[0][i] + sm.partial[1][i])
                                         + (sm.partial[2][i] + sm.partial[3][i]);
            }
        } else {
            PoleLayout::template reduce<Height, Width, kThreads>(dx, dy_pole, sm.h, da);
        }
    }
}

#define FORWARD(H, W, T, NAME, PROMOTE, LAYOUT)                                                    \
extern "C" __global__ void NAME(const float* q, const float* xr, const float* xi,                  \
                              const float* yr, const float* yi, int pixels, T* out) {              \
    __shared__ Scratch<H, W, false> scratch;                                                       \
    flash<H, W, T, PROMOTE, false, LAYOUT>(scratch, q, xr, xi, yr, yi, pixels, out, nullptr,       \
                                   nullptr, nullptr);                                              \
}

#define BACKWARD(H, W, T, NAME, LAYOUT)                                                            \
extern "C" __global__ void NAME(const float* q, const float* xr, const float* xi,                  \
                               const float* yr, const float* yi, int pixels,                       \
                               const T* dy, float* dq, float* da) {                                \
    __shared__ Scratch<H, W, true> scratch;                                                        \
    flash<H, W, T, false, true, LAYOUT>(scratch, q, xr, xi, yr, yi, pixels, nullptr, dy, dq, da);  \
}

#define INSTANTIATE_LAYOUT(H, W, T, SUFFIX, LAYOUT)                                                \
    FORWARD(H, W, T, forward_##SUFFIX, false, LAYOUT)                                              \
    FORWARD(H, W, T, forward_promoted_##SUFFIX, true, LAYOUT)                                      \
    BACKWARD(H, W, T, backward_##SUFFIX, LAYOUT)

#define INSTANTIATE(H, W, T, SUFFIX) INSTANTIATE_LAYOUT(H, W, T, SUFFIX, SharedPoleLayout)
