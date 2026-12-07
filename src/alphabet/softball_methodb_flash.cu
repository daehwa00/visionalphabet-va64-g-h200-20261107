// Shares the rounding, normalization and grouped PathMLP primitives from
// Phase 3. One four-lane group stores S10, S20, (S11,S22), S12.
template <int Height, int Width, int Hidden, int Threads, int Pairs, bool Backward>
struct MethodBTile {
    static constexpr int kArea = Height * Width;
    static constexpr int kPathPitch = kArea | 1;
    static constexpr int kState = Height * (Width | 1) * 4;
    float4 q[kArea];
    float4 dq[Backward ? kArea : 1];
    Pair h[kState], v[kState], dh[Backward ? kState : 1];
    float path[4][8][kPathPitch];
    float weights[4][11 * Hidden + 2];
    float weight_partials[Backward && Threads > 128 ? Threads / 32 * (11 * Hidden + 2) : 1];
    float pole_partials[Threads / 32][2][8];

    __device__ void sync() const {
        if constexpr (Pairs == 1) {
            __syncthreads();
        } else {
            int barrier = 1 + threadIdx.x / Threads;
            asm volatile("bar.sync %0, %1;" :: "r"(barrier), "r"(Threads) : "memory");
        }
    }
};

__device__ Pair methodb_step(Pair a, Pair s, Pair u, bool real) {
    if (real) return {a.r * s.r + u.r, a.i * s.i + u.i};
    return step(a, s, u);
}

template <bool Exact>
__device__ Pair methodb_drive(float4 u, int lane) {
    switch (lane) {
        case 0: return {0.5f * u.x, 0.5f * u.z};
        case 1: return {0.5f * u.y, 0.5f * u.w};
        case 2: return {0.5f * diagonal<Exact>(u.x, u.z), 0.5f * diagonal<Exact>(u.y, u.w)};
        default: return {0.5f * (u.x * u.y + u.z * u.w),
                         0.5f * (u.z * u.y - u.x * u.w)};
    }
}

__device__ Pair conj(Pair x) { return {x.r, -x.i}; }

__device__ float sum_group4(float x) {
    unsigned mask = 0xfu << (threadIdx.x % 32 / 4 * 4);
    x += __shfl_xor_sync(mask, x, 2, 4);
    return x + __shfl_xor_sync(mask, x, 1, 4);
}

__device__ void methodb_drive_adjoint(float4 u, Pair g, int lane, float4* dq) {
    float4 d;
    switch (lane) {
        case 0: d = make_float4(0.5f * g.r, 0, 0.5f * g.i, 0); break;
        case 1: d = make_float4(0, 0.5f * g.r, 0, 0.5f * g.i); break;
        case 2: d = make_float4(g.r * u.x, g.i * u.y, g.r * u.z, g.i * u.w); break;
        default:
            d = make_float4(0.5f * (g.r * u.y - g.i * u.w),
                            0.5f * (g.r * u.x + g.i * u.z),
                            0.5f * (g.r * u.w + g.i * u.y),
                            0.5f * (g.r * u.z - g.i * u.x));
    }
    d = make_float4(sum_group4(d.x), sum_group4(d.y), sum_group4(d.z), sum_group4(d.w));
    if (lane == 0) {
        float4 old = *dq;
        *dq = make_float4(old.x + d.x, old.y + d.y, old.z + d.z, old.w + d.w);
    }
}

// This keeps the archived left-to-right contraction order. The optional
// BF16 boundary rounds the two non-reference row products. The archived
// forward-only Inductor readout fuses the input casts into the FP32 loads.
// Its differentiated readout instead materializes the BF16 inputs.
template <typename C, typename Input, class Tile>
__device__ void methodb_contract(Tile& tile, const Pair* state, int pixel, int dir) {
    Pair a = rounded<Input>(state[0]), b = rounded<Input>(state[1]);
    Pair d = rounded<Input>(state[2]), c = rounded<Input>(state[3]);
    float4 q = tile.q[pixel];
    Pair x = rounded<Input>(psi(q, 0)), y = rounded<Input>(psi(q, 1)), z = rounded<Input>(psi(q, 2));
    float norm = __fadd_rn(__fadd_rn(x.r * x.r, __fadd_rn(y.r * y.r, y.i * y.i)),
                           __fadd_rn(z.r * z.r, z.i * z.i));
    Pair g[4] = {
        {2 * (a.r*y.r + a.i*y.i + b.r*z.r + b.i*z.i) - norm*x.r,
         2 * (a.r*y.i - a.i*y.r + b.r*z.i - b.i*z.r)},
        {2 * round_to<C>(a.r*x.r + d.r*y.r + c.r*z.r - c.i*z.i) - norm*y.r,
         2 * round_to<C>(a.i*x.r + d.r*y.i + c.r*z.i + c.i*z.r) - norm*y.i},
        {2 * round_to<C>(b.r*x.r + c.r*y.r + c.i*y.i + d.i*z.r) - norm*z.r,
         2 * round_to<C>(b.i*x.r + c.r*y.i - c.i*y.r + d.i*z.i) - norm*z.i},
        c,
    };
    #pragma unroll
    for (int mode = 0; mode < 4; ++mode) {
        tile.path[mode][dir][pixel] = round_to<C>(g[mode].r);
        tile.path[mode][dir + 4][pixel] = round_to<C>(g[mode].i);
    }
}

__device__ Pair product(Pair a, Pair b) {
    return {a.r*b.r - a.i*b.i, a.r*b.i + a.i*b.r};
}

template <typename C, typename Input, class Tile>
__device__ void methodb_contract_adjoint(Tile& tile, Pair* state, int pixel, int dir) {
    Pair a = rounded<Input>(state[0]), b = rounded<Input>(state[1]);
    Pair d = rounded<Input>(state[2]), c = rounded<Input>(state[3]);
    float4 q = tile.q[pixel];
    Pair x = rounded<Input>(psi(q, 0)), y = rounded<Input>(psi(q, 1)), z = rounded<Input>(psi(q, 2));
    Pair g[4];
    #pragma unroll
    for (int mode = 0; mode < 4; ++mode) {
        g[mode] = rounded<C>({tile.path[mode][dir][pixel], tile.path[mode][dir + 4][pixel]});
    }
    Pair h[3] = {{2*g[0].r, 2*g[0].i}, {2*g[1].r, 2*g[1].i}, {2*g[2].r, 2*g[2].i}};
    state[0] = rounded<Input>(add(product(h[1], conj(x)), product(conj(h[0]), y)));
    state[1] = rounded<Input>(add(product(h[2], conj(x)), product(conj(h[0]), z)));
    state[2] = rounded<Input>({h[1].r*y.r + h[1].i*y.i, h[2].r*z.r + h[2].i*z.i});
    state[3] = rounded<Input>(add(add(product(h[1], conj(z)), product(conj(h[2]), y)), g[3]));
    Pair dy = add(add(product(a, h[0]), product(c, h[2])), {d.r*h[1].r, d.r*h[1].i});
    Pair dz = add(add(product(b, h[0]), product(conj(c), h[1])), {d.i*h[2].r, d.i*h[2].i});
    float norm = x.r*x.r + (y.r*y.r + y.i*y.i) + (z.r*z.r + z.i*z.i);
    float dn = -(g[0].r*x.r + g[1].r*y.r + g[1].i*y.i + g[2].r*z.r + g[2].i*z.i);
    float4 old = tile.dq[pixel];
    tile.dq[pixel] = make_float4(
        old.x + round_to<Input>(dy.r - norm*g[1].r + 2*dn*y.r) * kInvSqrtTwo,
        old.y + round_to<Input>(dz.r - norm*g[2].r + 2*dn*z.r) * kInvSqrtTwo,
        old.z + round_to<Input>(dy.i - norm*g[1].i + 2*dn*y.i) * kInvSqrtTwo,
        old.w + round_to<Input>(dz.i - norm*g[2].i + 2*dn*z.i) * kInvSqrtTwo);
}

template <int H, int W, int N, int R, int P, typename D, typename T, bool Exact, int Precision, bool Backward>
__device__ void methodb_flash(
    MethodBTile<H, W, N, R, P, Backward>& tile, const D* raw, const Pair* px, const Pair* py,
    const T* wi, const T* bi, const T* wo, const T* bo, T* out, const T* dy,
    D* d_raw, float* da, float* dw
) {
    using C = typename ContractionType<Exact && Precision != 0, __nv_bfloat16>::type;
    using Input = typename ContractionType<Exact && Precision == 1, __nv_bfloat16>::type;
    constexpr int area = H * W, pitch = W | 1, groups = R / 4;
    constexpr int slots = 11 * N + 2;
    int index = blockIdx.x * P + threadIdx.x / R;
    int pole = index % kPoles, image = index / kPoles;
    int tid = threadIdx.x % R, lane = tid % 4, group = tid / 4;
    bool real = lane == 2;
    auto reverse = [=](Pair a, int direction) { return direction && !real ? conj(a) : a; };
    auto decay_grad = [=](Pair g, Pair previous) {
        return real ? Pair{g.r * previous.r, g.i * previous.i} : pole_gradient(g, previous);
    };
    Pair ax = px[pole * 4 + lane], ay = py[pole * 4 + lane];
    raw += image * area * 128 + 2 * pole;
    for (int p = tid; p < area; p += R) {
        float4 input = load_drive(raw + p * 128);
        tile.q[p] = multiply(input, normalization_scale<Exact>(input));
        if constexpr (Backward) tile.dq[p] = make_float4(0, 0, 0, 0);
    }
    tile.sync();

    auto horizontal = [&](Pair a, int direction) {
        for (int y = group; y < H; y += groups) {
            Pair state{};
            for (int n = 0; n < W; ++n) {
                int x = direction ? W - 1 - n : n;
                state = methodb_step(a, state, methodb_drive<Exact>(tile.q[y*W+x], lane), real);
                tile.h[(y * pitch + x) * 4 + lane] = state;
            }
        }
        tile.sync();
    };
    auto vertical = [&](Pair a, int direction) {
        for (int x = group; x < W; x += groups) {
            Pair state{};
            for (int n = 0; n < H; ++n) {
                int y = direction ? H - 1 - n : n;
                int s = (y * pitch + x) * 4 + lane;
                state = methodb_step(a, state, tile.h[s], real);
                tile.v[s] = state;
            }
        }
        tile.sync();
    };
    for (int h = 0; h < 2; ++h) {
        horizontal(reverse(ax, h), h);
        for (int v = 0; v < 2; ++v) {
            vertical(reverse(ay, v), v);
            for (int p = tid; p < area; p += R) {
                methodb_contract<C, Input>(tile, tile.v + (p/W*pitch + p%W)*4, p, 2*v+h);
            }
            tile.sync();
        }
    }
    int io = image * area * 256 + pole * 4;
    path_mlp<N, T, R, Exact, Backward>(tile, wi + pole*32*N, bi + pole*4*N,
        wo + pole*8*N, bo + pole*8, Backward ? nullptr : out + io,
        Backward ? dy + io : nullptr, Backward ? dw + index*4*slots : nullptr);

    if constexpr (Backward) {
        tile.sync();
        Pair dx{}, dy_pole{};
        for (int h = 1; h >= 0; --h) {
            Pair a = reverse(ax, h);
            if (!h) horizontal(a, h);
            for (int v = 1; v >= 0; --v) {
                Pair b = reverse(ay, v);
                if (!(h && v)) vertical(b, v);
                // Overwrite each consumed quadrant with its local state adjoints.
                for (int p = tid; p < area; p += R) {
                    int s = (p/W*pitch + p%W)*4;
                    Pair local[4] = {tile.v[s], tile.v[s+1], tile.v[s+2], tile.v[s+3]};
                    methodb_contract_adjoint<C, Input>(tile, local, p, 2*v+h);
                    for (int j = 0; j < 4; ++j) {
                        tile.path[j][2*v+h][p] = local[j].r;
                        tile.path[j][2*v+h+4][p] = local[j].i;
                    }
                }
                tile.sync();
                Pair grad{};
                for (int x = group; x < W; x += groups) {
                    Pair adj{};
                    for (int n = 0; n < H; ++n) {
                        int y = v ? n : H - 1 - n;
                        int p = y*W+x, s = (y*pitch+x)*4+lane;
                        Pair local{tile.path[lane][2*v+h][p], tile.path[lane][2*v+h+4][p]};
                        adj = methodb_step(reverse(b, 1), adj, local, real);
                        if (n+1 < H) {
                            grad = add(grad, decay_grad(adj, tile.v[s + (v ? pitch : -pitch)*4]));
                        }
                        tile.dh[s] = v ? adj : add(tile.dh[s], adj);
                    }
                }
                dy_pole = add(dy_pole, reverse(grad, v));
                tile.sync();
            }
            Pair grad{};
            for (int y = group; y < H; y += groups) {
                Pair adj{};
                for (int n = 0; n < W; ++n) {
                    int x = h ? n : W - 1 - n;
                    int p = y*W+x, s = (y*pitch+x)*4+lane;
                    adj = methodb_step(reverse(a, 1), adj, tile.dh[s], real);
                    if (n+1 < W) grad = add(grad, decay_grad(adj, tile.h[s + (h ? 4 : -4)]));
                    methodb_drive_adjoint(tile.q[p], adj, lane, tile.dq + p);
                }
            }
            dx = add(dx, reverse(grad, h));
            tile.sync();
        }
        d_raw += image * area * 128 + 2 * pole;
        for (int p = tid; p < area; p += R) {
            float4 q = tile.q[p], g = tile.dq[p];
            float scale = normalization_scale<Exact>(load_drive(raw + p*128));
            float dot = g.x*q.x + g.y*q.y + g.z*q.z + g.w*q.w;
            d_raw[p*128] = convert<D>(scale * (g.x - dot*q.x));
            d_raw[p*128+1] = convert<D>(scale * (g.y - dot*q.y));
            d_raw[p*128+64] = convert<D>(scale * (g.z - dot*q.z));
            d_raw[p*128+65] = convert<D>(scale * (g.w - dot*q.w));
        }
        Pair gradients[2] = {dx, dy_pole};
        for (int axis = 0; axis < 2; ++axis) {
            Pair g = gradients[axis];
            for (int offset = 16; offset >= 4; offset /= 2) {
                g.r += __shfl_down_sync(0xffffffff, g.r, offset);
                g.i += __shfl_down_sync(0xffffffff, g.i, offset);
            }
            if (tid % 32 < 4) {
                tile.pole_partials[tid/32][axis][2*lane] = g.r;
                tile.pole_partials[tid/32][axis][2*lane+1] = g.i;
            }
        }
        tile.sync();
        if (tid < 16) {
            float result = 0;
            for (int warp = 0; warp < R/32; ++warp) {
                result += tile.pole_partials[warp][tid/8][tid%8];
            }
            da[index*16 + tid] = result;
        }
    }
}

#define METHODB(H, W, N, R, P, D, T, EXACT, PRECISION)                                  \
extern "C" __global__ __launch_bounds__(R * P) void methodb_forward(                 \
    const D* raw, const Pair* px, const Pair* py, const T* wi, const T* bi,            \
    const T* wo, const T* bo, T* out) {                                             \
    extern __shared__ __align__(16) char storage[];                                \
    using Tile = MethodBTile<H, W, N, R, P, false>;                                 \
    auto& tile = reinterpret_cast<Tile*>(storage)[threadIdx.x / R];                 \
    methodb_flash<H, W, N, R, P, D, T, EXACT, PRECISION, false>(                          \
        tile, raw, px, py, wi, bi, wo, bo, out, nullptr, nullptr, nullptr, nullptr);  \
}                                                                                 \
extern "C" __global__ __launch_bounds__(R * P) void methodb_backward(                \
    const D* raw, const Pair* px, const Pair* py, const T* wi, const T* bi,            \
    const T* wo, const T* bo, const T* dy, D* d_raw, float* da, float* dw) {          \
    extern __shared__ __align__(16) char storage[];                                \
    using Tile = MethodBTile<H, W, N, R, P, true>;                                  \
    auto& tile = reinterpret_cast<Tile*>(storage)[threadIdx.x / R];                 \
    methodb_flash<H, W, N, R, P, D, T, EXACT, PRECISION, true>(                           \
        tile, raw, px, py, wi, bi, wo, bo, nullptr, dy, d_raw, da, dw);              \
}
