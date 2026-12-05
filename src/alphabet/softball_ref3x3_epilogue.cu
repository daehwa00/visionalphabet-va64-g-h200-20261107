// Compiled with softball_ref3x3_flash.cu. Paths and their adjoints share
// one CTA buffer. Only raw drives, poles and MLP parameters survive forward.

#ifndef SOFTBALL_SHARED_MLP_ONLY

template <int Height, int Width, int Hidden, int Threads, bool Backward>
struct EpilogueTile {
    static constexpr int kArea = Height * Width;
    static constexpr int kPathPitch = kArea | 1;
    Scratch<Height, Width, Backward> scan;
    float path[4][8][kPathPitch];
    float weights[4][11 * Hidden + 2];
    float weight_partials[Backward && Threads > 128 ? (Threads / 32) * (11 * Hidden + 2) : 1];
    float pole_partials[Threads / 32][4];

    __device__ void sync() const { __syncthreads(); }
};

// Store every other vertical state. The reverse pass regenerates the
// intervening states with the same recurrence, never by inverting a pole.
template <int Hidden, int Threads, typename Path>
struct CompactBackwardTile {
    static constexpr int kArea = 14 * 14;
    static constexpr int kPathPitch = kArea | 1;
    static constexpr int kRow = 14 * 8;
    static constexpr int kSlots = 11 * Hidden + 2;
    static constexpr int kCheckpoints = 6;
    struct Scan {
        Pair h[14 * kRow];
        Pair v[kCheckpoints * kRow];
        float4 q[kArea];
        union {
            struct {
                Pair dh[14 * kRow];
                float4 dq[kArea];
            } adjoint;
            struct {
                float weights[4][kSlots];
                float weight_partials[(Threads / 32) * kSlots];
            } mlp;
        } phase;

        __device__ Pair* dh() { return phase.adjoint.dh; }
        __device__ float4* dq() { return phase.adjoint.dq; }
    } scan;
    Path path[4][8][kPathPitch];
    float pole_partials[Threads / 32][4];

    struct MlpView {
        static constexpr int kArea = CompactBackwardTile::kArea;
        Path (&path)[4][8][kPathPitch];
        float (&weights)[4][kSlots];
        float* weight_partials;
        __device__ void sync() const { __syncthreads(); }
    };

    __device__ MlpView mlp() {
        return {path, scan.phase.mlp.weights, scan.phase.mlp.weight_partials};
    }
};

#endif  // SOFTBALL_SHARED_MLP_ONLY

template <bool Exact>
__device__ float normalization_scale(float4 raw) {
    float a = diagonal<Exact>(raw.x, raw.z), b = diagonal<Exact>(raw.y, raw.w);
    return rsqrtf(__fadd_rn(__fadd_rn(a, b), 1.f));
}

__device__ float4 multiply(float4 q, float scale) {
    return make_float4(q.x * scale, q.y * scale, q.z * scale, q.w * scale);
}

template <typename D>
__device__ float4 load_drive(const D* raw) {
    return make_float4(float(raw[0]), float(raw[1]), float(raw[64]), float(raw[65]));
}

#if __CUDA_ARCH__ >= 800
struct MlpFragment {
    float x, y, z, w;
};

__device__ unsigned bf16_pair(float x, float y) {
    return unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(x)))
           | (unsigned(__bfloat16_as_ushort(__float2bfloat16_rn(y))) << 16);
}

__device__ MlpFragment mlp_mma(unsigned a0, unsigned a1, unsigned b,
                               MlpFragment c = {}) {
    MlpFragment d;
    asm("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%8,%9,%10};"
        : "=f"(d.x), "=f"(d.y), "=f"(d.z), "=f"(d.w)
        : "r"(a0), "r"(a1), "r"(b), "f"(c.x), "f"(c.y), "f"(c.z), "f"(c.w));
    return d;
}

__device__ unsigned transposed_pair(float x, float y, int row, int column) {
    int lane = 4 * column + row / 2;
    float x0 = __shfl_sync(0xffffffff, x, lane);
    float x1 = __shfl_sync(0xffffffff, x, lane + 4);
    float y0 = __shfl_sync(0xffffffff, y, lane);
    float y1 = __shfl_sync(0xffffffff, y, lane + 4);
    return row % 2 ? bf16_pair(y0, y1) : bf16_pair(x0, x1);
}

__device__ float bias_sum(float x) {
    x += __shfl_xor_sync(0xffffffff, x, 4);
    x += __shfl_xor_sync(0xffffffff, x, 8);
    return x + __shfl_xor_sync(0xffffffff, x, 16);
}

__device__ float bf16_bias(float x, float bias) {
    return round_to<__nv_bfloat16>(round_to<__nv_bfloat16>(x) + bias);
}

__device__ float silu_bf16(float x) {
    return x / (1.f + expf(-x));
}

__device__ float silu_adjoint(float x, float dy) {
    float sigmoid = 1.f / (1.f + expf(-x));
    return round_to<__nv_bfloat16>(dy) * sigmoid * (1.f + x * (1.f - sigmoid));
}

template <int Hidden, int Threads, bool Backward, class Tile>
__device__ void path_mlp_tensorcore(Tile& sm, __nv_bfloat16* out, const __nv_bfloat16* dy,
                                   float* dw) {
    constexpr int warps = Threads / 32;
    constexpr int shards = warps > 4 ? warps / 4 : 1;
    constexpr int mode_stride = warps < 4 ? warps : 4;
    constexpr int slots = 11 * Hidden + 2;
    int warp = (threadIdx.x % Threads) / 32;
    int row = threadIdx.x % 32 / 4, col = 2 * (threadIdx.x % 4);

    for (int mode = warp % 4; mode < 4; mode += mode_stride) {
        const float* w = sm.weights[mode];
        MlpFragment dwi[Hidden / 8]{}, dwo[Hidden / 8]{};
        float2 dbi[Hidden / 8]{};
        float2 dbo{};

        for (int base = 16 * (warp / 4); base < Tile::kArea; base += 16 * shards) {
            int p0 = base + row, p1 = base + row + 8;
            bool v0 = p0 < Tile::kArea, v1 = p1 < Tile::kArea;
            MlpFragment x{
                v0 ? float(sm.path[mode][col][p0]) : 0.f,
                v0 ? float(sm.path[mode][col + 1][p0]) : 0.f,
                v1 ? float(sm.path[mode][col][p1]) : 0.f,
                v1 ? float(sm.path[mode][col + 1][p1]) : 0.f,
            };
            unsigned a0 = bf16_pair(x.x, x.y), a1 = bf16_pair(x.z, x.w);
            MlpFragment grad{}, y{}, dx{};
            if constexpr (Backward) {
                if (col == 0) {
                    if (v0) {
                        grad.x = float(dy[p0 * 256 + mode]);
                        grad.y = float(dy[p0 * 256 + 128 + mode]);
                    }
                    if (v1) {
                        grad.z = float(dy[p1 * 256 + mode]);
                        grad.w = float(dy[p1 * 256 + 128 + mode]);
                    }
                    dbo.x += grad.x + grad.z;
                    dbo.y += grad.y + grad.w;
                }
            }

            #pragma unroll
            for (int part = 0; part < Hidden / 8; ++part) {
                int h_row = 8 * part + row, h_col = 8 * part + col;
                const float* wi = w + 8 * h_row;
                const float* bi = w + 8 * Hidden + h_col;
                const float* wo = w + 9 * Hidden + h_col;
                MlpFragment z = mlp_mma(a0, a1, bf16_pair(wi[col], wi[col + 1]));
                z = {bf16_bias(z.x, bi[0]), bf16_bias(z.y, bi[1]),
                     bf16_bias(z.z, bi[0]), bf16_bias(z.w, bi[1])};
                MlpFragment act{silu_bf16(z.x), silu_bf16(z.y), silu_bf16(z.z), silu_bf16(z.w)};
                if constexpr (Backward) {
                    unsigned w2t = col == 0 ? bf16_pair(w[9 * Hidden + h_row],
                                                        w[10 * Hidden + h_row]) : 0;
                    MlpFragment dh = mlp_mma(bf16_pair(grad.x, grad.y),
                                             bf16_pair(grad.z, grad.w), w2t);
                    MlpFragment dz{
                        round_to<__nv_bfloat16>(silu_adjoint(z.x, dh.x)),
                        round_to<__nv_bfloat16>(silu_adjoint(z.y, dh.y)),
                        round_to<__nv_bfloat16>(silu_adjoint(z.z, dh.z)),
                        round_to<__nv_bfloat16>(silu_adjoint(z.w, dh.w)),
                    };
                    dbi[part].x += dz.x + dz.z;
                    dbi[part].y += dz.y + dz.w;

                    const float* wt = w + (8 * part + col) * 8 + row;
                    dx = mlp_mma(bf16_pair(dz.x, dz.y), bf16_pair(dz.z, dz.w),
                                 bf16_pair(wt[0], wt[8]), dx);
                    dwi[part] = mlp_mma(transposed_pair(dz.x, dz.y, row, col), 0,
                                        transposed_pair(x.x, x.y, row, col), dwi[part]);
                    dwi[part] = mlp_mma(transposed_pair(dz.z, dz.w, row, col), 0,
                                        transposed_pair(x.z, x.w, row, col), dwi[part]);
                    dwo[part] = mlp_mma(transposed_pair(grad.x, grad.y, row, col), 0,
                                        transposed_pair(act.x, act.y, row, col), dwo[part]);
                    dwo[part] = mlp_mma(transposed_pair(grad.z, grad.w, row, col), 0,
                                        transposed_pair(act.z, act.w, row, col), dwo[part]);
                } else {
                    const float* w2 = row < 2 ? wo + row * Hidden : wo;
                    unsigned b = row < 2 ? bf16_pair(w2[0], w2[1]) : 0;
                    y = mlp_mma(bf16_pair(act.x, act.y), bf16_pair(act.z, act.w), b, y);
                }
            }

            if constexpr (Backward) {
                if (v0) {
                    sm.path[mode][col][p0] = round_to<__nv_bfloat16>(dx.x);
                    sm.path[mode][col + 1][p0] = round_to<__nv_bfloat16>(dx.y);
                }
                if (v1) {
                    sm.path[mode][col][p1] = round_to<__nv_bfloat16>(dx.z);
                    sm.path[mode][col + 1][p1] = round_to<__nv_bfloat16>(dx.w);
                }
            } else if (col == 0) {
                float b0 = w[11 * Hidden], b1 = w[11 * Hidden + 1];
                if (v0) {
                    out[p0 * 256 + mode] = convert<__nv_bfloat16>(bf16_bias(y.x, b0));
                    out[p0 * 256 + 128 + mode] = convert<__nv_bfloat16>(bf16_bias(y.y, b1));
                }
                if (v1) {
                    out[p1 * 256 + mode] = convert<__nv_bfloat16>(bf16_bias(y.z, b0));
                    out[p1 * 256 + 128 + mode] = convert<__nv_bfloat16>(bf16_bias(y.w, b1));
                }
            }
        }

        if constexpr (Backward) {
            float* partial = Threads > 128 ? sm.weight_partials + warp * slots
                                             : dw + mode * slots;
            for (int part = 0; part < Hidden / 8; ++part) {
                int hidden = 8 * part + col;
                partial[(8 * part + row) * 8 + col] = dwi[part].x;
                partial[(8 * part + row) * 8 + col + 1] = dwi[part].y;
                if (row < 2) {
                    partial[(9 + row) * Hidden + hidden] = dwo[part].x;
                    partial[(9 + row) * Hidden + hidden + 1] = dwo[part].y;
                }
                float b0 = bias_sum(dbi[part].x), b1 = bias_sum(dbi[part].y);
                if (row == 0) {
                    partial[8 * Hidden + hidden] = b0;
                    partial[8 * Hidden + hidden + 1] = b1;
                }
            }
            float b0 = bias_sum(dbo.x), b1 = bias_sum(dbo.y);
            if (row == 0 && col == 0) {
                partial[11 * Hidden] = b0;
                partial[11 * Hidden + 1] = b1;
            }
        }
    }
}
#endif

template <typename T> constexpr bool kBfloat16 = false;
template <> constexpr bool kBfloat16<__nv_bfloat16> = true;

template <int Hidden, typename T, int Threads, bool Exact, bool Backward, class Tile>
__device__ void path_mlp(Tile& sm, const T* wi, const T* bi, const T* wo,
                         const T* bo, T* out, const T* dy, float* dw) {
    // A warp owns one mode and four pixels. Each eight-lane group
    // distributes hidden units over lanes and keeps their gradients live.
    constexpr int warps = Threads / 32;
    constexpr int shards = warps > 4 ? warps / 4 : 1;
    constexpr int mode_stride = warps < 4 ? warps : 4;
    constexpr int slots = 11 * Hidden + 2;
    int warp = (threadIdx.x % Threads) / 32, lane = threadIdx.x % 8, pixel_group = threadIdx.x % 32 / 8;
    for (int j = threadIdx.x % Threads; j < 4 * slots; j += Threads) {
        int mode = j / slots, i = j % slots;
        float value;
        if (i < 8 * Hidden) value = float(wi[mode * 8 * Hidden + i]);
        else if (i < 9 * Hidden) value = float(bi[mode * Hidden + i - 8 * Hidden]);
        else if (i < 11 * Hidden) value = float(wo[mode * 2 * Hidden + i - 9 * Hidden]);
        else value = float(bo[mode * 2 + i - 11 * Hidden]);
        sm.weights[mode][i] = value;
    }
    sm.sync();

    #if __CUDA_ARCH__ >= 800
    if constexpr (Exact && kBfloat16<T>) {
        path_mlp_tensorcore<Hidden, Threads, Backward>(sm, out, dy, dw);
    } else
    #endif
    {
        for (int mode = warp % 4; mode < 4; mode += mode_stride) {
            const float* weights = sm.weights[mode];
            float dw_in[Hidden / 8][8]{}, db_in[Hidden / 8]{};
            float dw_out[Hidden / 8][2]{}, db_out[2]{};

            for (int base = 4 * (warp / 4); base < Tile::kArea; base += 4 * shards) {
                int p = base + pixel_group;
                bool valid = p < Tile::kArea;
                float x[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    x[j] = valid ? float(sm.path[mode][j][p]) : 0.f;
                if constexpr (Exact) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) x[j] = round_to<T>(x[j]);
                }
                float y[2]{}, gx[8]{};
                if constexpr (Backward) {
                    for (int i = 0; i < 2; ++i) {
                        y[i] = valid ? float(dy[p * 256 + i * 128 + mode]) : 0.f;
                        db_out[i] += y[i];
                    }
                }
                float sum[2]{};
                #pragma unroll
                for (int part = 0; part < Hidden / 8; ++part) {
                    int h = lane + part * 8;
                    float value = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        value = fmaf(x[j], weights[h * 8 + j], value);
                    value = round_to<T>(round_to<T>(value) + weights[8 * Hidden + h]);
                    float sigmoid = 1.f / (1.f + expf(-value));
                    float act = round_to<T>(value * sigmoid);
                    float w0 = weights[9 * Hidden + h], w1 = weights[10 * Hidden + h];
                    if constexpr (Backward) {
                        dw_out[part][0] = fmaf(y[0], act, dw_out[part][0]);
                        dw_out[part][1] = fmaf(y[1], act, dw_out[part][1]);
                        float da = round_to<T>(fmaf(y[0], w0, y[1] * w1));
                        float gz = round_to<T>(da * sigmoid * (1.f + value * (1.f - sigmoid)));
                        db_in[part] += gz;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dw_in[part][j] = fmaf(gz, x[j], dw_in[part][j]);
                            gx[j] = fmaf(gz, weights[h * 8 + j], gx[j]);
                        }
                    } else {
                        sum[0] = fmaf(act, w0, sum[0]);
                        sum[1] = fmaf(act, w1, sum[1]);
                    }
                }

                if constexpr (Backward) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        gx[j] = group_sum(gx[j]);
                    if (valid) sm.path[mode][lane][p] = Exact ? round_to<T>(gx[lane]) : gx[lane];
                } else {
                    for (int i = 0; i < 2; ++i) {
                        float value = group_sum(sum[i]);
                        if (valid && lane == i)
                            out[p * 256 + i * 128 + mode] =
                                convert<T>(round_to<T>(value) + weights[11 * Hidden + i]);
                    }
                }
            }

            if constexpr (Backward) {
                float* partial = Threads > 128 ? sm.weight_partials + warp * slots
                                                 : dw + mode * slots;
                auto write = [&](int offset, float x) {
                    x += __shfl_xor_sync(0xffffffff, x, 8);
                    x += __shfl_xor_sync(0xffffffff, x, 16);
                    if (pixel_group == 0) partial[offset] = x;
                };
                #pragma unroll
                for (int part = 0; part < Hidden / 8; ++part) {
                    int h = lane + part * 8;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j)
                        write(h * 8 + j, dw_in[part][j]);
                    write(8 * Hidden + h, db_in[part]);
                    write(9 * Hidden + h, dw_out[part][0]);
                    write(10 * Hidden + h, dw_out[part][1]);
                }
                for (int i = 0; i < 2; ++i) {
                    float value = db_out[i];
                    value += __shfl_xor_sync(0xffffffff, value, 8);
                    value += __shfl_xor_sync(0xffffffff, value, 16);
                    if (pixel_group == 0 && lane == i) partial[11 * Hidden + i] = value;
                }
            }
        }
    }
    if constexpr (Backward && shards > 1) {
        sm.sync();
        for (int j = threadIdx.x % Threads; j < 4 * slots; j += Threads) {
            float sum = 0;
            for (int i = 0; i < shards; ++i) sum += sm.weight_partials[j + i * 4 * slots];
            dw[j] = sum;
        }
    }
}

template <bool Exact, typename D> struct ContractionType { using type = D; };
template <typename D> struct ContractionType<false, D> { using type = float; };

#ifndef SOFTBALL_SHARED_MLP_ONLY
template <int Height, int Width, int Hidden, int Threads, typename D, typename T,
          bool Exact, bool PromoteSum, bool Backward, class PoleLayout, bool Compact, class Tile>
__device__ void flash_mlp(
    Tile& tile, const D* raw,
    const float* xr, const float* xi, const float* yr, const float* yi,
    const T* wi, const T* bi, const T* wo, const T* bo,
    T* out, const T* dy, D* d_raw, float* da, float* dw
) {
    using C = typename ContractionType<Exact, D>::type;
    auto& sm = tile.scan;
    constexpr int area = Height * Width;
    constexpr int pitch = Compact ? Width : Width | 1;
    auto query_grad = [&]() {
        if constexpr (Compact) return sm.dq();
        else return sm.dq + 0;
    };
    auto horizontal_grad = [&]() {
        if constexpr (Compact) return sm.dh();
        else return sm.dh + 0;
    };
    constexpr int subgroups = Threads / 8;
    int image = blockIdx.x / kPoles, pole = blockIdx.x % kPoles;
    int group = threadIdx.x / 8, lane = threadIdx.x % 8;
    const int coefficient = PoleLayout::index(pole, lane);
    Pair horizontal_pole{xr[coefficient], xi[coefficient]};
    Pair vertical_pole{yr[coefficient], yi[coefficient]};
    raw += image * area * 128 + 2 * pole;
    auto scan_slot = [&](int row, int col) {
        // Swap adjacent columns on odd rows to preserve the bank
        // distribution of the padded layout without allocating a padding column.
        return (row * pitch + (Compact ? col ^ (row & 1) : col)) * 8 + lane;
    };
    for (int p = threadIdx.x; p < area; p += Threads) {
        float4 input = load_drive(raw + p * 128);
        sm.q[p] = multiply(input, normalization_scale<Exact>(input));
        if constexpr (Backward && !Compact) query_grad()[p] = make_float4(0, 0, 0, 0);
    }
    __syncthreads();

    auto horizontal = [&](Pair ax, int hdir) {
        for (int row = group; row < Height; row += subgroups) {
            Pair state{};
            for (int n = 0; n < Width; ++n) {
                int x = hdir ? Width - n - 1 : n;
                state = step(ax, state, drive<Exact>(sm.q[row * Width + x], lane));
                sm.h[scan_slot(row, x)] = state;
            }
        }
        __syncthreads();
    };

    for (int hdir = 0; hdir < 2; ++hdir) {
        horizontal(directional_pole(horizontal_pole, hdir), hdir);
        for (int vdir = 0; vdir < 2; ++vdir) {
            Pair ay = directional_pole(vertical_pole, vdir);
            int dir = 2 * vdir + hdir;
            for (int c = group / 4 * 4; c < Width; c += subgroups) {
                bool valid = c + group % 4 < Width;
                int column = valid ? c + group % 4 : 0;
                Pair state{};
                for (int n = 0; n < Height; ++n) {
                    int y = vdir ? Height - n - 1 : n;
                    int p = y * Width + column;
                    state = step(ay, state, sm.h[scan_slot(y, column)]);
                    Pair value = contract_value<C, PromoteSum>(sm.q[p], state, lane);
                    if (valid && (lane < 3 || lane == 4)) {
                        int mode = lane == 4 ? 3 : lane;
                        tile.path[mode][dir][p] = value.r;
                        tile.path[mode][dir + 4][p] = value.i;
                    }
                    if constexpr (Backward) {
                        if (hdir == 1 && vdir == 1 && valid) {
                            if constexpr (Compact) {
                                if ((n & 1) && n + 1 < Height)
                                    sm.v[(n / 2 * Width + column) * 8 + lane] = state;
                            } else {
                                sm.v[scan_slot(y, column)] = state;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    int io_offset = image * area * 256 + pole * 4;
    int parameter_offset = pole * 4 * Hidden;
    const T* block_wi = wi + 8 * parameter_offset;
    const T* block_bi = bi + parameter_offset;
    const T* block_wo = wo + 2 * parameter_offset;
    const T* block_bo = bo + 8 * pole;
    T* block_out = Backward ? nullptr : out + io_offset;
    const T* block_dy = Backward ? dy + io_offset : nullptr;
    float* block_dw = Backward ? dw + blockIdx.x * 4 * (11 * Hidden + 2) : nullptr;
    if constexpr (Compact) {
        auto view = tile.mlp();
        path_mlp<Hidden, T, Threads, Exact, Backward>(
            view, block_wi, block_bi, block_wo, block_bo, block_out, block_dy, block_dw);
        __syncthreads();
        for (int p = threadIdx.x; p < area; p += Threads)
            query_grad()[p] = make_float4(0, 0, 0, 0);
    } else {
        path_mlp<Hidden, T, Threads, Exact, Backward>(
            tile, block_wi, block_bi, block_wo, block_bo, block_out, block_dy, block_dw);
    }

    if constexpr (Backward) {
        __syncthreads();
        if constexpr (Compact) {
            // Reload the poles after PathMLP so their values need not stay
            // live across that phase. Prevent the compiler merging the loads.
            auto load = [](const float* ptr) {
                float value;
                asm volatile("ld.global.f32 %0, [%1];" : "=f"(value) : "l"(ptr));
                return value;
            };
            horizontal_pole = {load(xr + coefficient), load(xi + coefficient)};
            vertical_pole = {load(yr + coefficient), load(yi + coefficient)};
        }
        Pair dx{}, dy_pole{};
        for (int hdir = 1; hdir >= 0; --hdir) {
            Pair ax = directional_pole(horizontal_pole, hdir);
            if (hdir == 0) horizontal(ax, hdir);
            for (int vdir = 1; vdir >= 0; --vdir) {
                Pair ay = directional_pole(vertical_pole, vdir);
                int dir = 2 * vdir + hdir;
                for (int c = group / 4 * 4; c < Width; c += subgroups) {
                    bool valid = c + group % 4 < Width;
                    int column = valid ? c + group % 4 : 0;
                    if (!(hdir == 1 && vdir == 1)) {
                        Pair state{};
                        for (int n = 0; n < Height; ++n) {
                            int y = vdir ? Height - n - 1 : n;
                            int slot = scan_slot(y, column);
                            state = step(ay, state, sm.h[slot]);
                            if (valid) {
                                if constexpr (Compact) {
                                    if ((n & 1) && n + 1 < Height)
                                        sm.v[(n / 2 * Width + column) * 8 + lane] = state;
                                } else {
                                    sm.v[slot] = state;
                                }
                            }
                        }
                    }
                    Pair adj{}, decay{}, replay{};
                    auto checkpoint = [&](int t) {
                        return sm.v[(t / 2 * Width + column) * 8 + lane];
                    };
                    if constexpr (Compact) {
                        if (valid) {
                            replay = step(ay, checkpoint(Height - 3),
                                          sm.h[scan_slot(vdir ? 1 : Height - 2, column)]);
                            replay = step(ay, replay,
                                          sm.h[scan_slot(vdir ? 0 : Height - 1, column)]);
                        }
                    }
                    for (int n = 0; n < Height; ++n) {
                        int y = vdir ? n : Height - n - 1;
                        int p = y * Width + column, slot = scan_slot(y, column);
                        Pair g{}, skip{};
                        if (valid && lane < 3)
                            g = rounded<C>({tile.path[lane][dir][p], tile.path[lane][dir + 4][p]});
                        if (valid && lane == 4)
                            skip = rounded<C>({tile.path[3][dir][p], tile.path[3][dir + 4][p]});
                        Pair state = Compact ? replay : (valid ? sm.v[slot] : Pair{});
                        Pair local = contract_gradient<C>(g, skip, sm.q[p],
                            state, lane, query_grad() + p, valid);
                        adj = step({ay.r, -ay.i}, adj, local);
                        if (valid) {
                            if (n + 1 < Height) {
                                Pair prev;
                                if constexpr (Compact) {
                                    const int t = Height - 2 - n;
                                    if (t & 1) {
                                        prev = checkpoint(t);
                                    } else {
                                        Pair before = t ? checkpoint(t - 1) : Pair{};
                                        prev = step(ay, before,
                                            sm.h[scan_slot(vdir ? Height - 1 - t : t, column)]);
                                    }
                                    replay = prev;
                                } else {
                                    prev = sm.v[slot + (vdir ? pitch : -pitch) * 8];
                                }
                                decay = add(decay, pole_gradient(adj, prev));
                            }
                            horizontal_grad()[slot] = vdir ? adj : add(horizontal_grad()[slot], adj);
                        }
                    }
                    dy_pole = add(dy_pole, {decay.r, vdir ? -decay.i : decay.i});
                }
            }
            __syncthreads();

            for (int row = group; row < Height; row += subgroups) {
                Pair adj{}, decay{};
                for (int n = 0; n < Width; ++n) {
                    int x = hdir ? n : Width - n - 1;
                    int p = row * Width + x, slot = scan_slot(row, x);
                    adj = step({ax.r, -ax.i}, adj, horizontal_grad()[slot]);
                    if (n + 1 < Width) {
                        Pair prev = sm.h[scan_slot(row, x + (hdir ? 1 : -1))];
                        decay = add(decay, pole_gradient(adj, prev));
                    }
                    drive_adjoint(sm.q[p], adj, lane, query_grad() + p);
                }
                dx = add(dx, {decay.r, hdir ? -decay.i : decay.i});
            }
            __syncthreads();
        }

        d_raw += image * area * 128 + 2 * pole;
        for (int p = threadIdx.x; p < area; p += Threads) {
            float4 input = load_drive(raw + p * 128);
            float scale = normalization_scale<Exact>(input);
            float4 q = sm.q[p], g = query_grad()[p];
            float dot = g.x * q.x + g.y * q.y + g.z * q.z + g.w * q.w;
            d_raw[p * 128] = convert<D>(scale * (g.x - dot * q.x));
            d_raw[p * 128 + 1] = convert<D>(scale * (g.y - dot * q.y));
            d_raw[p * 128 + 64] = convert<D>(scale * (g.z - dot * q.z));
            d_raw[p * 128 + 65] = convert<D>(scale * (g.w - dot * q.w));
        }
        if constexpr (PoleLayout::kShared) {
            float vals[4] = {dx.r, dx.i, dy_pole.r, dy_pole.i};
            for (int i = 0; i < 4; ++i) {
                float value = vals[i];
                for (int offset = 16; offset > 0; offset /= 2)
                    value += __shfl_down_sync(0xffffffff, value, offset);
                if (threadIdx.x % 32 == 0) tile.pole_partials[threadIdx.x / 32][i] = value;
            }
            __syncthreads();
            if (threadIdx.x < 4) {
                int i = threadIdx.x;
                float value = 0;
                for (int j = 0; j < Threads / 32; ++j) value += tile.pole_partials[j][i];
                da[blockIdx.x * 4 + i] = value;
            }
        } else {
            PoleLayout::template reduce<Height, Width, Threads>(dx, dy_pole, sm.h, da);
        }
    }
}

template <bool, class A, class B> struct SelectType { using type = A; };
template <class A, class B> struct SelectType<false, A, B> { using type = B; };

#ifndef SOFTBALL_LEGACY_BACKWARD
#define SOFTBALL_LEGACY_BACKWARD 0
#endif

template <int H, int W, int R, int N, class T, bool Exact>
constexpr bool kCompactBackward =
    H == 14 && W == 14 && R == 512 && N == 8 && Exact && kBfloat16<T> &&
    !SOFTBALL_LEGACY_BACKWARD;

#define EPILOGUE_LAYOUT(H, W, R, N, D, T, EXACT, PROMOTE, LAYOUT)                                  \
extern "C" __global__ __launch_bounds__(R) void mlp_forward(const D* raw, const float* xr,         \
    const float* xi, const float* yr, const float* yi, const T* wi, const T* bi,                   \
    const T* wo, const T* bo, T* out) {                                                            \
    __shared__ EpilogueTile<H, W, N, R, false> tile;                                               \
    flash_mlp<H, W, N, R, D, T, EXACT, PROMOTE, false, LAYOUT, false>(                                    \
        tile, raw, xr, xi, yr, yi, wi, bi, wo, bo, out, nullptr, nullptr, nullptr, nullptr);       \
}                                                                                                  \
extern "C" __global__ __launch_bounds__(R, kCompactBackward<H, W, R, N, T, EXACT> ? 2 : 0)          \
    void mlp_backward(const D* raw, const float* xr, const float* xi, const float* yr,              \
                      const float* yi, const T* wi, const T* bi, const T* wo, const T* bo,          \
                      const T* dy, D* d_raw, float* da, float* dw) {                                \
    extern __shared__ __align__(16) char storage[];                                                 \
    using Path = typename SelectType<EXACT && kBfloat16<T>, __nv_bfloat16, float>::type;     \
    constexpr bool compact = kCompactBackward<H, W, R, N, T, EXACT>;          \
    using Tile = typename SelectType<compact, CompactBackwardTile<N, R, Path>,               \
                                          EpilogueTile<H, W, N, R, true>>::type;                   \
    auto& tile = *reinterpret_cast<Tile*>(storage);                                                \
    flash_mlp<H, W, N, R, D, T, EXACT, PROMOTE, true, LAYOUT, compact>(                            \
        tile, raw, xr, xi, yr, yi, wi, bi, wo, bo, nullptr, dy, d_raw, da, dw);                    \
}

#define EPILOGUE(H, W, R, N, D, T, EXACT, PROMOTE)                                                 \
    EPILOGUE_LAYOUT(H, W, R, N, D, T, EXACT, PROMOTE, SharedPoleLayout)

#endif  // SOFTBALL_SHARED_MLP_ONLY
