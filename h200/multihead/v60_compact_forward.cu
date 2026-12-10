#include "v60_compact_forward.h"

using namespace compact_diagonal;

namespace {

template<int L, bool Coarse> struct Scratch {
    static constexpr int width = Coarse ? L / 2 : L;
    Site row[L];
    Matrix horizontal[2][L];
    Samples south[width * width][2];
    Samples north_row[width][2];
};

static_assert(sizeof(Scratch<56, false>) == 58240);
static_assert(sizeof(Scratch<56, true>) == 20160);
static_assert(sizeof(Scratch<28, false>) == 16576);
static_assert(sizeof(Scratch<28, true>) == 6944);
static_assert(sizeof(Partial) == 5 * sizeof(float));

template<int L, int Heads, bool Coarse, bool Replay = false>
__device__ void scan(const Parameters& params, Partial* partials,
                     Scratch<L, Coarse>& scratch, Packed* packed = nullptr, Matrix* history = nullptr) {
    constexpr int out = Scratch<L, Coarse>::width;
    const int b = blockIdx.x, head = blockIdx.y, x = threadIdx.x;
    const Matrix basis = load_basis(params, head);
    for (int reverse_y = 0; reverse_y < 2; ++reverse_y) {
        Matrix vertical[2] = {};
        for (int t = 0; t < L; ++t) {
            int y = reverse_y ? L - 1 - t : t;
            if (x < L)
                scratch.row[x] = prepare(params, (b * L + y) * L + x, head, Heads, basis);
            __syncthreads();
            if (x < 8) {
                int lane = x % 4, reverse_x = x / 4;
                Complex state{};
                for (int i = 0; i < L; ++i) {
                    int col = reverse_x ? L - 1 - i : i;
                    const Site& site = scratch.row[col];
                    state = advance(params, site.axis[0], 0, reverse_x, head, Heads,
                                    lane, state, site.write.e[lane]);
                    scratch.horizontal[reverse_x][col].e[lane] = state;
                }
            }
            __syncthreads();
            if constexpr (Replay) {
                if (!reverse_y && x < L) {
                    int site = ((b * L + y) * L + x) * Heads + head;
                    history[2 * site] = scratch.horizontal[0][x];
                    history[2 * site + 1] = scratch.horizontal[1][x];
                }
            }

            Samples fields[4];
            bool row_selected = !Coarse || y % 2 == 1 - reverse_y;
            if (x < L) {
                const Site& site = scratch.row[x];
                for (int d = 0; d < 2; ++d) {
                    for (int lane = 0; lane < 4; ++lane)
                        vertical[d].e[lane] = advance(params, site.axis[1], 1, reverse_y,
                            head, Heads, lane, vertical[d].e[lane], scratch.horizontal[d][x].e[lane]);
                    if (!row_selected || (Coarse && x % 2 != 1 - d))
                        continue;
                    Samples projected = project(basis, vertical[d]);
                    if (!reverse_y) {
                        int index = Coarse ? (y / 2) * out + x / 2 : y * out + x;
                        scratch.south[index][d] = projected;
                    } else if (Coarse) {
                        scratch.north_row[x / 2][d] = projected;
                    } else {
                        fields[d + 2] = projected;
                    }
                }
            }
            __syncthreads();
            if (reverse_y && row_selected && x < out) {
                int y_out = Coarse ? y / 2 : y;
                int pixel = (b * out + y_out) * out + x;
                for (int d = 0; d < 2; ++d) {
                    fields[d] = scratch.south[y_out * out + x][d];
                    if (Coarse)
                        fields[d + 2] = scratch.north_row[x][d];
                }
                if constexpr (Replay) {
                    for (int d = 0; d < 4; ++d) {
                        Packed* target = packed + (pixel * 4 + d) * 4 * Heads + 2 * head;
                        target[0] = fields[d].entry[0];
                        target[1] = fields[d].entry[1];
                        target[2 * Heads] = fields[d].entry[2];
                        target[2 * Heads + 1] = fields[d].entry[3];
                    }
                } else {
                    for (int lane = 0; lane < 2; ++lane) {
                        int mode = head * 2 + lane;
                        partials[pixel * 2 * Heads + mode] = observable(params, fields, mode, 2 * Heads);
                    }
                }
            }
            __syncthreads();
        }
    }
}

template<int Modes, typename Output>
__device__ void reduce(const Partial* partials, float eps, Output* output) {
    int mode = threadIdx.x, pixel = blockIdx.x;
    Partial item = partials[pixel * Modes + mode];
    float sum = item.power;
    for (int stride = 16; stride > 0; stride /= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, stride);
    if constexpr (Modes == 64) {
        __shared__ float sums[2];
        if (mode % 32 == 0)
            sums[mode / 32] = sum;
        __syncthreads();
        sum += sums[(mode / 32) ^ 1];
    }
    Complex value = finish(item, sum / (4.f * Modes), eps);
    if constexpr (sizeof(Output) == sizeof(float)) {
        output[pixel * 2 * Modes + mode] = value.r;
        output[pixel * 2 * Modes + Modes + mode] = value.i;
    } else {
        output[pixel * 2 * Modes + mode] = narrow(value.r);
        output[pixel * 2 * Modes + Modes + mode] = narrow(value.i);
    }
}

}  // namespace

// Grid is (batch, heads). The launcher must opt in to the computed shared size
// and compile with contraction disabled to preserve recurrence arithmetic.
#define FORWARD(L, H, C) \
extern "C" __global__ void compact_scan_##L##_##C( \
    const Packed* drive, const float* gain, const float* positive, const float* factors, \
    const float* basis, const float* poles, const float* weights, Partial* partials) { \
    extern __shared__ __align__(16) unsigned char shared[]; \
    auto& scratch = *reinterpret_cast<Scratch<L, C>*>(shared); \
    scan<L, H, C>({drive, gain, positive, factors, basis, poles, weights}, partials, scratch); \
}
FORWARD(56, 16, 0)
FORWARD(56, 16, 1)
FORWARD(28, 32, 0)
FORWARD(28, 32, 1)
#undef FORWARD

// The pinned readout narrows the non-transition result before memory
// projection. The coarse transition consumes the FP32 observable.
#define FINISH(M) \
extern "C" __global__ void compact_finish_##M##_bf16(const Partial* p, float eps, Packed* y) { \
    reduce<M>(p, eps, y); \
} \
extern "C" __global__ void compact_finish_##M##_fp32(const Partial* p, float eps, float* y) { \
    reduce<M>(p, eps, y); \
}
FINISH(32)
FINISH(64)
#undef FINISH

#define REPLAY(L, H, C) \
extern "C" __global__ void compact_replay_##L##_##C( \
    const Packed* drive, const float* gain, const float* positive, const float* factors, \
    const float* basis, const float* poles, Packed* packed, Matrix* history) { \
    extern __shared__ __align__(16) unsigned char shared[]; \
    auto& scratch = *reinterpret_cast<Scratch<L, C>*>(shared); \
    scan<L, H, C, true>({drive, gain, positive, factors, basis, poles, nullptr}, nullptr, scratch, packed, history); \
}
REPLAY(56, 16, 0)
REPLAY(56, 16, 1)
REPLAY(28, 32, 0)
REPLAY(28, 32, 1)
#undef REPLAY
