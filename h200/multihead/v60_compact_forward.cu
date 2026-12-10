#include "v60_compact_forward.h"

using namespace compact_diagonal;

namespace {

template<int L, bool Coarse> struct Scratch {
    static constexpr int width = Coarse ? L / 2 : L;
    Site row[L];
    Matrix horizontal[2][L];
};

static_assert(sizeof(Scratch<56, false>) == 7168);
static_assert(sizeof(Scratch<28, false>) == 3584);
static_assert(sizeof(Partial) == 5 * sizeof(float));

template<int L, int Heads, bool Coarse>
__device__ void scan(const Parameters& params, Partial* partials,
                     Scratch<L, Coarse>& scratch, Packed* packed) {
    constexpr int out = Scratch<L, Coarse>::width;
    const int b = blockIdx.x, head = blockIdx.y, lane = threadIdx.x;
    constexpr int ColumnsPerLane = (L + 31) / 32;
    const Matrix basis = load_basis(params, head);
    for (int reverse_y = 0; reverse_y < 2; ++reverse_y) {
        Matrix vertical[ColumnsPerLane][2] = {};
        for (int t = 0; t < L; ++t) {
            int y = reverse_y ? L - 1 - t : t;
            #pragma unroll
            for (int j = 0; j < ColumnsPerLane; ++j) {
                int x = lane + j * 32;
                if (x < L)
                    scratch.row[x] = prepare(params, (b * L + y) * L + x, head, Heads, basis);
            }
            __syncwarp();
            if (lane < 8) {
                int channel = lane % 4, reverse_x = lane / 4;
                Complex state{};
                for (int i = 0; i < L; ++i) {
                    int col = reverse_x ? L - 1 - i : i;
                    const Site& site = scratch.row[col];
                    state = advance(params, site.axis[0], 0, reverse_x, head, Heads,
                                    channel, state, site.write.e[channel]);
                    scratch.horizontal[reverse_x][col].e[channel] = state;
                }
            }
            __syncwarp();
            bool row_selected = !Coarse || y % 2 == 1 - reverse_y;
            #pragma unroll
            for (int j = 0; j < ColumnsPerLane; ++j) {
                int x = lane + j * 32;
                if (x >= L)
                    continue;
                const Site& site = scratch.row[x];
                for (int d = 0; d < 2; ++d) {
                    for (int lane = 0; lane < 4; ++lane)
                        vertical[j][d].e[lane] = advance(params, site.axis[1], 1, reverse_y,
                            head, Heads, lane, vertical[j][d].e[lane], scratch.horizontal[d][x].e[lane]);
                    if (!row_selected || (Coarse && x % 2 != 1 - d))
                        continue;
                    Samples projected = project(basis, vertical[j][d]);
                    int oy = Coarse ? y / 2 : y, ox = Coarse ? x / 2 : x;
                    int pixel = (b * out + oy) * out + ox;
                    Packed* target = packed + (pixel * 4 + 2 * reverse_y + d) * 4 * Heads + 2 * head;
                    target[0] = projected.entry[0];
                    target[1] = projected.entry[1];
                    target[2 * Heads] = projected.entry[2];
                    target[2 * Heads + 1] = projected.entry[3];
                }
            }
            __syncwarp();
            #pragma unroll
            for (int j = 0; j < ColumnsPerLane; ++j) {
                int x = lane + j * 32;
                if (!reverse_y || !row_selected || x >= out)
                    continue;
                int y_out = Coarse ? y / 2 : y;
                int pixel = (b * out + y_out) * out + x;
                Samples fields[4];
                for (int d = 0; d < 4; ++d) {
                    const Packed* src = packed + (pixel * 4 + d) * 4 * Heads + 2 * head;
                    fields[d] = {{src[0], src[1], src[2 * Heads], src[2 * Heads + 1]}};
                }
                for (int lane = 0; lane < 2; ++lane) {
                    int mode = head * 2 + lane;
                    partials[pixel * 2 * Heads + mode] = observable(params, fields, mode, 2 * Heads);
                }
            }
            __syncwarp();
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
    const float* basis, const float* poles, const float* weights, Partial* partials, Packed* projected) { \
    extern __shared__ __align__(16) unsigned char shared[]; \
    auto& scratch = *reinterpret_cast<Scratch<L, C>*>(shared); \
    scan<L, H, C>({drive, gain, positive, factors, basis, poles, weights}, partials, scratch, projected); \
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
