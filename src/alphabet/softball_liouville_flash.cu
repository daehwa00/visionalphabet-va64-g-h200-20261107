// Compiled with the Phase 3 scan and epilogue. Each lane owns one matrix entry
// in S01, S02, S10, S11, S12, S20, S21, S22 order.
struct EntryPoleLayout {
    static constexpr bool kShared = false;

    __device__ static int index(int pole, int entry) { return pole * 8 + entry; }

    template <int Height, int Width, int Threads>
    __device__ static void reduce(Pair dx, Pair dy, Pair* scratch, float* output) {
        constexpr int groups = Height > Width ? Height : Width;
        constexpr int active_warps = (groups + 3) / 4;
        constexpr int warps = active_warps < Threads / 32 ? active_warps : Threads / 32;
        static_assert(16 * warps <= Height * (Width | 1) * 8);

        // Reduce rows/columns for each entry. Warp neighbors at offsets 8
        // and 16 own the same entry. Reuse the now-dead horizontal states.
        int warp = threadIdx.x / 32;
        int lane = threadIdx.x % 32;
        float values[4] = {dx.r, dx.i, dy.r, dy.i};
        if (warp < warps) {
            #pragma unroll
            for (int component = 0; component < 4; ++component) {
                float value = values[component];
                value += __shfl_down_sync(0xffffffff, value, 16);
                value += __shfl_down_sync(0xffffffff, value, 8);
                values[component] = value;
            }
            if (lane < 8) {
                scratch[warp * 16 + lane] = {values[0], values[1]};
                scratch[warp * 16 + 8 + lane] = {values[2], values[3]};
            }
        }
        __syncthreads();
        if (threadIdx.x < 32) {
            int component = lane / 8;
            int entry = lane % 8;
            float total = 0;
            #pragma unroll
            for (int shard = 0; shard < warps; ++shard) {
                Pair pair = scratch[16 * shard + 8 * (component / 2) + entry];
                total += component % 2 ? pair.i : pair.r;
            }
            output[blockIdx.x * 32 + lane] = total;
        }
    }
};
