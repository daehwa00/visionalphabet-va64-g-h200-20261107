#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
constexpr int poles = 8;
constexpr int channels_per_group = 4;
constexpr int warp_size = 32;
constexpr int warps = 4;
constexpr int tokens_per_warp = 4;
constexpr int buckets = 32;
constexpr unsigned mask = 0xffffffff;

struct Pair {
    float u, v;
    __device__ Pair operator+(Pair x) const { return {u + x.u, v + x.v}; }
    __device__ Pair operator*(float x) const { return {u * x, v * x}; }
    __device__ Pair operator*(Pair x) const { return {u * x.u - v * x.v, u * x.v + v * x.u}; }
    __device__ Pair conj() const { return {u, -v}; }
    __device__ float dot(Pair x) const { return u * x.u + v * x.v; }
};

__device__ Pair read_pair(const float* p) { return {p[0], p[1]}; }

__device__ Pair gather(Pair z, int lane) {
    return {__shfl_sync(mask, z.u, lane), __shfl_sync(mask, z.v, lane)};
}

__device__ float warp_sum(float v) {
    for (int shift = 16; shift; shift /= 2) v += __shfl_xor_sync(mask, v, shift);
    return v;
}

__device__ float pole_sum(float v) {
    for (int shift = 16; shift >= 4; shift /= 2) v += __shfl_xor_sync(mask, v, shift);
    return v;
}

struct ReadoutInput {
    const float *states, *cayley, *local, *observable;
    int tokens, heads, head_channels, groups;
    float eps;
};

__device__ int64_t state_offset(ReadoutInput in, int token, int group, int pole, int lane_channel) {
    int groups_per_head = in.head_channels / channels_per_group;
    return 2 * (((static_cast<int64_t>(token) * in.heads + group / groups_per_head) * poles + pole)
        * in.head_channels + channels_per_group * (group % groups_per_head) + lane_channel);
}

struct Mixed {
    Pair input, channel, z;
    const float* local;
    float inv;
};

__device__ Mixed mix(ReadoutInput in, int token, int group, int lane) {
    int p = lane / 4, c = lane % 4, channel = 4 * group + c;
    auto raw = read_pair(in.states + state_offset(in, token, group, p, c));
    Pair mixed = raw;
    const float* weights = in.cayley + group * 32;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        mixed = mixed + gather(raw, 4 * p + k) * read_pair(weights + 2 * (4 * k + c)).conj();
    }
    const float* params = in.local + 5 * (channel * poles + p);
    Pair z{(params[0] + params[1]) * mixed.u + params[2] * mixed.v,
           params[2] * mixed.u + (params[0] - params[1]) * mixed.v};
    float power = warp_sum(z.dot(z)) * (1.0f / 32);
    return {raw, mixed, z, params, power > 0 ? rsqrtf(power + in.eps) : 0.0f};
}

template <bool backward>
__device__ Pair observe(const float* obs, Pair z, int pole, int channel, Pair* adjoint) {
    Pair row{0, 0}, col{0, 0};
    #pragma unroll
    for (int k = 0; k < poles; ++k) {
        Pair other = gather(z, 4 * k + channel);
        row = row + read_pair(obs + 2 * (pole * poles + k)) * other;
        if constexpr (backward) col = col + read_pair(obs + 2 * (k * poles + pole)).conj() * other;
    }
    if constexpr (backward) *adjoint = col;
    return row;
}

__global__ void coherent_readout(ReadoutInput in, float* output) {
    int lane = threadIdx.x % warp_size, p = lane / 4, c = lane % 4;
    int token = blockIdx.x * warps + threadIdx.x / warp_size, group = blockIdx.y;
    if (token >= in.tokens) return;
    int channel = 4 * group + c;
    auto m = mix(in, token, group, lane);
    auto oz = observe<false>(in.observable + channel * 2 * poles * poles, m.z, p, c, nullptr);
    auto linear = read_pair(m.local + 3).conj() * m.z;
    auto out = linear + (m.z.conj() * oz) * m.inv;
    out = {pole_sum(out.u), pole_sum(out.v)};
    if (!p) {
        int width = in.groups * channels_per_group;
        float* target = output + static_cast<int64_t>(token) * 2 * width + channel;
        target[0] = out.u;
        target[width] = out.v;
    }
}

__device__ Pair output_gradient(ReadoutInput in, const float* gradient, int token, int group, int c) {
    int width = in.groups * channels_per_group;
    const float* ptr = gradient + static_cast<int64_t>(token) * 2 * width + 4 * group + c;
    return {ptr[0], ptr[width]};
}

__global__ void coherent_readout_vjp(
    ReadoutInput in, const float* gradient, float* grad_state, float* grad_channel,
    float* grad_local, float* grad_observable) {
    int warp = threadIdx.x / warp_size, lane = threadIdx.x % warp_size;
    int p = lane / 4, c = lane % 4, group = blockIdx.y, channel = group * 4 + c;
    Pair dc[4] = {};
    float dl[5] = {};
    Pair d_obs[poles] = {};
    for (int i = 0; i < tokens_per_warp; ++i) {
        int token = (blockIdx.x * tokens_per_warp + i) * warps + warp;
        if (token >= in.tokens) break;
        auto m = mix(in, token, group, lane);
        auto g = output_gradient(in, gradient, token, group, c);
        auto left = (g * m.z) * m.inv;
        #pragma unroll
        for (int k = 0; k < poles; ++k) {
            d_obs[k] = d_obs[k] + left * gather(m.z, 4 * k + c).conj();
        }
        Pair col;
        auto row = observe<true>(in.observable + channel * 2 * poles * poles, m.z, p, c, &col);
        float power_grad = -warp_sum(g.dot(m.z.conj() * row)) * (m.inv * m.inv * m.inv / 32);
        Pair gz = read_pair(m.local + 3) * g + (g.conj() * row + g * col) * m.inv + m.z * power_grad;
        auto anchor_grad = m.z * g.conj();
        dl[0] += gz.dot(m.channel);
        dl[1] += gz.u * m.channel.u - gz.v * m.channel.v;
        dl[2] += gz.u * m.channel.v + gz.v * m.channel.u;
        dl[3] += anchor_grad.u;
        dl[4] += anchor_grad.v;
        Pair gm{(m.local[0] + m.local[1]) * gz.u + m.local[2] * gz.v,
                m.local[2] * gz.u + (m.local[0] - m.local[1]) * gz.v};
        Pair input_grad = gm;
        const float* cayley = in.cayley + group * 32;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            input_grad = input_grad + gather(gm, p * 4 + k) * read_pair(cayley + 2 * (4 * c + k));
            dc[k] = dc[k] + gather(m.input, p * 4 + k) * gm.conj();
        }
        float* out = grad_state + state_offset(in, token, group, p, c);
        out[0] = input_grad.u;
        out[1] = input_grad.v;
    }
    int bucket = blockIdx.x % buckets;
    __shared__ float local_sums[warps][5][warp_size];
    __shared__ Pair cayley_sums[warps][4][4];
    __shared__ Pair observable_sums[warps][poles][warp_size];
    #pragma unroll
    for (int k = 0; k < poles; ++k) observable_sums[warp][k][lane] = d_obs[k];
    #pragma unroll
    for (int k = 0; k < 5; ++k) local_sums[warp][k][lane] = dl[k];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        Pair z{pole_sum(dc[k].u), pole_sum(dc[k].v)};
        if (!p) cayley_sums[warp][k][c] = z;
    }
    __syncthreads();
    if (!warp) {
        float* obs_out = grad_observable + 2 * (((bucket * in.groups * 4 + channel) * poles + p) * poles);
        #pragma unroll
        for (int k = 0; k < poles; ++k) {
            Pair sum{0, 0};
            #pragma unroll
            for (int j = 0; j < warps; ++j) sum = sum + observable_sums[j][k][lane];
            atomicAdd(obs_out + 2 * k, sum.u);
            atomicAdd(obs_out + 2 * k + 1, sum.v);
        }
        float* loc = grad_local + 5 * ((bucket * in.groups * 4 + channel) * poles + p);
        #pragma unroll
        for (int k = 0; k < 5; ++k) {
            float sum = 0;
            #pragma unroll
            for (int j = 0; j < warps; ++j) sum += local_sums[j][k][lane];
            atomicAdd(loc + k, sum);
        }
        if (lane < 16) {
            int row = lane / 4, col = lane % 4;
            Pair sum{0, 0};
            #pragma unroll
            for (int j = 0; j < warps; ++j) sum = sum + cayley_sums[j][row][col];
            float* out = grad_channel + 2 * ((bucket * in.groups + group) * 16 + lane);
            atomicAdd(out, sum.u);
            atomicAdd(out + 1, sum.v);
        }
    }
}

ReadoutInput pack(const at::Tensor& states, const at::Tensor& channel,
                  const at::Tensor& local, const at::Tensor& obs, double eps) {
    return {states.const_data_ptr<float>(), channel.const_data_ptr<float>(),
            local.const_data_ptr<float>(), obs.const_data_ptr<float>(),
            static_cast<int>(states.size(0) * states.size(1)), static_cast<int>(states.size(2)),
            static_cast<int>(states.size(4)), static_cast<int>(channel.size(0)), static_cast<float>(eps)};
}
}  // namespace

at::Tensor alphabet_lm_readout_cuda(
    const at::Tensor& input_states, const at::Tensor& input_channel, const at::Tensor& input_local,
    const at::Tensor& input_obs, double eps) {
    c10::cuda::CUDAGuard guard(input_states.device());
    const auto states = input_states.contiguous();
    const auto channel = input_channel.contiguous();
    const auto local = input_local.contiguous();
    const auto obs = input_obs.contiguous();
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto in = pack(states, channel, local, obs, eps);
    auto output = at::empty({states.size(0), states.size(1), in.groups * 8}, states.options());
    coherent_readout<<<dim3((in.tokens + warps - 1) / warps, in.groups), warps * warp_size, 0, stream>>>(
        in, output.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> alphabet_lm_readout_backward_cuda(
    const at::Tensor& input_states, const at::Tensor& input_channel, const at::Tensor& input_local,
    const at::Tensor& input_obs, const at::Tensor& input_gradient, double eps) {
    c10::cuda::CUDAGuard guard(input_states.device());
    const auto states = input_states.contiguous();
    const auto channel = input_channel.contiguous();
    const auto local = input_local.contiguous();
    const auto obs = input_obs.contiguous();
    auto stream = c10::cuda::getCurrentCUDAStream();
    auto in = pack(states, channel, local, obs, eps);
    const auto gradient = input_gradient.contiguous();
    auto gs = at::empty_like(states);
    auto gc = at::zeros({buckets, in.groups, 4, 4, 2}, channel.options());
    auto gl = at::zeros({buckets, in.groups * 4, poles, 5}, local.options());
    auto go = at::zeros({buckets, in.groups * 4, poles, poles, 2}, obs.options());
    constexpr int tile = warps * tokens_per_warp;
    const auto grid = dim3((in.tokens + tile - 1) / tile, in.groups);
    coherent_readout_vjp<<<grid, warps * warp_size, 0, stream>>>(
        in, gradient.const_data_ptr<float>(), gs.data_ptr<float>(), gc.data_ptr<float>(),
        gl.data_ptr<float>(), go.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gs, gc.sum(0), gl.sum(0), go.sum(0)};
}
