#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {
constexpr int chunk = 64;
constexpr int threads = 128;

template <typename T>
struct Affine {
    T a, b, c, d, u, v;
};

template <typename T>
__device__ Affine<T> compose(Affine<T> right, Affine<T> left) {
    return {
        right.a * left.a + right.b * left.c,
        right.a * left.b + right.b * left.d,
        right.c * left.a + right.d * left.c,
        right.c * left.b + right.d * left.d,
        right.a * left.u + right.b * left.v + right.u,
        right.c * left.u + right.d * left.v + right.v,
    };
}

template <typename T>
__device__ Affine<T> identity() {
    return {1, 0, 0, 1, 0, 0};
}

template <typename T, bool reverse>
__device__ Affine<T> item(const T* matrix, const T* drive, int time,
                         int length, int batch, int lanes, int lane) {
    int t = reverse ? length - 1 - time : time;
    int64_t i = (static_cast<int64_t>(batch) * length + t) * lanes + lane;
    const T* value = drive + 2 * i;
    if (reverse && time == 0) {
        return {0, 0, 0, 0, value[0], value[1]};
    }
    const T* m = matrix + 4 * (i + (reverse ? lanes : 0));
    if (reverse) {
        return {m[0], m[2], m[1], m[3], value[0], value[1]};
    }
    return {m[0], m[1], m[2], m[3], value[0], value[1]};
}

template <typename T, bool reverse>
__global__ void summarize(const T* matrix, const T* drive, Affine<T>* tree,
                          int length, int lanes, int leaves) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    int leaf = blockIdx.y;
    int batch = blockIdx.z;
    auto acc = identity<T>();
    int stop = min(length, (leaf + 1) * chunk);
    for (int t = leaf * chunk; t < stop; ++t) {
        acc = compose(item<T, reverse>(matrix, drive, t, length, batch, lanes, lane), acc);
    }
    tree[(static_cast<int64_t>(batch) * leaves + leaf) * lanes + lane] = acc;
}

// Blelloch exclusive scan. At each level, disjoint pairs own both nodes.
template <typename T, bool down>
__global__ void prefix(Affine<T>* tree, int lanes, int leaves, int stride) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    int64_t r = (static_cast<int64_t>(blockIdx.z) * leaves + (2 * blockIdx.y + 2) * stride - 1)
        * lanes + lane;
    int64_t l = r - static_cast<int64_t>(stride) * lanes;
    auto left = tree[l];
    auto right = tree[r];
    if (down) {
        if (2 * stride == leaves) right = identity<T>();
        tree[l] = right;
        tree[r] = compose(left, right);
    } else {
        tree[r] = compose(right, left);
    }
}

template <typename T, bool reverse>
__global__ void expand(const T* matrix, const T* drive, const Affine<T>* tree,
                       const T* states, T* result, T* grad_matrix,
                       int length, int lanes, int leaves) {
    int lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    int leaf = blockIdx.y;
    int batch = blockIdx.z;
    auto initial = leaf ? tree[(static_cast<int64_t>(batch) * leaves + leaf) * lanes + lane] : identity<T>();
    T u = initial.u;
    T v = initial.v;
    int stop = min(length, (leaf + 1) * chunk);
    for (int t = leaf * chunk; t < stop; ++t) {
        auto m = item<T, reverse>(matrix, drive, t, length, batch, lanes, lane);
        T next_u = m.a * u + m.b * v + m.u;
        v = m.c * u + m.d * v + m.v;
        u = next_u;
        int logical_t = reverse ? length - 1 - t : t;
        int64_t i = (static_cast<int64_t>(batch) * length + logical_t) * lanes + lane;
        result[2 * i] = u;
        result[2 * i + 1] = v;
        if (reverse) {
            T prev_u = 0;
            T prev_v = 0;
            if (logical_t > 0) {
                prev_u = states[2 * (i - lanes)];
                prev_v = states[2 * (i - lanes) + 1];
            }
            grad_matrix[4 * i] = u * prev_u;
            grad_matrix[4 * i + 1] = u * prev_v;
            grad_matrix[4 * i + 2] = v * prev_u;
            grad_matrix[4 * i + 3] = v * prev_v;
        }
    }
}

template <bool reverse>
void launch(const at::Tensor& matrix, const at::Tensor& drive,
            const at::Tensor& states, const at::Tensor& output,
            const at::Tensor& grad_matrix) {
    c10::cuda::CUDAGuard guard(matrix.device());
    int batch = drive.size(0);
    int length = drive.size(1);
    int lanes = drive.size(2);
    if (!batch || !length || !lanes) return;
    int chunks = (length + chunk - 1) / chunk;
    int leaves = 1;
    while (leaves < chunks) leaves *= 2;
    int blocks = (lanes + threads - 1) / threads;
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(drive.scalar_type(), "alphabet_lm_scan_cuda", [&] {
        at::Tensor storage;
        Affine<scalar_t>* tree = nullptr;
        const auto* m = matrix.const_data_ptr<scalar_t>();
        const auto* b = drive.const_data_ptr<scalar_t>();
        if (leaves > 1) {
            storage = at::empty({batch, leaves, lanes, 6}, drive.options());
            tree = reinterpret_cast<Affine<scalar_t>*>(storage.data_ptr<scalar_t>());
            summarize<scalar_t, reverse><<<dim3(blocks, leaves, batch), threads, 0, stream>>>(
                m, b, tree, length, lanes, leaves);
            for (int stride = 1; stride < leaves / 2; stride *= 2) {
                prefix<scalar_t, false><<<dim3(blocks, leaves / (2 * stride), batch), threads, 0, stream>>>(
                    tree, lanes, leaves, stride);
            }
            for (int stride = leaves / 2; stride >= 1; stride /= 2) {
                prefix<scalar_t, true><<<dim3(blocks, leaves / (2 * stride), batch), threads, 0, stream>>>(
                    tree, lanes, leaves, stride);
            }
        }
        expand<scalar_t, reverse><<<dim3(blocks, chunks, batch), threads, 0, stream>>>(
            m, b, tree, reverse ? states.const_data_ptr<scalar_t>() : nullptr,
            output.data_ptr<scalar_t>(), reverse ? grad_matrix.data_ptr<scalar_t>() : nullptr,
            length, lanes, leaves);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
}  // namespace

at::Tensor alphabet_lm_scan_cuda(const at::Tensor& matrix, const at::Tensor& drive) {
    TORCH_CHECK(matrix.dim() == 4 && drive.dim() == 4 && matrix.size(3) == 4 && drive.size(3) == 2,
                "Expected packed matrix and drive tensors shaped [B, T, N, 4/2]");
    TORCH_CHECK(matrix.sizes().slice(0, 3) == drive.sizes().slice(0, 3)
                && matrix.device() == drive.device() && matrix.scalar_type() == drive.scalar_type()
                && matrix.is_contiguous() && drive.is_contiguous(),
                "Matrix and drive must share batch, time, lanes, CUDA device and dtype, and be contiguous");
    auto result = at::empty_like(drive);
    launch<false>(matrix, drive, {}, result, {});
    return result;
}

std::tuple<at::Tensor, at::Tensor> alphabet_lm_adjoint_cuda(
    const at::Tensor& matrix, const at::Tensor& states, const at::Tensor& gradient) {
    auto grad_matrix = at::empty_like(matrix);
    auto grad_drive = at::empty_like(states);
    launch<true>(matrix, gradient, states, grad_drive, grad_matrix);
    return {grad_matrix, grad_drive};
}
namespace {
#include "evolution_cuda.cuh"

void validate_evolution(const at::Tensor& u, const at::Tensor& delta, const at::Tensor& beta,
                        const at::Tensor& poles, const at::Tensor& phi) {
    TORCH_CHECK(u.is_cuda() && u.dim() == 5 && u.size(4) == 2 && u.size(2) > 0 && u.size(3) > 0,
                "Expected CUDA write tensor [B, T, H, C, 2]");
    TORCH_CHECK(poles.dim() == 3 && poles.size(0) == u.size(2) && poles.size(2) == 2
                && poles.size(1) > 0 && poles.size(1) * u.size(3) <= threads,
                "Expected poles [H, P, 2] with 0 < P*C <= 128");
    TORCH_CHECK(delta.sizes() == u.sizes().slice(0, 3) && beta.dim() == 4
                && beta.sizes().slice(0, 3) == delta.sizes() && beta.size(3) == poles.size(1)
                && phi.sizes() == poles.sizes().slice(0, 2),
                "Expected delta [B, T, H], beta [B, T, H, P], and phi [H, P]");
    for (const auto& tensor : {delta, beta, poles, phi}) {
        TORCH_CHECK(tensor.device() == u.device() && tensor.scalar_type() == u.scalar_type(),
                    "Evolution inputs must share device and dtype");
    }
}
}  // namespace

at::Tensor alphabet_lm_evolution_cuda(
    const at::Tensor& u, const at::Tensor& delta, const at::Tensor& beta,
    const at::Tensor& poles, const at::Tensor& phi) {
    validate_evolution(u, delta, beta, poles, phi);
    if (u.size(0) == 0 || u.size(1) == 0) {
        return at::empty({u.size(0), u.size(1), u.size(2), poles.size(1), u.size(3), 2}, u.options());
    }
    return run_fused_evolution(
        u.contiguous(), delta.contiguous(), beta.contiguous(), poles.contiguous(), phi.contiguous());
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> alphabet_lm_evolution_backward_cuda(
    const at::Tensor& input_u, const at::Tensor& input_delta, const at::Tensor& input_beta,
    const at::Tensor& input_poles, const at::Tensor& input_phi,
    const at::Tensor& input_states, const at::Tensor& gradient) {
    validate_evolution(input_u, input_delta, input_beta, input_poles, input_phi);
    TORCH_CHECK(input_states.dim() == 6 && input_states.sizes().slice(0, 3) == input_delta.sizes()
                && input_states.size(3) == input_poles.size(1)
                && input_states.sizes().slice(4) == input_u.sizes().slice(3)
                && gradient.sizes() == input_states.sizes(),
                "Expected states and gradient [B, T, H, P, C, 2]");
    TORCH_CHECK(input_states.device() == input_u.device() && gradient.device() == input_u.device()
                && input_states.scalar_type() == input_u.scalar_type()
                && gradient.scalar_type() == input_u.scalar_type(),
                "Evolution backward inputs must share device and dtype");
    if (input_u.size(0) == 0 || input_u.size(1) == 0) {
        return {at::zeros_like(input_u), at::zeros_like(input_delta), at::zeros_like(input_beta),
                at::zeros_like(input_poles), at::zeros_like(input_phi)};
    }
    c10::cuda::CUDAGuard guard(input_u.device());
    const auto u = input_u.contiguous();
    const auto delta = input_delta.contiguous();
    const auto beta = input_beta.contiguous();
    const auto poles = input_poles.contiguous();
    const auto phi = input_phi.contiguous();
    const auto states = input_states.contiguous();
    const auto grad = gradient.contiguous();
    auto gu = at::empty_like(u);
    auto gd = at::empty_like(delta);
    auto gb = at::empty_like(beta);
    auto gp = at::zeros({grad_buckets, poles.size(0), poles.size(1), 2}, poles.options());
    auto gphi = at::zeros({grad_buckets, phi.size(0), phi.size(1)}, phi.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    int batch = u.size(0), length = u.size(1), heads = u.size(2);
    int chunks = (length + chunk - 1) / chunk, leaves = prefix_leaves(chunks);
    AT_DISPATCH_FLOATING_TYPES(u.scalar_type(), "fused_evolution_backward", [&] {
        EvolutionInput<scalar_t> in{u.const_data_ptr<scalar_t>(), delta.const_data_ptr<scalar_t>(),
            beta.const_data_ptr<scalar_t>(), poles.const_data_ptr<scalar_t>(), phi.const_data_ptr<scalar_t>(),
            length, heads, static_cast<int>(poles.size(1)), static_cast<int>(u.size(3))};
        const auto* g = grad.const_data_ptr<scalar_t>();
        auto summaries = summarize_evolution<scalar_t, true>(in, g, batch, leaves, u.options(), stream);
        auto tree = leaves == 1 ? nullptr : reinterpret_cast<Affine<scalar_t>*>(summaries.data_ptr<scalar_t>());
        fused_evolution_vjp<scalar_t><<<dim3(heads, chunks, batch), threads, 0, stream>>>(
            in, states.const_data_ptr<scalar_t>(), g, tree, leaves,
            gu.data_ptr<scalar_t>(), gd.data_ptr<scalar_t>(), gb.data_ptr<scalar_t>(),
            gp.data_ptr<scalar_t>(), gphi.data_ptr<scalar_t>());
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {gu, gd, gb, gp.sum(0), gphi.sum(0)};
}
