#pragma once

// Included from the affine scan translation unit.
template <typename T>
struct ComplexPair {
    T r, i;
    __device__ ComplexPair operator+(ComplexPair x) const { return {r + x.r, i + x.i}; }
    __device__ ComplexPair operator-(ComplexPair x) const { return {r - x.r, i - x.i}; }
    __device__ ComplexPair operator*(T x) const { return {r * x, i * x}; }
    __device__ ComplexPair operator*(ComplexPair x) const {
        return {r * x.r - i * x.i, r * x.i + i * x.r};
    }
    __device__ ComplexPair conj() const { return {r, -i}; }
    __device__ T dot(ComplexPair x) const { return r * x.r + i * x.i; }
};

__device__ inline float scan_rsqrt(float x) { return rsqrtf(x); }
__device__ inline double scan_rsqrt(double x) { return rsqrt(x); }

template <typename T> __device__ ComplexPair<T> phase(T angle);
template <> __device__ inline ComplexPair<float> phase(float angle) {
    ComplexPair<float> out;
    sincosf(angle, &out.i, &out.r);
    return out;
}
template <> __device__ inline ComplexPair<double> phase(double angle) {
    ComplexPair<double> out;
    sincos(angle, &out.i, &out.r);
    return out;
}

template <typename T>
struct EvolutionInput {
    const T *write, *delta, *poles, *feedback;
    int length, heads, pole_count, channels;
    T eta;
};

template <typename T>
struct PoleParameters {
    ComplexPair<T> lambda, rotation;
    T inverse_norm, b, d;
};

template <typename T>
__device__ PoleParameters<T> pole_parameters(EvolutionInput<T> in, int head, int pole) {
    const T* pp = in.poles + 2 * (head * in.pole_count + pole);
    const T* fb = in.feedback + 3 * head;
    ComplexPair<T> lambda{-pp[0], pp[1]};
    return {lambda, phase(fb[2]), 1 / lambda.dot(lambda), fb[0], fb[1]};
}

template <typename T>
__device__ T add_product(T base, T factor, T value) { return base + factor * value; }

template <>
__device__ inline float add_product(float base, float factor, float value) {
    return __fadd_rn(base, __fmul_rn(factor, value));
}

template <typename T>
struct EvolutionCoefficients {
    ComplexPair<T> u, u_hat, v_hat, update, rotation, lambda, z, w;
    T b, d, delta, inv_u, a, e, c, f, first, second, norm, cap, scale;
};

template <typename T>
__device__ EvolutionCoefficients<T> coefficients(
    EvolutionInput<T> in, PoleParameters<T> params, int64_t token, int head, int channel) {
    int64_t position = token * in.heads + head;
    const T* u = in.write + 2 * (position * in.channels + channel);
    EvolutionCoefficients<T> a;
    a.u = {u[0], u[1]};
    a.delta = in.delta[position];
    a.lambda = params.lambda;
    auto x = a.lambda * a.delta;
    auto circular = phase(x.i);
    a.z = circular * exp(x.r);
    auto x2 = x * x;
    if (x.dot(x) < T(1e-6)) {
        a.w = (ComplexPair<T>{1, 0} + x * T(0.5) + x2 * T(1.0 / 6) + (x2 * x) * T(1.0 / 24)) * a.delta;
    } else {
        T half_sin = sin(x.i * T(0.5));
        ComplexPair<T> numerator{expm1(x.r) * circular.r - 2 * half_sin * half_sin, a.z.i};
        a.w = (numerator * a.lambda.conj()) * params.inverse_norm;
    }
    a.b = params.b;
    a.d = params.d;
    a.rotation = params.rotation;
    a.inv_u = scan_rsqrt(add_product(add_product(T(1), a.u.r, a.u.r), a.u.i, a.u.i));
    a.u_hat = a.u * a.inv_u;
    a.v_hat = a.rotation * a.u_hat;
    a.update = a.u_hat * a.b + a.v_hat * a.d;
    a.a = add_product(T(1), a.update.r, a.v_hat.r);
    a.e = a.update.r * a.v_hat.i;
    a.c = a.update.i * a.v_hat.r;
    a.f = add_product(T(1), a.update.i, a.v_hat.i);
    T p1 = a.a + a.f, p2 = a.c - a.e;
    T q1 = a.a - a.f, q2 = a.c + a.e;
    a.first = sqrt(add_product(p1 * p1, p2, p2));
    a.second = sqrt(add_product(q1 * q1, q2, q2));
    a.norm = (a.first + a.second) * T(0.5);
    a.cap = in.eta == 1 ? 1 : exp((in.eta - 1) * x.r);
    a.scale = a.norm > a.cap ? a.cap / a.norm : 1;
    return a;
}

template <typename T>
__device__ Affine<T> guarded_rotation(const EvolutionCoefficients<T>& a) {
    T fa = a.a * a.scale, fe = a.e * a.scale, fc = a.c * a.scale, ff = a.f * a.scale;
    T zr = a.z.r, zi = a.z.i;
    T m00 = add_product(fa * zr, fe, zi), m01 = add_product(-fa * zi, fe, zr);
    T m10 = add_product(fc * zr, ff, zi), m11 = add_product(-fc * zi, ff, zr);
    return {m00, m01, m10, m11, 0, 0};
}

template <typename T, bool reverse>
__device__ Affine<T> evolution_item(
    EvolutionInput<T> in, PoleParameters<T> params, const T* grad, int batch, int time, int head, int lane) {
    int t = reverse ? in.length - 1 - time : time;
    int64_t token = static_cast<int64_t>(batch) * in.length + t;
    int lanes = in.pole_count * in.channels;
    const T* g = nullptr;
    if constexpr (reverse) {
        g = grad + 2 * ((token * in.heads + head) * lanes + lane);
        if (time == 0) return {0, 0, 0, 0, g[0], g[1]};
        ++token;
    }
    auto a = coefficients(in, params, token, head, lane % in.channels);
    auto m = guarded_rotation(a);
    if constexpr (reverse) return {m.a, m.c, m.b, m.d, g[0], g[1]};
    auto drive = a.w * a.u;
    return {m.a, m.b, m.c, m.d, drive.r, drive.i};
}

template <typename T, bool reverse, bool summary>
__global__ void fused_evolution_scan(EvolutionInput<T> in, const T* grad,
                                     Affine<T>* tree, T* result, int leaves) {
    int lane = threadIdx.x;
    int lanes = in.channels * in.pole_count;
    if (lane >= lanes) return;
    int head = blockIdx.x, leaf = blockIdx.y, batch = blockIdx.z;
    const auto params = pole_parameters(in, head, lane / in.channels);
    int width = in.heads * lanes;
    int offset = head * lanes + lane;
    int64_t chunk_offset = (static_cast<int64_t>(batch) * leaves + leaf) * width + offset;
    int stop = min(in.length, (leaf + 1) * chunk);
    if constexpr (summary) {
        auto value = identity<T>();
        for (int t = leaf * chunk; t < stop; ++t) {
            value = compose(evolution_item<T, reverse>(in, params, grad, batch, t, head, lane), value);
        }
        tree[chunk_offset] = value;
    } else {
        auto start = leaf ? tree[chunk_offset] : identity<T>();
        T u = start.u, v = start.v;
        for (int t = leaf * chunk; t < stop; ++t) {
            auto m = evolution_item<T, reverse>(in, params, grad, batch, t, head, lane);
            T next = m.a * u + m.b * v + m.u;
            v = m.c * u + m.d * v + m.v;
            u = next;
            int64_t token = static_cast<int64_t>(batch) * in.length + (reverse ? in.length - 1 - t : t);
            T* destination = result + 2 * (token * width + offset);
            destination[0] = u;
            destination[1] = v;
        }
    }
}

template <typename T>
struct EvolutionGradient {
    ComplexPair<T> u;
    T delta, sigma, omega, b, d, phi;
};

template <typename T>
__device__ EvolutionGradient<T> vjp(
    const EvolutionCoefficients<T>& a, ComplexPair<T> state, ComplexPair<T> g, T eta) {
    auto rotated = a.z * state;
    auto gx = g * a.scale;
    T ga = gx.r * rotated.r, ge = gx.r * rotated.i;
    T gc = gx.i * rotated.r, gf = gx.i * rotated.i;
    auto x = a.lambda * a.delta;
    T gcap = 0;
    if (a.norm > a.cap) {
        T norm_grad = -(g.r * (a.a * rotated.r + a.e * rotated.i)
                      + g.i * (a.c * rotated.r + a.f * rotated.i)) / a.norm;
        gcap = -norm_grad;
        T first = norm_grad * a.scale * T(0.5) / a.first;
        T second = a.second > 0 ? norm_grad * a.scale * T(0.5) / a.second : 0;
        ga += first * (a.a + a.f) + second * (a.a - a.f);
        gf += first * (a.a + a.f) - second * (a.a - a.f);
        ge += -first * (a.c - a.e) + second * (a.c + a.e);
        gc += first * (a.c - a.e) + second * (a.c + a.e);
    }

    ComplexPair<T> gk{ga * a.v_hat.r + ge * a.v_hat.i, gc * a.v_hat.r + gf * a.v_hat.i};
    ComplexPair<T> gv{ga * a.update.r + gc * a.update.i, ge * a.update.r + gf * a.update.i};
    gv = gv + gk * a.d;
    auto gu = gk * a.b + a.rotation.conj() * gv;
    auto grad_u = (gu - a.u_hat * gu.dot(a.u_hat)) * a.inv_u + a.w.conj() * g;
    ComplexPair<T> gz{a.a * gx.r + a.c * gx.i, a.e * gx.r + a.f * gx.i};
    gz = state.conj() * gz;
    auto gw = a.u.conj() * g;

    ComplexPair<T> dw_lambda, dw_delta;
    if (x.dot(x) < T(1e-6)) {
        auto x2 = x * x;
        dw_lambda = (ComplexPair<T>{T(0.5), 0} + x * T(1.0 / 3) + x2 * T(0.125)) * (a.delta * a.delta);
        dw_delta = ComplexPair<T>{1, 0} + x + x2 * T(0.5) + (x2 * x) * T(1.0 / 6);
    } else {
        dw_lambda = ((a.z * a.delta - a.w) * a.lambda.conj()) * (1 / a.lambda.dot(a.lambda));
        dw_delta = a.z;
    }
    auto grad_lambda = (a.z * a.delta).conj() * gz + dw_lambda.conj() * gw;
    T grad_delta = gz.dot(a.z * a.lambda) + gw.dot(dw_delta);
    T scale_grad = gcap * a.cap * (1 - eta);
    return {grad_u, grad_delta - scale_grad * a.lambda.r, -grad_lambda.r + scale_grad * a.delta,
            grad_lambda.i, gk.dot(a.u_hat), gk.dot(a.v_hat),
            -gv.r * a.v_hat.i + gv.i * a.v_hat.r};
}

constexpr int grad_buckets = 32;

template <typename T>
__global__ void fused_evolution_vjp(
    EvolutionInput<T> in, const T* states, const T* grad, const Affine<T>* tree, int leaves,
    T* grad_write, T* grad_delta, T* grad_poles, T* grad_feedback) {
    int lane = threadIdx.x;
    int head = blockIdx.x, batch = blockIdx.z;
    int lanes = in.channels * in.pole_count;
    int pole = lane / in.channels, channel = lane % in.channels;
    const auto params = pole_parameters(in, head, min(pole, in.pole_count - 1));
    int width = in.heads * lanes;
    int64_t base = (static_cast<int64_t>(batch) * in.length) * width + head * lanes + lane;
    int begin = blockIdx.y * chunk;
    int end = min(in.length, begin + chunk);
    int64_t leaf_offset = (static_cast<int64_t>(batch) * leaves + blockIdx.y) * width + head * lanes + lane;
    T adj_r = 0, adj_i = 0;
    auto next = identity<T>();
    if (lane < lanes) {
        if (blockIdx.y) {
            adj_r = tree[leaf_offset].u;
            adj_i = tree[leaf_offset].v;
        }
        next = evolution_item<T, true>(in, params, grad, batch, begin, head, lane);
    }
    __shared__ T gr[threads], gi[threads], gd[threads];
    T sigma = 0, omega = 0, b = 0, d = 0, phi = 0;
    for (int k = begin; k < end; ++k) {
        int t = in.length - 1 - k;
        T dt = 0, ur = 0, ui = 0;
        if (lane < lanes) {
            int64_t token = static_cast<int64_t>(batch) * in.length + t;
            const T* g = grad + 2 * (base + t * static_cast<int64_t>(width));
            T next_r = next.a * adj_r + next.b * adj_i + g[0];
            adj_i = next.c * adj_r + next.d * adj_i + g[1];
            adj_r = next_r;
            const T* prev = states + 2 * (base + max(0, t - 1) * static_cast<int64_t>(width));
            auto a = coefficients(in, params, token, head, channel);
            auto v = vjp(a, t ? ComplexPair<T>{prev[0], prev[1]} : ComplexPair<T>{0, 0},
                         ComplexPair<T>{adj_r, adj_i}, in.eta);
            auto m = guarded_rotation(a);
            next = {m.a, m.c, m.b, m.d, 0, 0};
            ur = v.u.r; ui = v.u.i; dt = v.delta;
            sigma += v.sigma; omega += v.omega;
            b += v.b; d += v.d; phi += v.phi;
        }
        gr[lane] = ur; gi[lane] = ui; gd[lane] = dt;
        __syncthreads();
        int64_t pos = (static_cast<int64_t>(batch) * in.length + t) * in.heads + head;
        if (lane < in.channels) {
            T r = 0, i = 0;
            for (int p = 0; p < in.pole_count; ++p) {
                r += gr[p * in.channels + lane];
                i += gi[p * in.channels + lane];
            }
            auto out = grad_write + 2 * (pos * in.channels + lane);
            out[0] = r;
            out[1] = i;
        }
        // Each warp aggregates a consecutive part of the head's derivative.
        T sum = gd[lane];
        for (int shift = 16; shift > 0; shift /= 2) sum += __shfl_down_sync(0xffffffff, sum, shift);
        if (lane % 32 == 0) gd[lane] = sum;
        __syncthreads();
        if (lane == 0) grad_delta[pos] = gd[0] + gd[32] + gd[64] + gd[96];
        __syncthreads();
    }
    int bucket = (blockIdx.y + 7 * batch) % grad_buckets;
    if (lane < lanes) {
        atomicAdd(grad_poles + 2 * ((bucket * in.heads + head) * in.pole_count + pole), sigma);
        atomicAdd(grad_poles + 2 * ((bucket * in.heads + head) * in.pole_count + pole) + 1, omega);
    }
    for (int shift = 16; shift > 0; shift /= 2) {
        b += __shfl_down_sync(0xffffffff, b, shift);
        d += __shfl_down_sync(0xffffffff, d, shift);
        phi += __shfl_down_sync(0xffffffff, phi, shift);
    }
    if (lane % 32 == 0 && lane < lanes) {
        T* target = grad_feedback + 3 * (bucket * in.heads + head);
        atomicAdd(target, b); atomicAdd(target + 1, d); atomicAdd(target + 2, phi);
    }
}

template <typename T, bool reverse>
at::Tensor summarize_evolution(EvolutionInput<T> in, const T* gradient, int batch, int leaves,
                               const at::TensorOptions& options, cudaStream_t stream) {
    if (leaves == 1) return {};
    int width = in.heads * in.pole_count * in.channels;
    int blocks = (width + threads - 1) / threads;
    auto storage = at::empty({batch, leaves, width, 6}, options);
    auto tree = reinterpret_cast<Affine<T>*>(storage.data_ptr<T>());
    fused_evolution_scan<T, reverse, true><<<dim3(in.heads, leaves, batch), threads, 0, stream>>>(
        in, gradient, tree, nullptr, leaves);
    for (int stride = 1; stride < leaves / 2; stride *= 2) {
        prefix<T, false><<<dim3(blocks, leaves / (2 * stride), batch), threads, 0, stream>>>(
            tree, width, leaves, stride);
    }
    for (int stride = leaves / 2; stride >= 1; stride /= 2) {
        prefix<T, true><<<dim3(blocks, leaves / (2 * stride), batch), threads, 0, stream>>>(
            tree, width, leaves, stride);
    }
    return storage;
}

int prefix_leaves(int chunks) {
    int leaves = 1;
    while (leaves < chunks) leaves *= 2;
    return leaves;
}

at::Tensor run_fused_evolution(
    const at::Tensor& u, const at::Tensor& delta, const at::Tensor& poles,
    const at::Tensor& feedback, double eta) {
    auto batch = u.size(0), length = u.size(1), heads = u.size(2);
    auto channels = u.size(3), pole_count = poles.size(1);
    auto output = at::empty({batch, length, heads, pole_count, channels, 2}, u.options());
    int chunks = (length + chunk - 1) / chunk, leaves = prefix_leaves(chunks);
    c10::cuda::CUDAGuard guard(u.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(u.scalar_type(), "fused_evolution_scan", [&] {
        EvolutionInput<scalar_t> in{u.const_data_ptr<scalar_t>(), delta.const_data_ptr<scalar_t>(),
            poles.const_data_ptr<scalar_t>(), feedback.const_data_ptr<scalar_t>(), static_cast<int>(length),
            static_cast<int>(heads), static_cast<int>(pole_count), static_cast<int>(channels), static_cast<scalar_t>(eta)};
        auto summaries = summarize_evolution<scalar_t, false>(in, nullptr, batch, leaves, u.options(), stream);
        auto tree = leaves == 1 ? nullptr : reinterpret_cast<Affine<scalar_t>*>(summaries.data_ptr<scalar_t>());
        fused_evolution_scan<scalar_t, false, false><<<dim3(heads, chunks, batch), threads, 0, stream>>>(
            in, nullptr, tree, output.data_ptr<scalar_t>(), leaves);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
