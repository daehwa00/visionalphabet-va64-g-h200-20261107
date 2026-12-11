#pragma once

// Included from the affine scan translation unit.
template <typename T>
struct ComplexPair {
    T r, i;
    __host__ __device__ ComplexPair operator+(ComplexPair x) const { return {r + x.r, i + x.i}; }
    __host__ __device__ ComplexPair operator-(ComplexPair x) const { return {r - x.r, i - x.i}; }
    __host__ __device__ ComplexPair operator*(T x) const { return {r * x, i * x}; }
    __host__ __device__ ComplexPair operator*(ComplexPair x) const {
        return {r * x.r - i * x.i, r * x.i + i * x.r};
    }
    __host__ __device__ ComplexPair conj() const { return {r, -i}; }
    __host__ __device__ T dot(ComplexPair x) const { return r * x.r + i * x.i; }
};

template <typename T>
__host__ __device__ ComplexPair<T> phase(T angle) {
    using std::cos;
    using std::sin;
    return {cos(angle), sin(angle)};
}

// Horner evaluation of exprel(x) or its derivative for |x| < 1.
template <bool derivative, typename T>
__host__ __device__ ComplexPair<T> exprel_series(ComplexPair<T> x) {
    double coefficient = 1.0 / 121645100408832000.0;  // 1/19!
    ComplexPair<T> value{T(coefficient * (derivative ? 18 : 1)), 0};
#ifdef __CUDA_ARCH__
#pragma unroll
#endif
    for (int order = 17; order >= (derivative ? 1 : 0); --order) {
        coefficient *= order + 2;
        value = value * x + ComplexPair<T>{T(coefficient * (derivative ? order : 1)), 0};
    }
    return value;
}

template <bool derivative, typename T>
__host__ __device__ T sinc_rad(T x) {
    using std::abs;
    using std::cos;
    using std::sin;
    if (abs(x) < T(1e-3)) {
        T square = x * x;
        if constexpr (derivative) {
            return x * (T(-1.0 / 3) + square * (T(1.0 / 30) - square * T(1.0 / 840)));
        }
        return 1 + square * (T(-1.0 / 6) + square * (T(1.0 / 120) - square * T(1.0 / 5040)));
    }
    if constexpr (derivative) {
        // Widen the subtraction where x*cos(x) and sin(x) nearly cancel.
        double y = x;
        return T((y * cos(y) - sin(y)) / (y * y));
    }
    return sin(x) / x;
}

template <typename T>
struct SymmetricPair {
    T a, b, d;
    __host__ __device__ ComplexPair<T> apply(ComplexPair<T> x) const {
        return {a * x.r + b * x.i, b * x.r + d * x.i};
    }
};

template <typename T>
struct EvolutionCoefficients {
    ComplexPair<T> u, v, rotation, lambda, z, w, base, mid;
    SymmetricPair<T> carry, write;
    T delta, inverse, alpha, difference, half, sinc, radial, scale, kc, ks;
};

template <typename T>
__host__ __device__ EvolutionCoefficients<T> coefficients(
    ComplexPair<T> u, T delta, T theta1, T theta2, ComplexPair<T> lambda, ComplexPair<T> rotation) {
    using std::exp;
    using std::expm1;
    using std::sin;
    auto x = lambda * delta;
    auto circular = phase(x.i);
    auto z = circular * exp(x.r);
    ComplexPair<T> w;
    if (x.dot(x) < T(1e-6)) {
        auto x2 = x * x;
        w = (ComplexPair<T>{1, 0} + x * T(0.5) + x2 * T(1.0 / 6) + (x2 * x) * T(1.0 / 24)) * delta;
    } else if (x.dot(x) < T(1)) {
        w = exprel_series<false>(x) * delta;
    } else {
        T half_sin = sin(x.i * T(0.5));
        ComplexPair<T> numerator{expm1(x.r) * circular.r - 2 * half_sin * half_sin, z.i};
        w = (numerator * lambda.conj()) * (1 / lambda.dot(lambda));
    }
    T radius_sq = u.dot(u);
    T denominator = radius_sq + T(0.01);
    T alpha = radius_sq / denominator;
    T difference = theta1 - theta2;
    T half = T(0.5) * alpha * difference;
    T radial = difference / denominator;
    T sinc = sinc_rad<false>(half), scale = sinc * radial;
    auto base = phase(theta2), mid = phase(theta2 + half);
    T kc = -mid.i * scale, ks = mid.r * scale;
    auto v = rotation * u;
    T rr = v.r * v.r, ri = v.r * v.i, ii = v.i * v.i;
    return {u, v, rotation, lambda, z, w, base, mid,
            {base.r + kc * rr, kc * ri, base.r + kc * ii},
            {base.i + ks * rr, ks * ri, base.i + ks * ii},
            delta, 1 / denominator, alpha, difference, half, sinc, radial, scale, kc, ks};
}

template <typename T>
__host__ __device__ Affine<T> transition(const EvolutionCoefficients<T>& a) {
    T zr = a.z.r, zi = a.z.i;
    const auto& c = a.carry;
    auto drive = a.write.apply(a.w * a.u);
    return {c.a * zr + c.b * zi, -c.a * zi + c.b * zr,
            c.b * zr + c.d * zi, -c.b * zi + c.d * zr, drive.r, drive.i};
}

template <typename T>
struct EvolutionGradient {
    ComplexPair<T> u;
    T delta, theta1, theta2, sigma, omega, phi;
};

template <typename T>
__host__ __device__ EvolutionGradient<T> vjp(
    const EvolutionCoefficients<T>& a, ComplexPair<T> state, ComplexPair<T> g) {
    auto y = a.z * state;
    auto b = a.w * a.u;
    T axis_y = a.v.dot(y), axis_b = a.v.dot(b), axis_g = a.v.dot(g);
    auto gv = (g * axis_y + y * axis_g) * a.kc + (g * axis_b + b * axis_g) * a.ks;
    T gkc = axis_g * axis_y, gks = axis_g * axis_b;
    T gscale = -a.mid.i * gkc + a.mid.r * gks;
    T gmid = (-a.mid.r * gkc - a.mid.i * gks) * a.scale;
    T ghalf = gmid + gscale * a.radial * sinc_rad<true>(a.half);
    T grad_radial = gscale * a.sinc;
    T grad_difference = grad_radial * a.inverse + ghalf * T(0.5) * a.alpha;
    T grad_radius_sq = (-grad_radial * a.radial
                        + ghalf * T(0.005) * a.difference * a.inverse) * a.inverse;

    T grad_theta2 = -a.base.i * g.dot(y) + a.base.r * g.dot(b) + gmid - grad_difference;
    T grad_phi = -gv.r * a.v.i + gv.i * a.v.r;
    auto gb = a.write.apply(g);
    auto grad_u = a.w.conj() * gb + a.rotation.conj() * gv + a.u * (2 * grad_radius_sq);
    auto gz = state.conj() * a.carry.apply(g);
    auto gw = a.u.conj() * gb;
    auto x = a.lambda * a.delta;
    ComplexPair<T> dw_lambda, dw_delta;
    if (x.dot(x) < T(1e-6)) {
        auto x2 = x * x;
        dw_lambda = (ComplexPair<T>{T(0.5), 0} + x * T(1.0 / 3) + x2 * T(0.125)) * (a.delta * a.delta);
        dw_delta = ComplexPair<T>{1, 0} + x + x2 * T(0.5) + (x2 * x) * T(1.0 / 6);
    } else if (x.dot(x) < T(1)) {
        auto series_gradient = exprel_series<true>(x);
        dw_lambda = series_gradient * (a.delta * a.delta);
        dw_delta = a.w * (1 / a.delta) + x * series_gradient;
    } else {
        dw_lambda = ((a.z * a.delta - a.w) * a.lambda.conj()) * (1 / a.lambda.dot(a.lambda));
        dw_delta = a.z;
    }
    auto grad_lambda = (a.z * a.delta).conj() * gz + dw_lambda.conj() * gw;
    T grad_delta = gz.dot(a.z * a.lambda) + gw.dot(dw_delta);
    return {grad_u, grad_delta, grad_difference, grad_theta2, -grad_lambda.r, grad_lambda.i, grad_phi};
}

// Fused scan kernels and launchers.
template <typename T>
struct EvolutionInput {
    const T *write, *delta, *theta, *poles, *phi;
    int length, heads, pole_count, channels;
};

template <typename T>
struct PoleParameters {
    ComplexPair<T> lambda, rotation;
};

template <typename T>
__device__ PoleParameters<T> pole_parameters(EvolutionInput<T> in, int head, int pole) {
    int index = head * in.pole_count + pole;
    return {{-in.poles[2 * index], in.poles[2 * index + 1]}, phase(in.phi[index])};
}

template <typename T>
__device__ EvolutionCoefficients<T> token_coefficients(
    EvolutionInput<T> in, PoleParameters<T> params, int64_t token, int head, int pole, int channel) {
    int64_t position = (token * in.heads + head) * in.pole_count + pole;
    const T* u = in.write + 2 * (position * in.channels + channel);
    const T* theta = in.theta + 2 * position;
    return coefficients(ComplexPair<T>{u[0], u[1]}, in.delta[position],
                        theta[0], theta[1], params.lambda, params.rotation);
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
    auto a = token_coefficients(in, params, token, head, lane / in.channels, lane % in.channels);
    auto m = transition(a);
    if constexpr (reverse) return {m.a, m.c, m.b, m.d, g[0], g[1]};
    return m;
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

constexpr int grad_buckets = 32;

template <typename T>
__global__ void fused_evolution_vjp(
    EvolutionInput<T> in, const T* states, const T* grad, const Affine<T>* tree, int leaves,
    T* grad_write, T* grad_delta, T* grad_theta, T* grad_poles, T* grad_phi) {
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
    __shared__ T gr[threads], gi[threads], gd[threads], gt1[threads], gt2[threads];
    T sigma = 0, omega = 0, phi = 0;
    for (int k = begin; k < end; ++k) {
        int t = in.length - 1 - k;
        T dt = 0, dt1 = 0, dt2 = 0;
        if (lane < lanes) {
            int64_t token = static_cast<int64_t>(batch) * in.length + t;
            int64_t index = base + t * static_cast<int64_t>(width);
            const T* g = grad + 2 * index;
            T next_r = next.a * adj_r + next.b * adj_i + g[0];
            adj_i = next.c * adj_r + next.d * adj_i + g[1];
            adj_r = next_r;
            const T* prev = states + 2 * (base + max(0, t - 1) * static_cast<int64_t>(width));
            auto a = token_coefficients(in, params, token, head, pole, channel);
            auto v = vjp(a, t ? ComplexPair<T>{prev[0], prev[1]} : ComplexPair<T>{0, 0},
                         ComplexPair<T>{adj_r, adj_i});
            auto m = transition(a);
            next = {m.a, m.c, m.b, m.d, 0, 0};
            auto out = grad_write + 2 * index;
            out[0] = v.u.r;
            out[1] = v.u.i;
            dt = v.delta;
            sigma += v.sigma; omega += v.omega;
            dt1 = v.theta1; dt2 = v.theta2; phi += v.phi;
        }
        gd[lane] = dt; gt1[lane] = dt1; gt2[lane] = dt2;
        __syncthreads();
        if (lane < in.pole_count) {
            T d = 0, a = 0, b = 0;
            for (int c = 0; c < in.channels; ++c) {
                int i = lane * in.channels + c;
                d += gd[i]; a += gt1[i]; b += gt2[i];
            }
            int64_t pos = ((static_cast<int64_t>(batch) * in.length + t) * in.heads + head)
                * in.pole_count + lane;
            grad_delta[pos] = d;
            grad_theta[2 * pos] = a;
            grad_theta[2 * pos + 1] = b;
        }
        __syncthreads();
    }
    int bucket = (blockIdx.y + 7 * batch) % grad_buckets;
    gr[lane] = sigma; gi[lane] = omega; gt1[lane] = phi;
    __syncthreads();
    if (lane < in.pole_count) {
        T gs = 0, go = 0, gphi = 0;
        for (int c = 0; c < in.channels; ++c) {
            int i = lane * in.channels + c;
            gs += gr[i]; go += gi[i]; gphi += gt1[i];
        }
        int index = (bucket * in.heads + head) * in.pole_count + lane;
        atomicAdd(grad_poles + 2 * index, gs);
        atomicAdd(grad_poles + 2 * index + 1, go);
        atomicAdd(grad_phi + index, gphi);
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
    const at::Tensor& u, const at::Tensor& delta, const at::Tensor& theta,
    const at::Tensor& poles, const at::Tensor& phi) {
    auto batch = u.size(0), length = u.size(1), heads = u.size(2);
    auto pole_count = u.size(3), channels = u.size(4);
    auto output = at::empty(u.sizes(), u.options());
    int chunks = (length + chunk - 1) / chunk, leaves = prefix_leaves(chunks);
    c10::cuda::CUDAGuard guard(u.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(u.scalar_type(), "fused_evolution_scan", [&] {
        EvolutionInput<scalar_t> in{u.const_data_ptr<scalar_t>(), delta.const_data_ptr<scalar_t>(),
            theta.const_data_ptr<scalar_t>(), poles.const_data_ptr<scalar_t>(), phi.const_data_ptr<scalar_t>(),
            static_cast<int>(length), static_cast<int>(heads), static_cast<int>(pole_count), static_cast<int>(channels)};
        auto summaries = summarize_evolution<scalar_t, false>(in, nullptr, batch, leaves, u.options(), stream);
        auto tree = leaves == 1 ? nullptr : reinterpret_cast<Affine<scalar_t>*>(summaries.data_ptr<scalar_t>());
        fused_evolution_scan<scalar_t, false, false><<<dim3(heads, chunks, batch), threads, 0, stream>>>(
            in, nullptr, tree, output.data_ptr<scalar_t>(), leaves);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
