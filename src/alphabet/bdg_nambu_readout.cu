#include <cuda_bf16.h>

namespace {

constexpr int channels = 4;
constexpr int poles = 32;
constexpr int modes = channels * poles;
constexpr int directions = 4;
constexpr int tile_pixels = 16;
constexpr int base_coordinates = 48;
constexpr int squeeze_coordinates = 12;
constexpr int bdg_coordinates = 96;
constexpr int anchored = directions + 1;
constexpr int unified_coordinates = 8 + 2 * anchored * anchored;
constexpr int holomorphic = 8;
constexpr int normal = 16;
constexpr int conjugate = 48;
constexpr int pairing = 56;
constexpr float root_two = 1.4142135623730950488f;
enum class Radius { SoftNorm, Rayleigh, Rms, Polynomial };

struct Complex {
    float re, im;
};

__device__ __forceinline__ Complex add(Complex a, Complex b) {
    return {a.re + b.re, a.im + b.im};
}

__device__ __forceinline__ Complex scale(Complex a, float b) {
    return {a.re * b, a.im * b};
}

__device__ __forceinline__ float dot(Complex a, Complex b) {
    return a.re * b.re + a.im * b.im;
}

__device__ __forceinline__ Complex mul(Complex a, Complex b) {
    return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
}

__device__ __forceinline__ Complex conj(Complex a) {
    return {a.re, -a.im};
}

__device__ __forceinline__ float mean(float value) {
    #pragma unroll
    for (int offset = poles / 2; offset > 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value / poles;
}

template<Radius radius>
__device__ __forceinline__ float inverse_radius(const Complex (&z)[directions], float epsilon) {
    float power = (dot(z[0], z[0]) + dot(z[1], z[1])) +
                  (dot(z[2], z[2]) + dot(z[3], z[3]));
    if constexpr (radius == Radius::Rms)
        power = mean(power) / directions;
    float denominator = power + epsilon;
    return denominator > 0.0f ? rsqrtf(denominator) : 0.0f;
}

__device__ __forceinline__ Complex weight(const float* w, int i, int j) {
    return {w[i * modes], w[j * modes]};
}

__device__ __forceinline__ float squeeze_weight(const float* w, int component, int d) {
    return w[(base_coordinates + component * directions + d) * modes];
}

__device__ __forceinline__ Complex squeeze(Complex z, const float* w, int d) {
    float c = squeeze_weight(w, 0, d);
    float sr = squeeze_weight(w, 1, d);
    float si = squeeze_weight(w, 2, d);
    return {(c + sr) * z.re + si * z.im, si * z.re + (c - sr) * z.im};
}

template<class T> __device__ __forceinline__ T store_scalar(float value);
template<> __device__ __forceinline__ float store_scalar(float value) { return value; }
template<> __device__ __forceinline__ __nv_bfloat16 store_scalar(float value) {
    return __float2bfloat16(value);
}

struct Exchange {
    float re[directions][channels][poles];
    float im[directions][channels][poles];

    __device__ __forceinline__ void store(int d, int g, int p, Complex value) {
        re[d][g][p] = value.re;
        im[d][g][p] = value.im;
    }

    __device__ __forceinline__ Complex load(int d, int g, int p) const {
        return {re[d][g][p], im[d][g][p]};
    }
};

__device__ __forceinline__ int field_offset(int pixel, int pixels, int d, int g, int p,
                                            bool grouped) {
    return grouped ? ((g * pixels + pixel) * directions + d) * (2 * poles) + p
                   : (pixel * directions + d) * (2 * modes) + p * channels + g;
}

template<class T>
__device__ __forceinline__ void load_field(const T* x, int pixel, int pixels, int g, int p,
                                           bool grouped, Complex (&z)[directions], Exchange& shared) {
    int plane = grouped ? poles : modes;
    #pragma unroll
    for (int d = 0; d < directions; ++d) {
        int offset = field_offset(pixel, pixels, d, g, p, grouped);
        z[d] = {static_cast<float>(x[offset]), static_cast<float>(x[offset + plane])};
        shared.store(d, g, p, z[d]);
    }
}

__device__ __forceinline__ void mix(Complex (&z)[directions], const Exchange& input,
                                    const float* w, int g, int p) {
    Complex correction[directions] = {};
    #pragma unroll
    for (int source = 0; source < channels; ++source) {
        Complex coefficient = conj(weight(w, source, channels + source));
        #pragma unroll
        for (int d = 0; d < directions; ++d)
            correction[d] = add(correction[d], mul(input.load(d, source, p), coefficient));
    }
    #pragma unroll
    for (int d = 0; d < directions; ++d)
        z[d] = add(z[d], correction[d]);
}

__device__ __forceinline__ Complex pair_features(Complex x, Complex y, bool diagonal) {
    return scale(conj(mul(x, y)), diagonal ? 1.0f : root_two);
}

__device__ __forceinline__ Complex paired_quadratic(const Complex (&z)[directions],const float* w){
 Complex result{};
 #pragma unroll
 for(int i=0;i<directions;i++){
  int diagonal=i*directions+i;float power=dot(z[i],z[i]);
  result=add(result,scale(weight(w,normal+diagonal,normal+16+diagonal),power));
  #pragma unroll
  for(int j=i+1;j<directions;j++){
   int a=i*directions+j,b=j*directions+i;
   Complex pair=mul(conj(z[i]),z[j]),u=weight(w,normal+a,normal+16+a),v=weight(w,normal+b,normal+16+b);
   result=add(result,{(u.re+v.re)*pair.re+(v.im-u.im)*pair.im,(u.im+v.im)*pair.re+(u.re-v.re)*pair.im});
  }
 }
 return result;
}

template<bool BdG>
__device__ __forceinline__ void quadratic(const Complex (&z)[directions], const float* w,
                                           Complex& nr, Complex& an) {
    Complex rows[directions];
    #pragma unroll
    for (int i = 0; i < directions; ++i) {
        Complex sum = {};
        #pragma unroll
        for (int j = 0; j < directions; ++j) {
            int index = i * directions + j;
            sum = add(sum, mul(weight(w, normal + index, normal + 16 + index), z[j]));
        }
        rows[i] = mul(conj(z[i]), sum);
    }
    nr = add(add(rows[0], rows[1]), add(rows[2], rows[3]));
    an = {};
    if constexpr (BdG) {
        int k = 0;
        #pragma unroll
        for (int row = 0; row < directions; ++row) {
            Complex phi = pair_features(z[row], z[row], true);
            an = add(an, {dot(weight(w, pairing+k, pairing+10+k), phi),
                          dot(weight(w, pairing+20+k, pairing+30+k), phi)});
            ++k;
        }
        #pragma unroll
        for (int i = 0; i < directions - 1; ++i) {
            #pragma unroll
            for (int j = i + 1; j < directions; ++j) {
                Complex phi = pair_features(z[i], z[j], false);
                an = add(an, {dot(weight(w, pairing+k, pairing+10+k), phi),
                              dot(weight(w, pairing+20+k, pairing+30+k), phi)});
                ++k;
            }
        }
    }
}

struct Norm {
    float inv_power, rms, soft;
    Complex normalized;
};

__device__ __forceinline__ Norm equilibrate(const Complex (&z)[directions],
                                            Complex& nr, Complex& an, float epsilon) {
    float power = mean((dot(z[0], z[0]) + dot(z[1], z[1])) +
                       (dot(z[2], z[2]) + dot(z[3], z[3]))) / directions;
    float inv = power > 0 ? __fdividef(1.0f, power + epsilon) : 1.0f;
    nr = scale(nr, inv);
    an = scale(an, inv);
    Complex q = add(nr, an);
    return {inv, sqrtf(power), rsqrtf(1.0f + mean(dot(q, q))), q};
}

struct UnifiedMeasurement {
    Complex value;
    float inverse_rms, rms, soft;
};

__device__ __forceinline__ Complex unified_weight(const float* w, int index) {
    return weight(w, 8 + index, 8 + anchored * anchored + index);
}

__device__ __forceinline__ UnifiedMeasurement measure_unified(
    const Complex (&z)[directions], const float* w, float epsilon, Complex (&phi)[anchored]
) {
    float power = mean((dot(z[0], z[0]) + dot(z[1], z[1])) +
                       (dot(z[2], z[2]) + dot(z[3], z[3]))) / directions;
    float inverse = power + epsilon > 0 ? rsqrtf(power + epsilon) : 1.0f;
    phi[0] = {1.0f, 0.0f};
    #pragma unroll
    for (int d = 0; d < directions; ++d)
        phi[d + 1] = scale(z[d], inverse);
    Complex value = {};
    #pragma unroll
    for (int i = 0; i < anchored; ++i) {
        Complex row = unified_weight(w, i * anchored);
        #pragma unroll
        for (int j = 1; j < anchored; ++j)
            row = add(row, mul(unified_weight(w, i * anchored + j), phi[j]));
        value = add(value, mul(conj(phi[i]), row));
    }
    return {value, inverse, sqrtf(power), rsqrtf(1.0f + mean(dot(value, value)))};
}

template<class T, bool BdG, bool Su11, bool Unified, Radius radius, class Output = float>
__device__ __forceinline__ void forward(const T* x, const float* weights, int pixels, int grouped,
                                        float epsilon, Output* y, Exchange& input) {
    int p = threadIdx.x % poles, g = threadIdx.x / poles;
    int pixel = blockIdx.x;
    const float* w = weights + threadIdx.x;
    Complex z[directions];
    load_field(x, pixel, pixels, g, p, grouped, z, input);
    __syncthreads();
    mix(z, input, w, g, p);
    if constexpr (Su11) {
        #pragma unroll
        for (int d = 0; d < directions; ++d)
            z[d] = squeeze(z[d], w, d);
    }
    Complex value;
    if constexpr (Unified) {
        Complex phi[anchored];
        UnifiedMeasurement measurement = measure_unified(z, w, epsilon, phi);
        value = scale(measurement.value, measurement.rms * measurement.soft);
    } else {
        Complex nr, an;
        if constexpr (radius == Radius::Polynomial) {
            nr = paired_quadratic(z, w);
            an = {};
        } else {
            quadratic<BdG>(z, w, nr, an);
        }
        Complex anchor = {}, pairing_anchor = {};
        #pragma unroll
        for (int d = 0; d < directions; ++d) {
            anchor = add(anchor, mul(conj(weight(w, holomorphic+d, holomorphic+4+d)), z[d]));
            if constexpr (BdG)
                pairing_anchor = add(pairing_anchor,
                                     mul(weight(w, conjugate+d, conjugate+4+d), conj(z[d])));
        }
        float outer;
        if constexpr (radius == Radius::SoftNorm) {
            Norm n = equilibrate(z, nr, an, epsilon);
            outer = n.rms * n.soft;
        } else if constexpr (radius == Radius::Polynomial) {
            outer = 1.0f;
        } else {
            outer = inverse_radius<radius>(z, epsilon);
        }
        value = add(add(anchor, pairing_anchor), add(scale(nr, outer), scale(an, outer)));
    }
    int index = pixel * (2 * modes) + p * channels + g;
    y[index] = store_scalar<Output>(value.re);
    y[index + modes] = store_scalar<Output>(value.im);
}

template<int Coordinates>
__device__ __forceinline__ void pair_backward(const float* w, Complex x, Complex y,
                                              int k, float factor, Complex dq,
                                              float (&partials)[Coordinates],
                                              Complex& dx, Complex& dy) {
    Complex phi = pair_features(x, y, factor == 1.0f);
    partials[pairing+k] += dq.re * phi.re;
    partials[pairing+10+k] += dq.re * phi.im;
    partials[pairing+20+k] += dq.im * phi.re;
    partials[pairing+30+k] += dq.im * phi.im;
    Complex coeff = add(scale(weight(w, pairing+k, pairing+10+k), dq.re),
                        scale(weight(w, pairing+20+k, pairing+30+k), dq.im));
    dx = add(dx, scale(conj(mul(coeff, y)), factor));
    dy = add(dy, scale(conj(mul(coeff, x)), factor));
}

__device__ __forceinline__ void unified_backward(
    const Complex (&z)[directions], const float* w, Complex upstream, float epsilon,
    float (&sums)[unified_coordinates], Complex (&dz)[directions]
) {
    Complex phi[anchored];
    UnifiedMeasurement m = measure_unified(z, w, epsilon, phi);
    float coupling = mean(dot(upstream, m.value));
    Complex dm = scale(add(upstream, scale(m.value, -coupling * m.soft * m.soft)),
                       m.rms * m.soft);
    Complex dphi[anchored] = {};
    #pragma unroll
    for (int i = 0; i < anchored; ++i) {
        #pragma unroll
        for (int j = 0; j < anchored; ++j) {
            int k = i * anchored + j;
            Complex delta = mul(mul(phi[i], conj(phi[j])), dm);
            sums[8 + k] += delta.re;
            sums[8 + anchored * anchored + k] += delta.im;
            if (i || j) {
                Complex coefficient = mul(unified_weight(w, k), conj(dm));
                if (i)
                    dphi[i] = add(dphi[i], mul(coefficient, phi[j]));
                if (j)
                    dphi[j] = add(dphi[j], mul(conj(coefficient), phi[i]));
            }
        }
    }
    float norm_grad = mean((dot(dphi[1], phi[1]) + dot(dphi[2], phi[2])) +
                           (dot(dphi[3], phi[3]) + dot(dphi[4], phi[4])));
    float drms = m.rms > 0 ? __fdividef(coupling * m.soft, 2.0f * m.rms) : 0.0f;
    float d_power = 0.5f * (drms - 0.5f * m.inverse_rms * m.inverse_rms * norm_grad);
    #pragma unroll
    for (int d = 0; d < directions; ++d)
        dz[d] = add(scale(dphi[d + 1], m.inverse_rms), scale(z[d], d_power));
}

template<class T, bool BdG, bool Su11, bool Unified, Radius radius, class Output = float>
__device__ __forceinline__ void backward(const T* x, const float* weights, const Output* dy,
                                         int pixels, int grouped, float epsilon, T* dx,
                                         float* partial, Exchange& input, Exchange& grad) {
    constexpr int coordinates = Unified ? unified_coordinates : BdG ? bdg_coordinates :
        base_coordinates + (Su11 ? squeeze_coordinates : 0);
    int p = threadIdx.x % poles, g = threadIdx.x / poles;
    const float* w = weights + threadIdx.x;
    float sums[coordinates] = {};
    int tile = radius == Radius::Polynomial && pixels >= 8192 ? 32 : tile_pixels;
    int first = blockIdx.x * tile;
    int last = min(pixels, first + tile);
    for (int pixel = first; pixel < last; ++pixel) {
        Complex z[directions], dz[directions];
        load_field(x, pixel, pixels, g, p, grouped, z, input);
        __syncthreads();
        mix(z, input, w, g, p);
        Complex unsqueezed[directions];
        if constexpr (Su11) {
            #pragma unroll
            for (int d = 0; d < directions; ++d) {
                unsqueezed[d] = z[d];
                z[d] = squeeze(z[d], w, d);
            }
        }

        int index = pixel * (2 * modes) + p * channels + g;
        Complex upstream = {dy[index], dy[index + modes]};
        if constexpr (Unified) {
            unified_backward(z, w, upstream, epsilon, sums, dz);
        } else {
            Complex nr, an;
            quadratic<BdG>(z, w, nr, an);
            float d_power;
            Complex dq;
            if constexpr (radius == Radius::SoftNorm) {
                Norm n = equilibrate(z, nr, an, epsilon);
                float coupling = mean(dot(upstream, n.normalized));
                Complex dn = scale(add(upstream, scale(n.normalized, -coupling * n.soft * n.soft)),
                                   n.rms * n.soft);
                // SoftNorm's radial derivative is soft³, including the cross-pole term.
                float d_normalized_power = BdG ? mean(dot(dn, n.normalized))
                    : coupling * n.rms * n.soft * n.soft * n.soft;
                d_power = 0.5f * ((n.rms > 0 ? __fdividef(coupling * n.soft, 2.0f * n.rms) : 0.0f)
                                  - n.inv_power * d_normalized_power);
                dq = scale(dn, n.inv_power);
            } else if constexpr (radius == Radius::Polynomial) {
                d_power = 0.0f;
                dq = upstream;
            } else {
                float inverse = inverse_radius<radius>(z, epsilon);
                float coupling = dot(upstream, nr);
                if constexpr (radius == Radius::Rms)
                    coupling = mean(coupling) / directions;
                d_power = -coupling * inverse * inverse * inverse;
                dq = scale(upstream, inverse);
            }
            #pragma unroll
            for (int i = 0; i < directions; ++i) {
                Complex da = mul(z[i], conj(upstream));
                sums[holomorphic+i] += da.re;
                sums[holomorphic+4+i] += da.im;
                dz[i] = add(mul(weight(w, holomorphic+i, holomorphic+4+i), upstream),
                            scale(z[i], d_power));
                if constexpr (BdG) {
                    Complex dc = mul(z[i], upstream);
                    sums[conjugate+i] += dc.re;
                    sums[conjugate+4+i] += dc.im;
                    dz[i] = add(dz[i], mul(weight(w, conjugate+i, conjugate+4+i), conj(upstream)));
                }
            }
            if constexpr (radius == Radius::Polynomial) {
                #pragma unroll
                for (int i=0; i<directions; ++i) {
                    const int diagonal=i*directions+i;
                    const float power=dot(z[i],z[i]);
                    sums[normal+diagonal] += power*dq.re;
                    sums[normal+16+diagonal] += power*dq.im;
                    const Complex d=weight(w,normal+diagonal,normal+16+diagonal);
                    dz[i]=add(dz[i],scale(z[i],2.f*dot(d,dq)));
                    #pragma unroll
                    for (int j=i+1; j<directions; ++j) {
                        const int ij=i*directions+j, ji=j*directions+i;
                        const Complex pair=mul(z[i],conj(z[j]));
                        const Complex du=mul(pair,dq), dl=mul(conj(pair),dq);
                        sums[normal+ij] += du.re;
                        sums[normal+16+ij] += du.im;
                        sums[normal+ji] += dl.re;
                        sums[normal+16+ji] += dl.im;
                        const Complex upper=weight(w,normal+ij,normal+16+ij);
                        const Complex lower=weight(w,normal+ji,normal+16+ji);
                        const Complex grad=add(mul(upper,conj(dq)),conj(mul(lower,conj(dq))));
                        dz[i]=add(dz[i],mul(grad,z[j]));
                        dz[j]=add(dz[j],mul(conj(grad),z[i]));
                    }
                }
            } else {
            #pragma unroll
            for (int i = 0; i < directions; ++i) {
                #pragma unroll
                for (int j = 0; j < directions; ++j) {
                    int k = i * directions + j;
                    Complex coefficient = weight(w, normal+k, normal+16+k);
                    if constexpr (!BdG) {
                        if (i == j) {
                            float intensity = dot(z[i], z[i]);
                            sums[normal+k] += intensity * dq.re;
                            sums[normal+16+k] += intensity * dq.im;
                            dz[i] = add(dz[i], scale(z[i], 2.0f * dot(coefficient, dq)));
                            continue;
                        }
                    }
                    Complex delta = mul(mul(z[i], conj(z[j])), dq);
                    sums[normal+k] += delta.re;
                    sums[normal+16+k] += delta.im;
                    Complex c = mul(coefficient, conj(dq));
                    dz[i] = add(dz[i], mul(c, z[j]));
                    dz[j] = add(dz[j], mul(conj(c), z[i]));
                }
            }
            }
            if constexpr (BdG) {
                #pragma unroll
                for (int i = 0; i < directions; ++i)
                    pair_backward(w, z[i], z[i], i, 1.0f, dq, sums, dz[i], dz[i]);

                int k = 4;
                #pragma unroll
                for (int i = 0; i < directions - 1; ++i) {
                    #pragma unroll
                    for (int j = i + 1; j < directions; ++j)
                        pair_backward(w, z[i], z[j], k++, root_two, dq, sums, dz[i], dz[j]);
                }
            }
        }
        #pragma unroll
        for (int d = 0; d < directions; ++d) {
            if constexpr (Su11) {
                Complex state = unsqueezed[d], delta = dz[d];
                sums[base_coordinates + d] += dot(delta, state);
                sums[base_coordinates + directions + d] += dot(delta, {state.re, -state.im});
                sums[base_coordinates + 2 * directions + d] += dot(delta, {state.im, state.re});
                // The real two-by-two transform is symmetric.
                dz[d] = squeeze(delta, w, d);
            }
            grad.store(d, g, p, dz[d]);
        }

        __syncthreads();
        // This lane owns the weights for output g. For dx it instead reads
        // the column for every output with g as the input coordinate.
        Complex correction[directions] = {};
        #pragma unroll
        for (int other = 0; other < channels; ++other) {
            Complex dw = {};
            const float* other_out = weights + other * poles + p;
            Complex c = weight(other_out, g, channels + g);
            #pragma unroll
            for (int d = 0; d < directions; ++d) {
                dw = add(dw, mul(input.load(d, other, p), conj(dz[d])));
                correction[d] = add(correction[d], mul(grad.load(d, other, p), c));
            }
            sums[other] += dw.re;
            sums[channels + other] += dw.im;
        }
        int plane = grouped ? poles : modes;
        #pragma unroll
        for (int d = 0; d < directions; ++d) {
            int offset = field_offset(pixel, pixels, d, g, p, grouped);
            Complex result = add(dz[d], correction[d]);
            dx[offset] = store_scalar<T>(result.re);
            dx[offset + plane] = store_scalar<T>(result.im);
        }
        // Finish reading both exchanges before any warp overwrites them.
        __syncthreads();
    }
    float* out = partial + blockIdx.x * coordinates * modes + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < coordinates; ++i)
        out[i * modes] = sums[i];
}

}  // namespace

#define ENTRYPOINTS(T, suffix, bdg, su11, unified, label, radius)                               \
extern "C" __global__ void bdg_forward_##label##_##suffix(                               \
    const T* x, const float* w, int pixels, int grouped, float epsilon, float* y) {       \
    __shared__ Exchange input;                                                         \
    forward<T, bdg, su11, unified, Radius::radius>(x, w, pixels, grouped, epsilon, y, input);             \
}                                                                                      \
extern "C" __global__ void bdg_backward_##label##_##suffix(                              \
    const T* x, const float* w, const float* dy, int pixels, int grouped, float epsilon, \
    T* dx, float* partial) {                                                            \
    __shared__ Exchange input, grad;                                                   \
    backward<T, bdg, su11, unified, Radius::radius>(x, w, dy, pixels, grouped, epsilon, dx, partial, input, grad); \
}

ENTRYPOINTS(float, fp32, true, false, false, full, SoftNorm)
ENTRYPOINTS(float, fp32, false, false, false, lean, SoftNorm)
ENTRYPOINTS(float, fp32, false, true, false, su11, SoftNorm)
ENTRYPOINTS(float, fp32, false, false, true, unified5x5, SoftNorm)
ENTRYPOINTS(__nv_bfloat16, bf16, true, false, false, full, SoftNorm)
ENTRYPOINTS(__nv_bfloat16, bf16, false, false, false, lean, SoftNorm)
ENTRYPOINTS(__nv_bfloat16, bf16, false, true, false, su11, SoftNorm)
ENTRYPOINTS(__nv_bfloat16, bf16, false, false, true, unified5x5, SoftNorm)
ENTRYPOINTS(float, fp32, false, false, false, lean_rayleigh, Rayleigh)
ENTRYPOINTS(float, fp32, false, true, false, su11_rayleigh, Rayleigh)
ENTRYPOINTS(float, fp32, false, false, false, lean_rms, Rms)
ENTRYPOINTS(float, fp32, false, true, false, su11_rms, Rms)
ENTRYPOINTS(__nv_bfloat16, bf16, false, false, false, lean_rayleigh, Rayleigh)
ENTRYPOINTS(__nv_bfloat16, bf16, false, true, false, su11_rayleigh, Rayleigh)
ENTRYPOINTS(__nv_bfloat16, bf16, false, false, false, lean_rms, Rms)
ENTRYPOINTS(__nv_bfloat16, bf16, false, true, false, su11_rms, Rms)

ENTRYPOINTS(float, fp32, false, true, false, su11_polynomial, Polynomial)
ENTRYPOINTS(__nv_bfloat16, bf16, false, true, false, su11_polynomial, Polynomial)

extern "C" __global__ void bdg_forward_su11_polynomial_native_bf16(
    const __nv_bfloat16* x, const float* w, int pixels, int grouped, float epsilon, __nv_bfloat16* y) {
    __shared__ Exchange input;
    forward<__nv_bfloat16, false, true, false, Radius::Polynomial>(x,w,pixels,grouped,epsilon,y,input);
}

extern "C" __global__ void bdg_backward_su11_polynomial_native_bf16(
    const __nv_bfloat16* x, const float* w, const __nv_bfloat16* dy, int pixels, int grouped,
    float epsilon, __nv_bfloat16* dx, float* partial) {
    __shared__ Exchange input, grad;
    backward<__nv_bfloat16, false, true, false, Radius::Polynomial>(
        x,w,dy,pixels,grouped,epsilon,dx,partial,input,grad);
}

// Each warp owns 32 consecutive coordinates and a fixed subset of the
// first-stage tiles. This order is independent of CTA scheduling.
extern "C" __global__ void bdg_reduce(const float* partial, int tiles, int width, float* dw) {
    __shared__ float subtotals[8][32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    int index = blockIdx.x * 32 + lane;
    float value = 0;
    for (int tile = warp; tile < tiles; tile += 8)
        value += partial[tile * width + index];
    subtotals[warp][lane] = value;
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int row = 1; row < 8; ++row)
            value += subtotals[row][lane];
        dw[index] = value;
    }
}

