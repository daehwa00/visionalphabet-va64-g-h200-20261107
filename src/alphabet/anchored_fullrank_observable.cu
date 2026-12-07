#include <cuda_bf16.h>
#include <cuda_fp16.h>

namespace {

struct Complex {
    float r, i;
};

__device__ Complex operator+(Complex a, Complex b) {
    return {__fadd_rn(a.r, b.r), __fadd_rn(a.i, b.i)};
}

__device__ Complex operator*(Complex a, Complex b) {
    return {__fsub_rn(__fmul_rn(a.r, b.r), __fmul_rn(a.i, b.i)),
            __fadd_rn(__fmul_rn(a.r, b.i), __fmul_rn(a.i, b.r))};
}

__device__ Complex operator*(Complex a, float b) { return {a.r * b, a.i * b}; }
__device__ Complex conj(Complex a) { return {a.r, -a.i}; }

template <typename T, typename Index, typename Stride>
__device__ Complex load(const T* data, Index index, Stride stride) {
    return {float(data[index]), float(data[index + stride])};
}

template <typename T, typename Index, typename Stride>
__device__ void store(T* data, Index index, Stride stride, Complex value) {
    data[index] = T(value.r);
    data[index + stride] = T(value.i);
}

template <typename T>
__device__ Complex round_state(Complex value) {
    return {float(T(value.r)), float(T(value.i))};
}

constexpr int kParameters = 40;
constexpr int kStripes = 64;
constexpr int kPixelsPerBlock = 16;

struct Weights {
    const float *ar, *ai, *ore, *oim;
};

struct Pair {
    Complex h, k;
};

struct Readout {
    Complex anchor[4];
    Complex diagonal[4];
    Pair off_diagonal[6];

    __device__ Readout(Weights weights, int mode, int modes) {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            anchor[a] = {weights.ar[a * modes + mode], weights.ai[a * modes + mode]};
            const int diag = mode * 16 + 5 * a;
            diagonal[a] = {weights.ore[diag], weights.oim[diag]};
        }
        int pair = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a + 1; b < 4; ++b, ++pair) {
                const int ab = mode * 16 + 4 * a + b, ba = mode * 16 + 4 * b + a;
                const Complex plus = {weights.ore[ab], weights.oim[ab]};
                const Complex minus = {weights.ore[ba], -weights.oim[ba]};
                off_diagonal[pair] = {
                    plus * 0.5f + minus * 0.5f,
                    (plus * 0.5f + minus * -0.5f) * Complex{0, -1},
                };
            }
        }
    }

    __device__ Complex quadratic(const Complex (&psi)[4]) const {
        Complex value{};
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const float power = psi[a].r * psi[a].r + psi[a].i * psi[a].i;
            value = value + diagonal[a] * power;
        }
        int pair = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a + 1; b < 4; ++b, ++pair) {
                const Complex cross = conj(psi[a]) * psi[b];
                const Pair p = off_diagonal[pair];
                value = value + Complex{(p.h * cross).r, (p.k * cross).r} * 2.0f;
            }
        }
        return value;
    }

    __device__ Complex linear(const Complex (&psi)[4]) const {
        Complex result = conj(anchor[0]) * psi[0];
        #pragma unroll
        for (int a = 1; a < 4; ++a)
            result = result + conj(anchor[a]) * psi[a];
        return result;
    }

    __device__ void backward(const Complex (&psi)[4], Complex (&grad)[4],
                             Complex g, Complex qg, float (&partial)[kParameters]) const {
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            const float diag = qg.r * diagonal[a].r + qg.i * diagonal[a].i;
            grad[a] = anchor[a] * g + psi[a] * (2 * diag);
            const Complex da = conj(g) * psi[a];
            partial[32 + a] += da.r;
            partial[36 + a] += da.i;
            const float power = psi[a].r * psi[a].r + psi[a].i * psi[a].i;
            partial[5 * a] += qg.r * power;
            partial[16 + 5 * a] += qg.i * power;
        }
        int pair = 0;
        #pragma unroll
        for (int a = 0; a < 4; ++a) {
            #pragma unroll
            for (int b = a + 1; b < 4; ++b, ++pair) {
                const Pair p = off_diagonal[pair];
                const Complex c = p.h * qg.r + p.k * qg.i;
                grad[a] = grad[a] + (c * psi[b]) * 2;
                grad[b] = grad[b] + (conj(c) * psi[a]) * 2;
                const Complex cross = conj(psi[a]) * psi[b];
                const Complex upper = conj(cross) * qg;
                const Complex lower = cross * qg;
                partial[4 * a + b] += upper.r;
                partial[16 + 4 * a + b] += upper.i;
                partial[4 * b + a] += lower.r;
                partial[16 + 4 * b + a] += lower.i;
            }
        }
    }
};

__device__ float warp_sum(float value) {
    #pragma unroll
    for (int stride = 16; stride; stride >>= 1)
        value += __shfl_down_sync(0xffffffff, value, stride);
    return value;
}

__device__ float block_sum(float value, float* shared) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0)
        shared[warp] = value;
    __syncthreads();
    float result = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w)
        if (32 * w < blockDim.x)
            result += shared[w];
    __syncthreads();
    return result;
}

__device__ float softnorm_scale(Complex q, int modes, float* shared) {
    return rsqrtf(1 + block_sum(q.r * q.r + q.i * q.i, shared) / modes);
}

__device__ Complex softnorm_backward(Complex q, Complex g, float inv, int modes, float* shared) {
    const float dot = block_sum(g.r * q.r + g.i * q.i, shared);
    return g * inv + q * (-dot * inv * inv * inv / modes);
}

__device__ void reduce_parameters(
    float* partials, const float (&values)[kParameters], int mode, int modes
) {
    const int offset = ((blockIdx.x % kStripes) * kParameters) * modes + mode;
    #pragma unroll
    for (int i = 0; i < kParameters; ++i)
        atomicAdd(partials + offset + i * modes, values[i]);
}

template <bool Backward>
__device__ void collapse(const float* input, Weights weights, const float* upstream,
                         float* output, float* partials, int pixels, int modes) {
    __shared__ float shared[4];
    const int mode = threadIdx.x;
    const bool active = mode < modes;
    const Readout readout(weights, active ? mode : 0, modes);
    float partial[kParameters]{};
    const int first = int(blockIdx.x) * (Backward ? kPixelsPerBlock : 1);
    const int end = min(pixels, first + (Backward ? kPixelsPerBlock : 1));
    for (int pixel = first; pixel < end; ++pixel) {
        Complex states[4]{};
        #pragma unroll
        for (int a = 0; a < 4; ++a)
            if (active)
                states[a] = load(input, (pixel * 4 + a) * 2 * modes + mode, modes);
        const Complex q = readout.quadratic(states);
        const float inverse = softnorm_scale(q, modes, shared);
        if constexpr (Backward) {
            const Complex g = active ? load(upstream, pixel * 2 * modes + mode, modes) : Complex{};
            const Complex qg = softnorm_backward(q, g, inverse, modes, shared);
            Complex grad[4];
            readout.backward(states, grad, g, qg, partial);
            #pragma unroll
            for (int a = 0; a < 4; ++a)
                if (active)
                    store(output, (pixel * 4 + a) * 2 * modes + mode, modes, grad[a]);
        } else if (active) {
            store(output, pixel * 2 * modes + mode, modes, readout.linear(states) + q * inverse);
        }
    }
    if constexpr (Backward)
        if (active)
            reduce_parameters(partials, partial, mode, modes);
}

struct Pole {
    const float *ar, *ai, *gr, *gi;
};

struct Gain {
    const float *x, *y, *global;
    float epsilon;
    int kind;
};

template<class Index> struct LineT {
    int b, x; Index plane; int height, width, modes, mode;
    __device__ Index offset(int row) const { return ((static_cast<Index>(b) * height + row) * width + x) * modes + mode; }
};

using Line = LineT<int>;

template<class Index>
__device__ float inverse_gain(Gain gain, LineT<Index> line, int row, int slot) {
    if (gain.kind == 1)
        return gain.global[line.mode];
    const int x = (slot / 2) * line.width + line.x;
    const int y = (slot % 2) * line.height + row;
    return rsqrtf(fmaxf(gain.x[x * line.modes + line.mode] *
                       gain.y[y * line.modes + line.mode], gain.epsilon));
}

template <typename T>
__device__ void grid_forward(const T* input, Pole pole, Gain gain, T* output,
                             int batch, int height, int width, int modes) {
    const int mode = blockIdx.y * blockDim.x + threadIdx.x;
    if (mode >= modes)
        return;
    const Line line = {int(blockIdx.x) / width, int(blockIdx.x) % width,
                       batch * height * width * modes, height, width, modes, mode};
    const Complex a = {pole.ar[mode], pole.ai[mode]};
    const Complex g = {pole.gr[mode], pole.gi[mode]};
    #pragma unroll
    for (int rev = 0; rev < 2; ++rev) {
        const Complex ar = rev ? conj(a) : a, gr = rev ? conj(g) : g;
        Complex first{}, second{};
        for (int t = 0; t < height; ++t) {
            const int y = rev ? height - 1 - t : t;
            const int index = line.offset(y), packed = 8 * (index - mode) + mode;
            first = ar * first + gr * load(input, index, line.plane);
            second = ar * second + gr * load(input, index + 2 * line.plane, line.plane);
            store(output, packed + rev * 2 * modes, modes, first * inverse_gain(gain, line, y, rev));
            store(output, packed + (2 + rev) * 2 * modes, modes,
                  second * inverse_gain(gain, line, y, 2 + rev));
        }
    }
}

template <typename T, bool Direct, bool Backward>
__device__ void scan_tile(const T* input, Pole pole, Gain gain, Weights weights,
                         const T* upstream, const float* direct_upstream, T* output,
                         float* collapsed, float* pole_parts, float* param_parts,
                         int batch, int height, int width, int modes) {
    // Each lane owns one mode for a physical column. Raw recurrent states and
    // the direct epilogue's four adjoints only occupy per-CTA shared memory.
    extern __shared__ Complex scratch[];
    __shared__ float reduction[4];
    const int lane = threadIdx.x, lanes = blockDim.x;
    const int mode = Direct ? lane : blockIdx.y * lanes + lane;
    const Line line = {int(blockIdx.x) / width, int(blockIdx.x) % width,
                       batch * height * width * modes, height, width, modes, mode};
    const bool active = mode < modes;
    if constexpr (!Direct)
        if (!active)
            return;
    const Complex a = active ? Complex{pole.ar[mode], pole.ai[mode]} : Complex{};
    const Complex g = active ? Complex{pole.gr[mode], pole.gi[mode]} : Complex{};
    auto state = [&](int slot, int row) -> Complex& {
        return scratch[(slot * height + row) * lanes + lane];
    };
    // The reference casts each directional adjoint to the scan storage
    // dtype before applying inverse gain. Store that rounded value in SRAM.
    T* adjoints = reinterpret_cast<T*>(scratch + 4 * height * lanes);
    auto adjoint_index = [&](int slot, int row) {
        return (slot * height + row) * 2 * lanes + lane;
    };

    #pragma unroll
    for (int rev = 0; rev < 2; ++rev) {
        const Complex ar = rev ? conj(a) : a, gr = rev ? conj(g) : g;
        Complex first{}, second{};
        for (int t = 0; t < height; ++t) {
            const int y = rev ? height - 1 - t : t;
            if (active) {
                const int offset = line.offset(y);
                first = ar * first + gr * load(input, offset, line.plane);
                second = ar * second + gr * load(input, offset + 2 * line.plane, line.plane);
            }
            state(rev, y) = first;
            state(2 + rev, y) = second;
        }
    }
    if constexpr (Direct) {
        const Readout readout(weights, active ? mode : 0, modes);
        float partial[kParameters]{};
        for (int y = 0; y < height; ++y) {
            Complex states[4]{};
            #pragma unroll
            for (int slot = 0; slot < 4; ++slot)
                if (active)
                    states[slot] = round_state<T>(state(slot, y) * inverse_gain(gain, line, y, slot));
            const Complex q = readout.quadratic(states);
            const float inv = softnorm_scale(q, modes, reduction);
            const int packed = 2 * (line.offset(y) - mode) + mode;
            if constexpr (Backward) {
                const Complex dy = active ? load(direct_upstream, packed, modes) : Complex{};
                const Complex qg = softnorm_backward(q, dy, inv, modes, reduction);
                Complex grad[4];
                readout.backward(states, grad, dy, qg, partial);
                #pragma unroll
                for (int slot = 0; slot < 4; ++slot)
                    if (active)
                        store(adjoints, adjoint_index(slot, y), lanes, grad[slot]);
            } else if (active) {
                store(collapsed, packed, modes, readout.linear(states) + q * inv);
            }
        }
        if constexpr (Backward)
            if (active)
                reduce_parameters(param_parts, partial, mode, modes);
    }
    if constexpr (Backward) {
        if (!active)
            return;
        Complex da{}, dg{};
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            #pragma unroll
            for (int rev = 0; rev < 2; ++rev) {
                Complex carry{}, line_da{}, line_dg{};
                const int slot = 2 * side + rev;
                const Complex ar = rev ? a : conj(a), gr = rev ? g : conj(g);
                for (int t = 0; t < height; ++t) {
                    const int y = rev ? t : height - 1 - t;
                    const int prev = rev ? y + 1 : y - 1;
                    const int index = line.offset(y) + 2 * side * line.plane;
                    Complex grad;
                    if constexpr (Direct)
                        grad = load(adjoints, adjoint_index(slot, y), lanes)
                            * inverse_gain(gain, line, y, slot);
                    else
                        grad = load(upstream, 8 * (line.offset(y) - mode) + slot * 2 * modes + mode,
                                    modes) * inverse_gain(gain, line, y, slot);
                    carry = grad + ar * carry;
                    if (prev >= 0 && prev < height)
                        line_da = line_da + carry * conj(state(slot, prev));
                    line_dg = line_dg + carry * conj(load(input, index, line.plane));
                    const Complex dx = gr * carry;
                    // Save the first direction in scratch to avoid a low-precision round trip.
                    if (rev == 0)
                        state(slot, y) = dx;
                    else
                        store(output, index, line.plane, dx + state(slot - 1, y));
                }
                da = da + (rev ? conj(line_da) : line_da);
                dg = dg + (rev ? conj(line_dg) : line_dg);
            }
        }
        const int pos = blockIdx.x * 4 * modes + mode;
        store(pole_parts, pos, modes, da);
        store(pole_parts, pos + 2 * modes, modes, dg);
    }
}

// Four independent directional scans share a physical column tile. Once the
// four paths meet, each subgroup measures a different output row.
__device__ float worker_mean(float value, float* shared, int modes, int worker) {
    float sum = warp_sum(value);
    if (modes == 32)
        return __shfl_sync(0xffffffff, sum, 0) / 128;
    if (!(threadIdx.x & 31)) shared[threadIdx.x / 32] = sum;
    __syncthreads();
    const int warps = modes / 32;
    float result = 0;
    for (int w = 0; w < warps; ++w) result += shared[worker * warps + w];
    result /= 4 * modes;
    __syncthreads();
    return result;
}

template<class T, bool Backward, bool Coarse, bool Rms>
__device__ void parallel_observable_tile(
    const T* input, Pole pole, Gain gain, Weights weights,
    const T* dy, T* output, T* dx, float* dp, float* dw,
    int batch, int height, int width, int modes, float field_eps
) {
    extern __shared__ Complex scratch[];
    __shared__ float statistics[8];
    const int worker = threadIdx.x / modes, mode = threadIdx.x % modes;
    const int columns = Coarse ? width / 2 : width;
    const int rows = Coarse ? height / 2 : height;
    const int side = worker / 2, rev = worker % 2;
    const int plane = batch * height * width * modes;
    const int col = int(blockIdx.x) % columns;
    const int b = int(blockIdx.x) / columns;
    Line line{b, Coarse ? 2*col+(1-side) : col, plane, height, width, modes, mode};
    const int base = 2 * side * plane;
    auto raw = [&](int slot, int row) -> Complex& {
        return scratch[(slot*height+row)*modes+mode];
    };
    T* gradients = reinterpret_cast<T*>(scratch + 4*height*modes);
    auto grad_index = [&](int slot,int row){return (slot*height+row)*2*modes+mode;};
    const Complex a = {pole.ar[mode],pole.ai[mode]}, g = {pole.gr[mode],pole.gi[mode]};
    const Complex av = rev ? conj(a) : a, gv = rev ? conj(g) : g;
    Complex state{};
    for(int t=0;t<height;++t) {
        int y=rev ? height-1-t : t;
        state = av*state + gv*load(input,line.offset(y)+base,plane);
        raw(worker,y)=state;
    }
    __syncthreads();
    Readout reader(weights,mode,modes);
    float partial[kParameters]{};
    for(int row=worker;row<(Rms ? (rows+3)/4*4 : rows);row+=4) {
        int safe_row=min(row,rows-1);
        const int packed=((b*rows+row)*columns+col)*2*modes+mode;
        Complex z[4];
        #pragma unroll
        for(int slot=0;slot<4;++slot) {
            Line at=line;
            if constexpr(Coarse) at.x=2*col+(1-slot/2);
            const int y=Coarse ? 2*safe_row+1-slot%2 : safe_row;
            z[slot]=round_state<T>(raw(slot,y)*inverse_gain(gain,at,y,slot));
        }
        float power=0;
        #pragma unroll
        for(int slot=0;slot<4;++slot) power+=z[slot].r*z[slot].r+z[slot].i*z[slot].i;
        if constexpr (Rms) power=worker_mean(power,statistics,modes,worker);
        const float inv=power+field_eps>0 ? rsqrtf(power+field_eps) : 0;
        const Complex q=reader.quadratic(z);
        if constexpr(Backward) {
            Complex up=row<rows ? load(dy,packed,modes) : Complex{}, dz[4];
            reader.backward(z,dz,up,up*inv,partial);
            float coupling=up.r*q.r+up.i*q.i;
            if constexpr (Rms) coupling=worker_mean(coupling,statistics,modes,worker);
            const float radial=-coupling*inv*inv*inv;
            #pragma unroll
            for(int slot=0;slot<4;++slot) {
                int y=Coarse ? 2*safe_row+1-slot%2 : safe_row;
                if(row<rows) store(gradients,grad_index(slot,y),modes,dz[slot]+z[slot]*radial);
            }
        } else {
            if(row<rows) store(output,packed,modes,reader.linear(z)+q*inv);
        }
    }
    if constexpr(Backward) {
        const int task=4*blockIdx.x+worker;
        __syncthreads();
        Complex carry{},da{},dg{};
        for(int t=0;t<height;++t) {
            int y=rev ? t : height-1-t;
            int prev=rev ? y+1 : y-1;
            Complex grad=(Coarse && (y&1)==rev) ? Complex{} :
                load(gradients,grad_index(worker,y),modes)*inverse_gain(gain,line,y,worker);
            carry=grad+conj(av)*carry;
            if(prev>=0 && prev<height) da=da+carry*conj(raw(worker,prev));
            dg=dg+carry*conj(load(input,line.offset(y)+base,plane));
            raw(worker,y)=conj(gv)*carry;
        }
        const int pos=task*4*modes+mode;
        store(dp,pos,modes,rev ? conj(da) : da);
        store(dp,pos+2*modes,modes,rev ? conj(dg) : dg);
        __syncthreads();
        for(int y=rev;y<height;y+=2) {
            const int pos=line.offset(y)+base;
            store(dx,pos,plane,raw(2*side,y)+raw(2*side+1,y));
            if constexpr (Coarse) store(dx,pos+(side ? modes : -modes),plane,{});
        }
        // The completed adjoint no longer needs the directional state tile.
        // Reduce the four worker contributions before writing one row per column.
        __syncthreads();
        float* parts = reinterpret_cast<float*>(scratch);
        #pragma unroll
        for (int k = 0; k < kParameters; ++k)
            parts[(worker * kParameters + k) * modes + mode] = partial[k];
        __syncthreads();
        for (int k = worker; k < kParameters; k += 4) {
            float sum = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w)
                sum += parts[(w * kParameters + k) * modes + mode];
            dw[(blockIdx.x * kParameters + k) * modes + mode] = sum;
        }
    }
}

// Reproduce the associative scan's subgroup ordering before storage rounding.
__device__ Complex compose_mul(Complex right, Complex left) {
    return {__fmaf_rn(right.r,left.r,-__fmul_rn(right.i,left.i)),
            __fmaf_rn(right.i,left.r,__fmul_rn(right.r,left.i))};
}
template<int Step, int J, int Span>
__device__ __forceinline__ void merge_positions(Complex (&z)[Span], Complex decay) {
    if constexpr(J>=Step) {
        z[J]=compose_mul(decay,z[J-Step])+z[J];
        merge_positions<Step,J-1>(z,decay);
    }
}
template<int Step, int K, int Span>
__device__ __forceinline__ void scan_positions(Complex (&z)[Span], Complex (&decay)[5]) {
    if constexpr(Step<Span) {
        merge_positions<Step,Span-1>(z,decay[K]);
        scan_positions<Step*2,K+1>(z,decay);
    }
}
template<int Span, class T, class Index>
__device__ __forceinline__ void prefix_strip(const T* input, const LineT<Index>& line, Complex* tile,
        int slot, Index base, int height, int modes, int mode, Complex av, Complex gv, bool reverse) {
    Complex decay[5];
    decay[0]=av;
    #pragma unroll
    for(int k=1; (1<<k)<=Span; ++k)
        decay[k]=compose_mul(decay[k-1],decay[k-1]);
    Complex carry{};
    const int strips=(height+Span-1)/Span;
    for(int group=0; group<strips; ++group) {
        Complex z[Span];
        const int offset=(reverse ? strips-1-group : group)*Span;
        #pragma unroll
        for(int j=0;j<Span;++j) {
            int y=offset+(reverse ? Span-1-j : j);
            Complex v=y<height ? load(input,line.offset(y)+base,line.plane) : Complex{};
            z[j]={__fmaf_rn(gv.r,v.r,-__fmul_rn(gv.i,v.i)),__fmaf_rn(gv.r,v.i,__fmul_rn(gv.i,v.r))};
        }
        scan_positions<1,0>(z,decay);
        const Complex total=z[Span-1];
        #pragma unroll
        for(int j=0;j<Span;++j) {
            Complex power{1,0};
            #pragma unroll
            for(int k=0;(1<<k)<=Span;++k)
                if((j+1)&(1<<k)) power=compose_mul(decay[k],power);
            const int y=offset+(reverse ? Span-1-j : j);
            if(y<height)
                tile[(slot*height+y)*modes+mode]= group ? compose_mul(power,carry)+z[j] : z[j];
        }
        constexpr int k=Span==16 ? 4 : (Span==8 ? 3 : 2);
        Complex p=decay[k];
        carry=group ? Complex{__fmaf_rn(carry.r,p.r,-__fmul_rn(carry.i,p.i)),
                              __fmaf_rn(carry.i,p.r,__fmul_rn(carry.r,p.i))}+total : total;
    }
}
template<class T, bool Backward, bool Coarse, bool Rms, bool External, bool Prepared, class Index>
__device__ __forceinline__ void nambu_observable_tile(
    const T* input, Pole pole, Gain gain, Weights weights,
    const float* nambu, const float* dy, float* output, T* dx, float* dp, float* dw,
    int batch, int height, int width, int modes, float field_eps, Complex* workspace
) {
    extern __shared__ Complex shared_tile[];
    const long long state_bytes = 4ll * height * modes * (8 + (Backward ? 2 * sizeof(T) : 0));
    const long long partial_bytes = Backward ? 16ll * 62 * modes : 0;
    const long long stride = (state_bytes > partial_bytes ? state_bytes : partial_bytes) / sizeof(Complex);
    Complex* scratch = External ? workspace + blockIdx.x * stride : shared_tile;
    __shared__ float statistics[32];
    const int worker = threadIdx.x / modes, mode = threadIdx.x % modes;
    const int columns = Coarse ? width / 2 : width;
    const int rows = Coarse ? height / 2 : height;
    const int workers = modes <= 64 ? 4 : (modes <= 128 ? 2 : 1);
    const Index plane = static_cast<Index>(batch) * height * width * modes;
    const int col = int(blockIdx.x) % columns;
    const int b = int(blockIdx.x) / columns;
    LineT<Index> line{b, col, plane, height, width, modes, mode};
    auto raw = [&](int slot, int row) -> Complex& {
        return scratch[(slot*height+row)*modes+mode];
    };
    T* gradients = reinterpret_cast<T*>(scratch + 4*height*modes);
    auto grad_index = [&](int slot,int row){return (slot*height+row)*2*modes+mode;};
    const Complex a = {pole.ar[mode],pole.ai[mode]}, g = {pole.gr[mode],pole.gi[mode]};
    for(int direction=worker; direction<4; direction+=workers) {
        const int side=direction/2, rev=direction%2;
        line.x=Coarse ? 2*col+1-side : col;
        const Index base=2*side*plane;
    const Complex av = rev ? conj(a) : a, gv = rev ? conj(g) : g;
    if(height>32) prefix_strip<16>(input,line,scratch,direction,base,height,modes,mode,av,gv,rev);
    else if(height>16) prefix_strip<8>(input,line,scratch,direction,base,height,modes,mode,av,gv,rev);
    else prefix_strip<4>(input,line,scratch,direction,base,height,modes,mode,av,gv,rev);
    }
    __syncthreads();
    Readout reader(weights,mode,modes);
    // Keep checkpoint coordinates as inputs. Convert the two linear coefficients
    // once per mode here, before the loop over spatial rows.
    Complex anti_anchor[4];
    #pragma unroll
    for (int d=0; d<4; ++d) {
        const Complex b = load(nambu, d*modes+mode, 4*modes);
        if constexpr (Prepared) {
            const Complex a = reader.anchor[d];
            const float c = nambu[(10+d)*modes+mode];
            const Complex mix = load(nambu, (14+d)*modes+mode, 4*modes);
            const float inverse_det = 1.0f / (c*c - mix.r*mix.r - mix.i*mix.i);
            reader.anchor[d] = (a*c + (mix*b)*-1.0f)*inverse_det;
            anti_anchor[d] = (b*c + (conj(mix)*a)*-1.0f)*inverse_det;
        } else {
            anti_anchor[d] = b;
        }
    }
    float partial[kParameters]{};
    constexpr int extra_count = 22;
    constexpr int parameters = kParameters + extra_count;
    float extra[extra_count]{};
    for(int row=worker;row<(Rms ? (rows+workers-1)/workers*workers : rows);row+=workers) {
        int safe_row=min(row,rows-1);
        const Index packed=((static_cast<Index>(b)*rows+row)*columns+col)*2*modes+mode;
        auto field = [&](int slot) {
            auto at = line;
            if constexpr (Coarse) at.x = 2 * col + 1 - slot / 2;
            const int y = Coarse ? 2 * safe_row + 1 - slot % 2 : safe_row;
            return round_state<T>(raw(slot,y) * inverse_gain(gain,at,y,slot));
        };
        Complex z[4], original[Prepared ? 1 : 4];
        #pragma unroll
        for (int d=0; d<4; ++d) {
            const Complex u = field(d);
            if constexpr (!Prepared) original[d] = u;
            const float c=nambu[(10+d)*modes+mode];
            const float sr=nambu[(14+d)*modes+mode], si=nambu[(18+d)*modes+mode];
            z[d]={(c+sr)*u.r+si*u.i, si*u.r+(c-sr)*u.i};
        }
        Complex linear{};
        if constexpr (!Backward) {
            Complex direct{}, anti{};
            #pragma unroll
            for(int k=0;k<4;++k) {
                const int d=Coarse ? (k%2)*2+k/2 : k;
                const Complex value = Prepared ? z[d] : original[d];
                direct=direct+conj(reader.anchor[d])*value;
                anti=anti+conj(anti_anchor[d])*conj(value);
            }
            linear=direct+anti+load(nambu,8*modes+mode,modes);
        }
        float power=0;
        #pragma unroll
        for(int slot=0;slot<4;++slot) power+=z[slot].r*z[slot].r+z[slot].i*z[slot].i;
        if constexpr (Rms) power=worker_mean(power,statistics,modes,worker);
        const float inv=power+field_eps>0 ? rsqrtf(power+field_eps) : 0;
        const Complex q=reader.quadratic(z);
        if constexpr(Backward) {
            Complex up=row<rows ? load(dy,packed,modes) : Complex{}, dz[4];
            reader.backward(z,dz,Complex{},up*inv,partial);
            float coupling=up.r*q.r+up.i*q.i;
            if constexpr (Rms) coupling=worker_mean(coupling,statistics,modes,worker);
            const float radial=-coupling*inv*inv*inv;
            extra[8]+=up.r;
            extra[9]+=up.i;
            #pragma unroll
            for(int slot=0;slot<4;++slot) {
                const Complex u = Prepared ? field(slot) : original[slot];
                const Complex anti=anti_anchor[slot];
                Complex qd=dz[slot]+z[slot]*radial;
                const Complex da=conj(up)*u, db=conj(up)*conj(u);
                partial[32+slot]+=da.r;
                partial[36+slot]+=da.i;
                extra[slot]+=db.r;
                extra[4+slot]+=db.i;
                extra[10+slot]+=qd.r*u.r+qd.i*u.i;
                extra[14+slot]+=qd.r*u.r-qd.i*u.i;
                extra[18+slot]+=qd.r*u.i+qd.i*u.r;
                const float c=nambu[(10+slot)*modes+mode];
                const float sr=nambu[(14+slot)*modes+mode], si=nambu[(18+slot)*modes+mode];
                // The linear observable is independent of the raw squeeze at
                // fixed checkpoint anchors. Its two coefficient derivatives
                // cancel algebraically, leaving only the quadratic term above.
                if constexpr (Prepared) qd=qd+reader.anchor[slot]*up+conj(anti*up);
                const Complex squeezed_grad={(c+sr)*qd.r+si*qd.i,si*qd.r+(c-sr)*qd.i};
                const Complex field_grad=Prepared ? squeezed_grad : reader.anchor[slot]*up+conj(anti*up)+squeezed_grad;
                int y=Coarse ? 2*safe_row+1-slot%2 : safe_row;
                if(row<rows) store(gradients,grad_index(slot,y),modes,field_grad);
            }
        } else {
            if(row<rows) store(output,packed,modes,linear+q*inv);
        }
    }
    if constexpr(Backward) {
        __syncthreads();
        for(int direction=worker; direction<4; direction+=workers) {
        const int side=direction/2, rev=direction%2;
        line.x=Coarse ? 2*col+1-side : col;
        const Index base=2*side*plane;
        const Complex av=rev ? conj(a) : a, gv=rev ? conj(g) : g;
        const Index task=4*static_cast<Index>(blockIdx.x)+direction;
        Complex carry{},da{},dg{};
        for(int t=0;t<height;++t) {
            int y=rev ? t : height-1-t;
            int prev=rev ? y+1 : y-1;
            Complex grad=(Coarse && (y&1)==rev) ? Complex{} :
                load(gradients,grad_index(direction,y),modes)*inverse_gain(gain,line,y,direction);
            carry=grad+conj(av)*carry;
            if(prev>=0 && prev<height) da=da+carry*conj(raw(direction,prev));
            dg=dg+carry*conj(load(input,line.offset(y)+base,plane));
            raw(direction,y)=conj(gv)*carry;
        }
        const Index pos=task*4*modes+mode;
        store(dp,pos,modes,rev ? conj(da) : da);
        store(dp,pos+2*modes,modes,rev ? conj(dg) : dg);
        }
        __syncthreads();
        for(int direction=worker; direction<4; direction+=workers) {
        const int side=direction/2, rev=direction%2;
        line.x=Coarse ? 2*col+1-side : col;
        const Index base=2*side*plane;
        for(int y=rev;y<height;y+=2) {
            const Index pos=line.offset(y)+base;
            store(dx,pos,plane,raw(2*side,y)+raw(2*side+1,y));
            if constexpr (Coarse) store(dx,pos+(side ? modes : -modes),plane,{});
        }
        }
        // The completed adjoint no longer needs the directional state tile.
        // Reduce the four worker contributions before writing one row per column.
        __syncthreads();
        float* parts = reinterpret_cast<float*>(scratch);
        #pragma unroll
        for (int k = 0; k < kParameters; ++k)
            parts[(worker * parameters + k) * modes + mode] = partial[k];
        #pragma unroll
        for(int k=0;k<extra_count;++k) parts[(worker*parameters+40+k)*modes+mode]=extra[k];
        __syncthreads();
        for (int k = worker; k < parameters; k += workers) {
            float sum = 0;
            #pragma unroll
            for (int w = 0; w < workers; ++w)
                sum += parts[(w * parameters + k) * modes + mode];
            dw[(static_cast<Index>(blockIdx.x) * parameters + k) * modes + mode] = sum;
        }
    }
}


// Each production tile has a fixed pitch and mode count. Inline the column
// recurrence so the compiler can fold indexing and eliminate unused prefix-scan branches.
template<class T, bool Backward, bool Coarse, bool Rms, bool External, bool Prepared>
__device__ __forceinline__ void dispatch_nambu_tile(
    const T* input, Pole pole, Gain gain, Weights weights,
    const float* nambu, const float* dy, float* output, T* dx, float* dp, float* dw,
    int batch, int height, int width, int modes, float field_eps, Complex* workspace
) {
    const long long pixels = static_cast<long long>(batch)*height*width;
    const bool compact = 4*pixels*modes <= 2147483647LL && static_cast<long long>(batch)*width*62*modes <= 2147483647LL;
#ifdef NAMBU_TILE_HEIGHT
    height = NAMBU_TILE_HEIGHT;
    width = NAMBU_TILE_WIDTH;
    modes = NAMBU_TILE_MODES;
#endif
    if (compact) {
        return nambu_observable_tile<T, Backward, Coarse, Rms, External, Prepared, int>(
            input, pole, gain, weights, nambu, dy, output, dx, dp, dw,
            batch, height, width, modes, field_eps, workspace);
    }
    nambu_observable_tile<T, Backward, Coarse, Rms, External, Prepared, long long>(
        input, pole, gain, weights, nambu, dy, output, dx, dp, dw,
        batch, height, width, modes, field_eps, workspace);
}

}  // namespace

extern "C" __global__ void observable_forward(
    const float* input, const float* ar, const float* ai, const float* ore, const float* oim,
    int pixels, int modes, float* output
) {
    collapse<false>(input, {ar, ai, ore, oim}, nullptr, output, nullptr, pixels, modes);
}

extern "C" __global__ void observable_backward(
    const float* input, const float* ar, const float* ai, const float* ore, const float* oim,
    int pixels, int modes, const float* dy, float* dx, float* partials
) {
    collapse<true>(input, {ar, ai, ore, oim}, dy, dx, partials, pixels, modes);
}

#define DEFINE_SCAN(T, tag) \
extern "C" __global__ void grid_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, T* output \
) { grid_forward(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, output, b, h, w, m); } \
extern "C" __global__ void grid_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, const T* dy, T* output, float* poles \
) { scan_tile<T, false, true>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, {}, dy, \
                              nullptr, output, nullptr, poles, nullptr, b, h, w, m); } \
extern "C" __global__ void direct_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, const float* wr, const float* wi, \
    const float* ore, const float* oim, float* output \
) { scan_tile<T, true, false>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                               {wr, wi, ore, oim}, nullptr, nullptr, nullptr, output, \
                               nullptr, nullptr, b, h, w, m); } \
extern "C" __global__ void direct_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* dy, T* output, float* poles, float* partials \
) { scan_tile<T, true, true>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                              {wr, wi, ore, oim}, nullptr, dy, output, nullptr, \
                              poles, partials, b, h, w, m); }

DEFINE_SCAN(float, fp32)
DEFINE_SCAN(__nv_bfloat16, bf16)
DEFINE_SCAN(__half, fp16)

#define DEFINE_PARALLEL_SCAN(T, tag, label, Coarse, Rms) \
extern "C" __global__ void label##_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, T* output \
) { parallel_observable_tile<T, false, Coarse, Rms>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                               {wr, wi, ore, oim}, nullptr, output, nullptr, \
                               nullptr, nullptr, b, h, w, m, field_eps); } \
extern "C" __global__ void label##_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, const T* dy, T* output, float* poles, float* partials \
) { parallel_observable_tile<T, true, Coarse, Rms>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                              {wr, wi, ore, oim}, dy, nullptr, output, \
                              poles, partials, b, h, w, m, field_eps); }


DEFINE_PARALLEL_SCAN(__nv_bfloat16, bf16, wide_rayleigh, false, false)
DEFINE_PARALLEL_SCAN(__nv_bfloat16, bf16, wide_coarse_rayleigh, true, false)
DEFINE_PARALLEL_SCAN(__nv_bfloat16, bf16, wide_rms, false, true)
DEFINE_PARALLEL_SCAN(__nv_bfloat16, bf16, wide_coarse_rms, true, true)

#define DEFINE_NAMBU_SCAN(T, tag, label, Coarse, Rms, External, Prepared) \
extern "C" __global__ void label##_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* nambu, float* output, Complex* workspace \
) { dispatch_nambu_tile<T, false, Coarse, Rms, External, Prepared>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                               {wr, wi, ore, oim}, nambu, nullptr, output, nullptr, \
                               nullptr, nullptr, b, h, w, m, field_eps, workspace); } \
extern "C" __global__ void label##_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* nambu, const float* dy, T* output, float* poles, float* partials, Complex* workspace \
) { dispatch_nambu_tile<T, true, Coarse, Rms, External, Prepared>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                              {wr, wi, ore, oim}, nambu, dy, nullptr, output, \
                              poles, partials, b, h, w, m, field_eps, workspace); }


DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, wide_nambu, false, true, false, false)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, wide_squeezed_nambu, false, true, false, true)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, wide_coarse_nambu, true, true, false, false)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, wide_squeezed_coarse_nambu, true, true, false, true)
DEFINE_NAMBU_SCAN(float, fp32, wide_nambu, false, true, false, false)
DEFINE_NAMBU_SCAN(float, fp32, wide_squeezed_nambu, false, true, false, true)
DEFINE_NAMBU_SCAN(float, fp32, wide_coarse_nambu, true, true, false, false)
DEFINE_NAMBU_SCAN(float, fp32, wide_squeezed_coarse_nambu, true, true, false, true)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, workspace_nambu, false, true, true, false)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, workspace_squeezed_nambu, false, true, true, true)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, workspace_coarse_nambu, true, true, true, false)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, workspace_squeezed_coarse_nambu, true, true, true, true)
DEFINE_NAMBU_SCAN(float, fp32, workspace_nambu, false, true, true, false)
DEFINE_NAMBU_SCAN(float, fp32, workspace_squeezed_nambu, false, true, true, true)
DEFINE_NAMBU_SCAN(float, fp32, workspace_coarse_nambu, true, true, true, false)
DEFINE_NAMBU_SCAN(float, fp32, workspace_squeezed_coarse_nambu, true, true, true, true)
