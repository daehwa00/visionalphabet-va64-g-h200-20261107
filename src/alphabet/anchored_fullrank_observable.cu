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

template <typename T>
__device__ Complex load(const T* data, int index, int stride) {
    return {float(data[index]), float(data[index + stride])};
}

template <typename T>
__device__ void store(T* data, int index, int stride, Complex value) {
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

    template<class Partials>
    __device__ void backward(const Complex (&psi)[4], Complex (&grad)[4],
                             Complex g, Complex qg, Partials& partial) const {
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

struct Line {
    int b, x, plane, height, width, modes, mode;
    __device__ int offset(int row) const { return ((b * height + row) * width + x) * modes + mode; }
};

__device__ float inverse_gain(Gain gain, Line line, int row, int slot) {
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
    float result = (shared[worker * 2] + shared[worker * 2 + 1]) / 256;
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
template<int Span, class T>
__device__ __forceinline__ void prefix_strip(const T* input, const Line& line, Complex* tile,
        int slot, int base, int height, int modes, int mode, Complex av, Complex gv, bool reverse) {
    Complex decay[5];
    decay[0]=av;
    #pragma unroll
    for(int k=1; (1<<k)<=Span; ++k)
        decay[k]=compose_mul(decay[k-1],decay[k-1]);
    Complex carry{};
    #pragma unroll 1
    for(int group=0; group<4; ++group) {
        Complex z[Span];
        const int offset=(reverse ? 3-group : group)*Span;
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
template<class T, bool Backward, bool Coarse, bool Rms>
__device__ __forceinline__ void nambu_observable_tile(
    const T* input, Pole pole, Gain gain, Weights weights,
    const float* nambu, const float* dy, float* output, T* dx, float* dp, float* dw,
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
    if(height>32) prefix_strip<16>(input,line,scratch,worker,base,height,modes,mode,av,gv,rev);
    else if(height>16) prefix_strip<8>(input,line,scratch,worker,base,height,modes,mode,av,gv,rev);
    else prefix_strip<4>(input,line,scratch,worker,base,height,modes,mode,av,gv,rev);
    __syncthreads();
    Readout reader(weights,mode,modes);
    float partial[kParameters]{};
    float extra[22]{};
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
        Complex pre[4], linear{};
        #pragma unroll
        for (int d=0; d<4; ++d) {
            pre[d]=z[d];
            const Complex anti={nambu[d*modes+mode],nambu[(4+d)*modes+mode]};
            linear=linear+conj(anti)*conj(pre[d]);
            const float c=nambu[(10+d)*modes+mode];
            const float sr=nambu[(14+d)*modes+mode], si=nambu[(18+d)*modes+mode];
            z[d]={(c+sr)*pre[d].r+si*pre[d].i, si*pre[d].r+(c-sr)*pre[d].i};
        }
        if constexpr(Coarse) {
            Complex a{}, b{};
            #pragma unroll
            for(int k=0;k<4;++k) {
                const int d=(k%2)*2+k/2;
                a=a+conj(reader.anchor[d])*pre[d];
                b=b+conj(load(nambu,d*modes+mode,4*modes))*conj(pre[d]);
            }
            linear=a+b+load(nambu,8*modes+mode,modes);
        } else {
            linear=reader.linear(pre)+linear+load(nambu,8*modes+mode,modes);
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
                const Complex u=pre[slot], qd=dz[slot]+z[slot]*radial;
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
                const Complex anti=load(nambu,slot*modes+mode,4*modes);
                const Complex squeezed_grad={(c+sr)*qd.r+si*qd.i,si*qd.r+(c-sr)*qd.i};
                const Complex field_grad=reader.anchor[slot]*up+conj(anti*up)+squeezed_grad;
                int y=Coarse ? 2*safe_row+1-slot%2 : safe_row;
                if(row<rows) store(gradients,grad_index(slot,y),modes,field_grad);
            }
        } else {
            if(row<rows) store(output,packed,modes,linear+q*inv);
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
            parts[(worker * 62 + k) * modes + mode] = partial[k];
        #pragma unroll
        for(int k=0;k<22;++k) parts[(worker*62+40+k)*modes+mode]=extra[k];
        __syncthreads();
        for (int k = worker; k < 62; k += 4) {
            float sum = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w)
                sum += parts[(w * 62 + k) * modes + mode];
            dw[(blockIdx.x * 62 + k) * modes + mode] = sum;
        }
    }
}


struct PartialView {
    float* ptr;
    int stride;
    __device__ float& operator[](int k) { return ptr[k*stride]; }
};
template<class T, bool Backward, bool Coarse, bool Rms, int Phase = 0>
__device__ __forceinline__ void saved_nambu_tile(
    const T* input, Pole pole, Gain gain, Weights weights,
    const float* nambu, const float* dy, float* output, T* dx, float* dp, float* dw,
    int batch, int height, int width, int modes, float field_eps, T* saved = nullptr, T* field = nullptr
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
    auto entry = [&](T* array, int slot, int row) {
        return array + ((static_cast<long long>(blockIdx.x)*4+slot)*height+row)*2*modes;
    };
    const Complex a = {pole.ar[mode],pole.ai[mode]}, g = {pole.gr[mode],pole.gi[mode]};
    const Complex av = rev ? conj(a) : a, gv = rev ? conj(g) : g;
    if constexpr(Phase < 2) {
    if(height>32) prefix_strip<16>(input,line,scratch,worker,base,height,modes,mode,av,gv,rev);
    else if(height>16) prefix_strip<8>(input,line,scratch,worker,base,height,modes,mode,av,gv,rev);
    else prefix_strip<4>(input,line,scratch,worker,base,height,modes,mode,av,gv,rev);
    __syncthreads();
    if constexpr (Phase == 1) {
        for (int y=0;y<height;++y)
            store(entry(saved,worker,y), mode, modes,
                  raw(worker,y)*inverse_gain(gain,line,y,worker));
    }
    }
    if constexpr (Phase != 3) {
    Readout reader(weights,mode,modes);
    float registers[Phase==2 ? 1 : kParameters]{}, tail[Phase==2 ? 1 : 22]{};
    float* sh = reinterpret_cast<float*>(scratch);
    PartialView partial{Phase==2 ? sh+(worker*62)*modes+mode : registers,Phase==2 ? modes : 1};
    PartialView extra{Phase==2 ? sh+(worker*62+40)*modes+mode : tail,Phase==2 ? modes : 1};
    if constexpr (Phase==2)
        for(int k=0;k<62;++k) sh[(worker*62+k)*modes+mode]=0;
    Complex lin_x[4], lin_y[4];
    if constexpr (!Backward) {
        #pragma unroll
        for (int d=0; d<4; ++d) {
            Complex pa=conj(reader.anchor[d]);
            Complex pb=conj(load(nambu,d*modes+mode,4*modes));
            Complex lx=pa+pb, ly=(pa+pb*(-1.f))*Complex{0,1};
            float c=nambu[(10+d)*modes+mode], sr=nambu[(14+d)*modes+mode];
            float si=nambu[(18+d)*modes+mode];
            float invdet=1.f/((c+sr)*(c-sr)-si*si);
            lin_x[d]=(lx*(c-sr)+ly*(-si))*invdet;
            lin_y[d]=(ly*(c+sr)+lx*(-si))*invdet;
        }
    }
    for(int row=worker;row<(Rms ? (rows+3)/4*4 : rows);row+=4) {
        int safe_row=min(row,rows-1);
        const int packed=((b*rows+row)*columns+col)*2*modes+mode;
        Complex z[4];
        #pragma unroll
        for(int slot=0;slot<4;++slot) {
            Line at=line;
            if constexpr(Coarse) at.x=2*col+(1-slot/2);
            const int y=Coarse ? 2*safe_row+1-slot%2 : safe_row;
            if constexpr (Phase==2) z[slot]=load(entry(saved,slot,y), mode, modes);
            else z[slot]=round_state<T>(raw(slot,y)*inverse_gain(gain,at,y,slot));
        }
        Complex linear=load(nambu,8*modes+mode,modes);
        #pragma unroll
        for (int d=0; d<4; ++d) {
            Complex u=z[d];
            const float c=nambu[(10+d)*modes+mode];
            const float sr=nambu[(14+d)*modes+mode], si=nambu[(18+d)*modes+mode];
            z[d]={(c+sr)*u.r+si*u.i, si*u.r+(c-sr)*u.i};
            if constexpr(!Backward) linear=linear+lin_x[d]*z[d].r+lin_y[d]*z[d].i;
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
                const int y=Coarse ? 2*safe_row+1-slot%2 : safe_row;
                const Complex u=load(entry(saved,slot,y),mode,modes), qd=dz[slot]+z[slot]*radial;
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
                const Complex anti=load(nambu,slot*modes+mode,4*modes);
                const Complex squeezed_grad={(c+sr)*qd.r+si*qd.i,si*qd.r+(c-sr)*qd.i};
                const Complex field_grad=reader.anchor[slot]*up+conj(anti*up)+squeezed_grad;
                if(row<rows) {
                    if constexpr (Phase==2) store(entry(field,slot,y),mode,modes,field_grad);
                    else store(gradients,grad_index(slot,y),modes,field_grad);
                }
            }
        } else {
            if(row<rows) store(output,packed,modes,linear+q*inv);
        }
    }
    if constexpr(Phase==2) {
        // The completed adjoint no longer needs the directional state tile.
        // Reduce the four worker contributions before writing one row per column.
        __syncthreads();
        float* parts = reinterpret_cast<float*>(scratch);
        if constexpr (Phase!=2) {
        #pragma unroll
        for (int k = 0; k < kParameters; ++k)
            parts[(worker * 62 + k) * modes + mode] = partial[k];
        #pragma unroll
        for(int k=0;k<22;++k) parts[(worker*62+40+k)*modes+mode]=extra[k];
        }
        __syncthreads();
        for (int k = worker; k < 62; k += 4) {
            float sum = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w)
                sum += parts[(w * 62 + k) * modes + mode];
            dw[(blockIdx.x * 62 + k) * modes + mode] = sum;
        }
    }
    }
    if constexpr(Backward && Phase!=2) {
        const int task=4*blockIdx.x+worker;
        __syncthreads();
        Complex carry{},da{},dg{};
        for(int t=0;t<height;++t) {
            int y=rev ? t : height-1-t;
            int prev=rev ? y+1 : y-1;
            Complex grad=(Coarse && (y&1)==rev) ? Complex{} :
                (Phase==3 ? load(entry(field,worker,y),mode,modes) : load(gradients,grad_index(worker,y),modes))*inverse_gain(gain,line,y,worker);
            carry=grad+conj(av)*carry;
            if(prev>=0 && prev<height) {
                Complex v;
                if constexpr(Phase==3) {
                    float factor = inverse_gain(gain,line,prev,worker);
                    Complex normalized = load(entry(saved,worker,prev),mode,modes);
                    v = {normalized.r/factor,normalized.i/factor};
                } else v = raw(worker,prev);
                da=da+carry*conj(v);
            }
            dg=dg+carry*conj(load(input,line.offset(y)+base,plane));
            const int split=(height+1)/2;
            const Complex contribution=conj(gv)*carry;
            if(t<split) scratch[(worker*split+t)*modes+mode]=contribution;
            if(t+1==split) __syncthreads();
            if(t>=split || (2*t+1==height && !rev)) {
                const Complex other=scratch[((worker^1)*split+height-1-t)*modes+mode];
                const int pos=line.offset(y)+base;
                store(dx,pos,plane,rev ? other+contribution : contribution+other);
                if constexpr (Coarse) store(dx,pos+(side ? modes : -modes),plane,{});
            }
        }
        const int pos=task*4*modes+mode;
        store(dp,pos,modes,rev ? conj(da) : da);
        store(dp,pos+2*modes,modes,rev ? conj(dg) : dg);

    }
}
// Each production tile has a fixed pitch and mode count. Inline the column
// recurrence so the compiler can fold indexing and eliminate unused prefix-scan branches.
template<class T, bool Backward, bool Coarse, bool Rms>
__device__ __forceinline__ void dispatch_nambu_tile(
    const T* input, Pole pole, Gain gain, Weights weights,
    const float* nambu, const float* dy, float* output, T* dx, float* dp, float* dw,
    int batch, int height, int width, int modes, float field_eps
) {
    if constexpr (sizeof(T) == 2) {
        auto run = [&](int side, int channels) {
            nambu_observable_tile<T, Backward, Coarse, Rms>(
                input, pole, gain, weights, nambu, dy, output, dx, dp, dw,
                batch, side, side, channels, field_eps);
        };
        if (height == width) {
            if (height == 56 && modes == 32) return run(56, 32);
            if (height == 28 && modes == 64) return run(28, 64);
            if (Coarse && height == 14 && modes == 64) return run(14, 64);
        }
    }
    nambu_observable_tile<T, Backward, Coarse, Rms>(
        input, pole, gain, weights, nambu, dy, output, dx, dp, dw,
        batch, height, width, modes, field_eps);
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

#define DEFINE_NAMBU_SCAN(T, tag, label, Coarse, Rms) \
extern "C" __global__ void label##_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* nambu, float* output \
) { dispatch_nambu_tile<T, false, Coarse, Rms>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                               {wr, wi, ore, oim}, nambu, nullptr, output, nullptr, \
                               nullptr, nullptr, b, h, w, m, field_eps); } \
extern "C" __global__ void label##_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* nambu, const float* dy, T* output, float* poles, float* partials \
) { dispatch_nambu_tile<T, true, Coarse, Rms>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                              {wr, wi, ore, oim}, nambu, dy, nullptr, output, \
                              poles, partials, b, h, w, m, field_eps); }


DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, wide_nambu, false, true)
DEFINE_NAMBU_SCAN(__nv_bfloat16, bf16, wide_coarse_nambu, true, true)
DEFINE_NAMBU_SCAN(float, fp32, wide_nambu, false, true)
DEFINE_NAMBU_SCAN(float, fp32, wide_coarse_nambu, true, true)

#define DEFINE_SAVED_FORWARD(T, tag, label, Coarse, Rms) \
extern "C" __global__ void label##_forward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* nambu, float* output, T* saved \
) { saved_nambu_tile<T, false, Coarse, Rms, 1>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                               {wr, wi, ore, oim}, nambu, nullptr, output, nullptr, \
                               nullptr, nullptr, b, h, w, m, field_eps, saved); }
#define DEFINE_SAVED_PHASE(T, tag, label, Coarse, Rms, Phase) \
extern "C" __global__ void label##_backward_##tag( \
    const T* s, const float* ar, const float* ai, const float* gr, const float* gi, \
    const float* vx, const float* vy, const float* global, float eps, int kind, \
    int b, int h, int w, int m, float field_eps, const float* wr, const float* wi, \
    const float* ore, const float* oim, const float* nambu, const float* dy, T* output, float* poles, float* partials, T* saved, T* field \
) { saved_nambu_tile<T, true, Coarse, Rms, Phase>(s, {ar, ai, gr, gi}, {vx, vy, global, eps, kind}, \
                              {wr, wi, ore, oim}, nambu, dy, nullptr, output, \
                              poles, partials, b, h, w, m, field_eps, saved, field); }

DEFINE_SAVED_FORWARD(__nv_bfloat16, bf16, saved_nambu, false, true)
DEFINE_SAVED_PHASE(__nv_bfloat16, bf16, saved_readout, false, true, 2)
DEFINE_SAVED_PHASE(__nv_bfloat16, bf16, saved_scan, false, true, 3)
DEFINE_SAVED_FORWARD(__nv_bfloat16, bf16, saved_coarse_nambu, true, true)
DEFINE_SAVED_PHASE(__nv_bfloat16, bf16, saved_coarse_readout, true, true, 2)
DEFINE_SAVED_PHASE(__nv_bfloat16, bf16, saved_coarse_scan, true, true, 3)
DEFINE_SAVED_FORWARD(float, fp32, saved_nambu, false, true)
DEFINE_SAVED_PHASE(float, fp32, saved_readout, false, true, 2)
DEFINE_SAVED_PHASE(float, fp32, saved_scan, false, true, 3)
DEFINE_SAVED_FORWARD(float, fp32, saved_coarse_nambu, true, true)
DEFINE_SAVED_PHASE(float, fp32, saved_coarse_readout, true, true, 2)
DEFINE_SAVED_PHASE(float, fp32, saved_coarse_scan, true, true, 3)
