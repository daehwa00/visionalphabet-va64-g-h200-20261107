// One directional subgroup per quadrant. The adjoint replays a diagonal tile.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {

struct alignas(16) Four {
    float a, b, r, i;
    __device__ Four operator+(Four y) const { return {a+y.a,b+y.b,r+y.r,i+y.i}; }
    __device__ Four operator-(Four y) const { return {a-y.a,b-y.b,r-y.r,i-y.i}; }
    __device__ Four operator*(float s) const { return {a*s,b*s,r*s,i*s}; }
    __device__ Four conj() const { return {a,b,r,-i}; }
    __device__ float dot(Four y) const { return a*y.a+b*y.b+r*y.r+i*y.i; }
    __device__ Four times(Four y) const {
        return {a*y.a,b*y.b,r*y.r-i*y.i,r*y.i+i*y.r};
    }
};

struct Site {
    Four source, spin, query;
};

struct Coeff {
    Four x, y, w;
};

struct Args {
    const Site* input;
    const Coeff* poles;
    const Four* controls;
    void* output;
    const void* upstream;
    Site* grad_input;
    Coeff* grad_poles;
    Four* grad_controls;
    int batch, heads;
};

template<int Width, bool Reverse>
__device__ Four neighbor(Four v) {
    constexpr unsigned mask = 0xffffffff;
    if constexpr (Reverse) {
        return {__shfl_down_sync(mask,v.a,1,Width),__shfl_down_sync(mask,v.b,1,Width),
                __shfl_down_sync(mask,v.r,1,Width),__shfl_down_sync(mask,v.i,1,Width)};
    } else {
        return {__shfl_up_sync(mask,v.a,1,Width),__shfl_up_sync(mask,v.b,1,Width),
                __shfl_up_sync(mask,v.r,1,Width),__shfl_up_sync(mask,v.i,1,Width)};
    }
}

__device__ void add_atomic(Four& dest, Four v) {
    atomicAdd(&dest.a,v.a);
    atomicAdd(&dest.b,v.b);
    atomicAdd(&dest.r,v.r);
    atomicAdd(&dest.i,v.i);
}

template<int Width>
__device__ Four row_sum(Four v) {
    for (int shift = Width / 2; shift != 0; shift /= 2) {
        constexpr unsigned mask = 0xffffffff;
        v = v + Four{__shfl_down_sync(mask,v.a,shift,Width),__shfl_down_sync(mask,v.b,shift,Width),
                     __shfl_down_sync(mask,v.r,shift,Width),__shfl_down_sync(mask,v.i,shift,Width)};
    }
    return v;
}

struct Local {
    Four memory, write, bloch;
    float overlap, inverse_bloch, inverse_state;
};

__device__ Local prepare(Four p, Site input, Four c) {
    const Four bloch{2*p.r,-2*p.i,p.a-p.b,0};
    const float inv_bloch = rsqrtf(bloch.dot(bloch) + 1e-12f);
    const float inv_state = rsqrtf(p.dot(p) + p.r*p.r + p.i*p.i + 1e-12f);
    const Four unit = bloch * inv_bloch;
    const float overlap = input.query.dot(unit);
    const Four mem = p * inv_state;
    return {mem, input.source * (1+c.a*overlap) + mem * (c.b*c.r*overlap),
            unit, overlap, inv_bloch, inv_state};
}

__device__ int pixel_index(int image, int row, int col, int q, int n) {
    return (image*n + (q&2 ? n-1-row : row))*n + (q&1 ? n-1-col : col);
}

__device__ int obs_index(int lane, int pixel, int q, int head, int pixels, int heads) {
    const int path = q == 1 || q == 2 ? 3-q : q;
    return ((lane*pixels+pixel)*4+path)*2*heads+head;
}

template<bool BF16>
__device__ void write_coord(void* ptr, int index, float value) {
    if constexpr (BF16)
        static_cast<__nv_bfloat16*>(ptr)[index] = __float2bfloat16(value);
    else
        static_cast<float*>(ptr)[index] = value;
}

template<bool BF16>
__device__ float read_coord(const void* ptr, int index) {
    if constexpr (BF16)
        return __bfloat162float(static_cast<const __nv_bfloat16*>(ptr)[index]);
    else
        return static_cast<const float*>(ptr)[index];
}

template<bool BF16>
__device__ void observe(const Args& a, int at, int pixels, Four state, Site input) {
    const auto m = state*2 - input.source;
    const auto [xr, xi, yr, yi] = input.spin;
    const int stride = pixels*8*a.heads;
    write_coord<BF16>(a.output, at, (state.a+state.b)*.5f);
    write_coord<BF16>(a.output, at+a.heads, 0);
    write_coord<BF16>(a.output, at+stride, m.a*xr+m.r*yr-m.i*yi);
    write_coord<BF16>(a.output, at+stride+a.heads, m.a*xi+m.r*yi+m.i*yr);
    write_coord<BF16>(a.output, at+2*stride, m.r*xr+m.i*xi+m.b*yr);
    write_coord<BF16>(a.output, at+2*stride+a.heads, m.r*xi-m.i*xr+m.b*yi);
    write_coord<BF16>(a.output, at+3*stride, (state.a-state.b)*.5f);
    write_coord<BF16>(a.output, at+3*stride+a.heads, 0);
}

template<bool BF16>
__device__ Four observation_adjoint(const Args& a, int at, int pixels, Four state, Site input,
                                   Four& du, Four& dspin) {
    const auto m = state*2 - input.source;
    const int stride = pixels*8*a.heads;
    const float dt = read_coord<BF16>(a.upstream, at) * .5f, dz = read_coord<BF16>(a.upstream, at+3*stride) * .5f;
    const float gr = read_coord<BF16>(a.upstream, at+stride), gi = read_coord<BF16>(a.upstream, at+stride+a.heads);
    const float hr = read_coord<BF16>(a.upstream, at+2*stride), hi = read_coord<BF16>(a.upstream, at+2*stride+a.heads);
    const auto [xr, xi, yr, yi] = input.spin;
    Four dm{gr*xr+gi*xi, hr*yr+hi*yi, gr*yr+gi*yi+hr*xr+hi*xi,
            -gr*yi+gi*yr+hr*xi-hi*xr};
    du = dm*(-1);
    dspin = {m.a*gr+m.r*hr-m.i*hi, m.a*gi+m.r*hi+m.i*hr,
             m.r*gr+m.i*gi+m.b*hr, m.r*gi-m.i*gr+m.b*hi};
    return dm * 2 + Four{dt+dz,dt-dz,0,0};
}

template<int N, bool Backward, bool BF16>
__global__ void hermitian_scan(Args a) {
    constexpr int Width = N == 7 ? 8 : 16;
    constexpr int Groups = 32 / Width;
    const int groups = (a.heads + Groups - 1) / Groups;
    const int group = threadIdx.x / Width;
    const int head = (blockIdx.x % groups) * Groups + group;
    const int q = blockIdx.x / groups % 4, image = blockIdx.x / (groups * 4);
    const int row = threadIdx.x % Width;
    const int coeff = 4*head+q;
    const int pixels = a.batch*N*N;
    const bool valid_head = head < a.heads;
    const auto [ax,ay,w] = valid_head ? a.poles[coeff] : Coeff{};
    const auto c = valid_head ? a.controls[head] : Four{};
    const auto xy = ax.times(ay);
    extern __shared__ Four tiles[];
    Four* tile = tiles+group*N*N;
    Four prev{}, older{};
    for (int k = 0; k < 2*N-1; ++k) {
        const int col = k-row;
        const Four top = neighbor<Width, false>(prev), corner = neighbor<Width, false>(older);
        Four state{};
        if (valid_head && row < N && col >= 0 && col < N) {
            const auto p = ax.times(prev) + ay.times(row > 0 ? top : Four{})
                - xy.times(row > 0 && col > 0 ? corner : Four{});
            const int pixel = pixel_index(image,row,col,q,N);
            const auto input = a.input[pixel*a.heads+head];
            state = p+w.times(prepare(p,input,c).write);
            if constexpr (Backward)
                tile[(k < N ? k : k-N)*N+row] = state;
            else
                observe<BF16>(a,obs_index(0,pixel,q,head,pixels,a.heads),pixels,state,input);
        }
        older=prev;
        prev=state;
    }
    if constexpr (Backward) {
        __syncwarp();
        Four gx{}, gy{}, gw{}, gc{};
        prev={};
        older={};
        for (int k = 2*N-2; k >= 0; --k) {
            const int col = k-row;
            const auto below = neighbor<Width, true>(prev), corner_down = neighbor<Width, true>(older);
            Four dp{};
            if (valid_head && row < N && col >= 0 && col < N) {
                const int at = (k < N ? k : k-N)*N+row;
                const int prev_at = (k <= N ? k-1 : k-1-N)*N+row;
                const int older_at = (k <= N+1 ? k-2 : k-2-N)*N+row;
                const auto left = col > 0 ? tile[prev_at] : Four{};
                const auto top = row > 0 ? tile[prev_at-1] : Four{};
                const auto corner = row > 0 && col > 0 ? tile[older_at-1] : Four{};
                const auto p = ax.times(left)+ay.times(top)-xy.times(corner);
                const int pixel = pixel_index(image,row,col,q,N);
                const int index = pixel*a.heads+head;
                const auto input = a.input[index];
                const auto f = prepare(p,input,c);
                Four du, ds;
                const auto g = observation_adjoint<BF16>(a,obs_index(0,pixel,q,head,pixels,a.heads),
                    pixels,tile[at],input,du,ds) + ax.conj().times(prev)
                    + ay.conj().times(row+1 < N ? below : Four{})
                    - xy.conj().times(row+1 < N && col+1 < N ? corner_down : Four{});
                const auto dj = w.conj().times(g);
                const auto dm = dj*(c.b*c.r*f.overlap);
                const float dc = dj.dot(input.source)*c.a+dj.dot(f.memory)*(c.b*c.r);
                const Four db = (input.query-f.bloch*input.query.dot(f.bloch))*(dc*f.inverse_bloch);
                const auto m = f.memory;
                const Four frobenius{m.a,m.b,2*m.r,2*m.i};
                dp = g + (dm-frobenius*dm.dot(m))*f.inverse_state
                    + Four{db.r,-db.r,2*db.a,-2*db.b};
                du = du+dj*(1+c.a*f.overlap);
                add_atomic(a.grad_input[index].source,du);
                add_atomic(a.grad_input[index].spin,ds);
                add_atomic(a.grad_input[index].query,f.bloch*dc);
                gx = gx + (left-ay.times(corner)).conj().times(dp);
                gy = gy + (top-ax.times(corner)).conj().times(dp);
                gw = gw + f.write.conj().times(g);
                gc = gc + Four{dj.dot(input.source)*f.overlap,dj.dot(m)*f.overlap*c.r,
                               dj.dot(m)*f.overlap*c.b,0};
            }
            older=prev;
            prev=dp;
        }
        gx=row_sum<Width>(gx);
        gy=row_sum<Width>(gy);
        gw=row_sum<Width>(gw);
        gc=row_sum<Width>(gc);
        if (valid_head && row == 0) {
            a.grad_poles[image*4*a.heads+coeff] = {gx,gy,gw};
            a.grad_controls[image*4*a.heads+coeff] = gc;
        }
    }
}

template<int N, bool BF16>
void launch(const Args& a, cudaStream_t stream) {
    constexpr int Groups = N == 7 ? 4 : 2;
    const int blocks = a.batch * 4 * ((a.heads + Groups - 1) / Groups);
    if (a.upstream)
        hermitian_scan<N,true,BF16><<<blocks,32,Groups*N*N*sizeof(Four),stream>>>(a);
    else
        hermitian_scan<N,false,BF16><<<blocks,32,0,stream>>>(a);
}
}  // namespace

extern "C" int alphabet_v83(const void* input, const void* poles, const void* controls,
                            void* output, const void* upstream, void* grad_input,
                            void* grad_poles, void* grad_controls,
                            int batch, int n, int heads, int bf16, cudaStream_t stream) {
    const Args args{static_cast<const Site*>(input),static_cast<const Coeff*>(poles),
                    static_cast<const Four*>(controls),output,upstream,static_cast<Site*>(grad_input),
                    static_cast<Coeff*>(grad_poles),static_cast<Four*>(grad_controls),batch,heads};
    if (n == 14) {
        if (bf16) launch<14,true>(args,stream);
        else launch<14,false>(args,stream);
    } else if (n == 7) {
        if (bf16) launch<7,true>(args,stream);
        else launch<7,false>(args,stream);
    }
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}
