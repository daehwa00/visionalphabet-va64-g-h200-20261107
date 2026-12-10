#include <cuda_bf16.h>

namespace {
#if __CUDA_ARCH__ >= 900
using ElementOffset = long long;
#define WIDE_ELEMENT(value) static_cast<long long>(value)
#else
using ElementOffset = int;
#define WIDE_ELEMENT(value) (value)
#endif

constexpr int directions = 4, lanes = 32, tile = 16;

template<class R> struct C { R re, im; };
template<class R> __device__ __forceinline__ C<R> operator+(C<R> a,C<R> b) {
    return {a.re+b.re,a.im+b.im};
}
template<class R> __device__ __forceinline__ C<R> operator*(C<R> a,C<R> b) {
    return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re};
}
template<class R> __device__ __forceinline__ C<R> operator*(C<R> a,R b) {
    return {a.re*b,a.im*b};
}
template<class R> __device__ __forceinline__ C<R> conj(C<R> a) { return {a.re,-a.im}; }
template<class R> __device__ __forceinline__ R dot(C<R> a,C<R> b) {
    return a.re*b.re+a.im*b.im;
}

template<int M> struct Grid {
    static constexpr bool late = M == 128;
    static constexpr int per_cta = late ? 1 : 128 / M;
    static constexpr int base = late ? 8 : 0;
    static constexpr int anchor = base, anti = base+8, vacuum = base+16;
    static constexpr int obs = base+18, squeeze = base+50, count = base+62;
    int mode, slot, pole, channel, output_mode;
    __device__ __forceinline__ Grid() :
        mode(threadIdx.x % M), slot(threadIdx.x / M), pole(mode % lanes),
        channel(mode / lanes), output_mode(late ? pole*4+channel : mode) {}
    __device__ __forceinline__ ElementOffset offset(ElementOffset pixel,ElementOffset pixels,int d,bool grouped) const {
        return late && grouped ? ((channel*pixels+pixel)*4+d)*64+pole
                               : (pixel*4+d)*2*M+output_mode;
    }
};

template<class R> __device__ __forceinline__ C<R> weight(const R* w,int m,int re,int im) {
    return {w[re*m],w[im*m]};
}
template<int M,class R> __device__ __forceinline__ C<R> squeeze(C<R> value,const R* w,int d) {
    constexpr int k=Grid<M>::squeeze;
    R c=w[(k+d)*M], sr=w[(k+4+d)*M], si=w[(k+8+d)*M];
    return {(c+sr)*value.re+si*value.im,si*value.re+(c-sr)*value.im};
}

template<int M,class R> __device__ __forceinline__ R mean_power(R value,R* shared) {
    #pragma unroll
    for(int i=16;i>0;i/=2)
        value+=__shfl_xor_sync(0xffffffffu,value,i);
    if constexpr(M==64) {
        if(threadIdx.x%32==0) shared[threadIdx.x/32]=value;
        __syncthreads();
        value+=shared[(threadIdx.x/32)^1];
        __syncthreads();
        return value/R(256);
    }
    return value/R(128);
}

template<int M,class R,class T> __device__ __forceinline__ void load_fields(
    const T* x, const R* w, Grid<M> g,int pixel,int pixels,bool grouped,
    C<R> (&pre)[4],C<R> (&post)[4],C<R> (*exchange)[128]) {
    #pragma unroll
    for(int d=0;d<4;++d) {
        auto i=g.offset(pixel,pixels,d,grouped);
        pre[d]={static_cast<R>(x[i]),static_cast<R>(x[i+(grouped?32:M)])};
        if constexpr(Grid<M>::late) exchange[d][g.mode]=pre[d];
    }
    if constexpr(Grid<M>::late) {
        __syncthreads();
        #pragma unroll
        for(int d=0;d<4;++d) {
            C<R> mixed{};
            #pragma unroll
            for(int c=0;c<4;++c)
                mixed=mixed+exchange[d][32*c+g.pole]*conj(weight(w,M,c,4+c));
            pre[d]=pre[d]+mixed;
        }
    }
    #pragma unroll
    for(int d=0;d<4;++d) post[d]=squeeze<M>(pre[d],w,d);
}

template<int M,class R> __device__ __forceinline__ C<R> quadratic(
    const C<R> (&z)[4],const R* w) {
    C<R> rows[4];
    #pragma unroll
    for(int i=0;i<4;++i) {
        C<R> row{};
        #pragma unroll
        for(int j=0;j<4;++j) {
            int k=Grid<M>::obs+i*4+j;
            row=row+weight(w,M,k,k+16)*z[j];
        }
        rows[i]=conj(z[i])*row;
    }
    return (rows[0]+rows[1])+(rows[2]+rows[3]);
}

template<class R> __device__ __forceinline__ R inv_sqrt(R x);
template<> __device__ __forceinline__ float inv_sqrt(float x) { return rsqrtf(x); }
template<> __device__ __forceinline__ double inv_sqrt(double x) { return rsqrt(x); }

template<class T,class R> __device__ __forceinline__ T narrow(R x) { return static_cast<T>(x); }
template<> __device__ __forceinline__ __nv_bfloat16 narrow(float x) { return __float2bfloat16(x); }

template<int M,class T,class R> __device__ __forceinline__ void forward(
    const T* x,const R* weights,int pixels,int grouped,R eps,R* y,
    C<R> (*exchange)[128],R* powers) {
    using G=Grid<M>;
    G g;
    int pixel=blockIdx.x*G::per_cta+g.slot;
    int valid=min(pixel,pixels-1);
    const R* w=weights+g.mode;
    C<R> pre[4],z[4];
    load_fields(x,w,g,valid,pixels,grouped,pre,z,exchange);
    R power=mean_power<M>((dot(z[0],z[0])+dot(z[1],z[1]))+
                         (dot(z[2],z[2])+dot(z[3],z[3])),powers);
    R inv=power+eps>R(0)?inv_sqrt(power+eps):R(0);
    C<R> a{}, b{};
    #pragma unroll
    for(int d=0;d<4;++d) {
        a=a+conj(weight(w,M,G::anchor+d,G::anchor+4+d))*pre[d];
        b=b+conj(weight(w,M,G::anti+d,G::anti+4+d))*conj(pre[d]);
    }
    C<R> result=(a+b)+weight(w,M,G::vacuum,G::vacuum+1)+quadratic<M>(z,w)*inv;
    if(pixel<pixels) {
        auto i=WIDE_ELEMENT(pixel)*2*M+g.output_mode;
        y[i]=result.re;
        y[i+M]=result.im;
    }
}

template<int M,class T,class R> __device__ __forceinline__ void backward(
    const T* x,const R* weights,const R* dy,int pixels,int grouped,R eps,T* dx,R* partial,
    C<R> (*exchange)[128],C<R> (*grad)[128],R* powers) {
    using G=Grid<M>;
    G g;
    const R* w=weights+g.mode;
    R sums[G::count]={};
    int first=blockIdx.x*(tile*G::per_cta)+g.slot;
    #pragma unroll 1
    for(int t=0;t<tile;++t) {
        int pixel=first+t*G::per_cta;
        if(first+t*G::per_cta-g.slot>=pixels) break;
        int valid=min(pixel,pixels-1);
        C<R> pre[4],z[4],dz[4]={};
        load_fields(x,w,g,valid,pixels,grouped,pre,z,exchange);
        auto index=WIDE_ELEMENT(valid)*2*M+g.output_mode;
        C<R> up=pixel<pixels?C<R>{dy[index],dy[index+M]}:C<R>{};
        sums[G::vacuum]+=up.re;
        sums[G::vacuum+1]+=up.im;

        R power=mean_power<M>((dot(z[0],z[0])+dot(z[1],z[1]))+
                            (dot(z[2],z[2])+dot(z[3],z[3])),powers);
        R inv=power+eps>R(0)?inv_sqrt(power+eps):R(0);
        C<R> dq=up*inv;
        R coupling=0;
        #pragma unroll
        for(int i=0;i<4;++i) {
            #pragma unroll
            for(int j=0;j<4;++j) {
                int k=G::obs+i*4+j;
                C<R> delta=(z[i]*conj(z[j]))*dq;
                sums[k]+=delta.re;
                sums[k+16]+=delta.im;
                C<R> c=weight(w,M,k,k+16)*conj(dq);
                C<R> product=c*z[j];
                coupling+=dot(z[i],product);
                dz[i]=dz[i]+product;
                dz[j]=dz[j]+conj(c)*z[i];
            }
        }
        R d_power=-mean_power<M>(coupling,powers)*inv*inv;
        #pragma unroll
        for(int d=0;d<4;++d) {
            C<R> p=pre[d], da=p*conj(up), db=conj(p)*conj(up);
            sums[G::anchor+d]+=da.re;
            sums[G::anchor+4+d]+=da.im;
            sums[G::anti+d]+=db.re;
            sums[G::anti+4+d]+=db.im;
            C<R> delta=dz[d]+z[d]*d_power;
            sums[G::squeeze+d]+=dot(delta,p);
            sums[G::squeeze+4+d]+=dot(delta,C<R>{p.re,-p.im});
            sums[G::squeeze+8+d]+=dot(delta,C<R>{p.im,p.re});
            dz[d]=squeeze<M>(delta,w,d)+weight(w,M,G::anchor+d,G::anchor+4+d)*up+
                  conj(weight(w,M,G::anti+d,G::anti+4+d)*up);
            if constexpr(G::late) grad[d][g.mode]=dz[d];
        }

        if constexpr(G::late) {
            __syncthreads();
            #pragma unroll
            for(int other=0;other<4;++other) {
                C<R> dw{};
                const R* peer=weights+other*32+g.pole;
                C<R> c=weight(peer,M,g.channel,4+g.channel);
                #pragma unroll
                for(int d=0;d<4;++d) {
                    dw=dw+exchange[d][other*32+g.pole]*conj(grad[d][g.mode]);
                    dz[d]=dz[d]+grad[d][other*32+g.pole]*c;
                }
                sums[other]+=dw.re;
                sums[4+other]+=dw.im;
            }
            __syncthreads();
        }
        if(dx && pixel<pixels) {
            #pragma unroll
            for(int d=0;d<4;++d) {
                auto i=g.offset(pixel,pixels,d,grouped);
                dx[i]=narrow<T>(dz[d].re);
                dx[i+(grouped?32:M)]=narrow<T>(dz[d].im);
            }
        }
    }
    R* result=partial+((WIDE_ELEMENT(blockIdx.x)*G::per_cta+g.slot)*G::count)*M+g.mode;
    #pragma unroll
    for(int i=0;i<G::count;++i) result[i*M]=sums[i];
}

template<class R> __device__ __forceinline__ void reduce(
    const R* partial,int tiles,int width,R* dw,R (*shared)[32]) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int index=blockIdx.x*32+lane;
    R value=0;
    for(int t=warp;t<tiles;t+=4) value+=partial[WIDE_ELEMENT(t)*width+index];
    shared[warp][lane]=value;
    __syncthreads();
    if(warp==0) dw[index]=((value+shared[1][lane])+shared[2][lane])+shared[3][lane];
}
}  // namespace

#define ENTRY(M,T,R,S) \
extern "C" __global__ void nambu_forward_##M##_##S( \
    const T* x,const R* w,int n,int grouped,R eps,R* y) { \
    __shared__ C<R> exchange[M==128?4:1][128]; \
    __shared__ R powers[4]; \
    forward<M>(x,w,n,grouped,eps,y,exchange,powers); \
} \
extern "C" __global__ void nambu_backward_##M##_##S( \
    const T* x,const R* w,const R* dy,int n,int grouped,R eps,T* dx,R* partial) { \
    __shared__ C<R> exchange[M==128?4:1][128], grad[M==128?4:1][128]; \
    __shared__ R powers[4]; \
    backward<M>(x,w,dy,n,grouped,eps,dx,partial,exchange,grad,powers); \
}

#define SIZES(T,R,S) ENTRY(32,T,R,S) ENTRY(64,T,R,S) ENTRY(128,T,R,S)
SIZES(float,float,fp32)
SIZES(__nv_bfloat16,float,bf16)

extern "C" __global__ void nambu_reduce_fp32(const float* p,int n,int w,float* out) {
    __shared__ float shared[4][32];
    reduce(p,n,w,out,shared);
}
extern "C" __global__ void nambu_reduce_fp64(const double* p,int n,int w,double* out) {
    __shared__ double shared[4][32];
    reduce(p,n,w,out,shared);
}
