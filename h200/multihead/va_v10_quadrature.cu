// Guard-Free Quadrature Coupling: symmetric carry and drive, affine prefix and exact adjoint.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <type_traits>

namespace {

// The serial ABI stores adjacent Cartesian components together.
#ifdef VA_V10_SERIAL_ONLY
template<class T> struct alignas(2 * sizeof(T)) Vec {
#else
template<class T> struct Vec {
#endif
    T x, y;
    __device__ Vec operator+(Vec a) const { return {x+a.x,y+a.y}; }
    __device__ Vec operator-(Vec a) const { return {x-a.x,y-a.y}; }
    __device__ Vec operator*(T s) const { return {x*s,y*s}; }
    __device__ T dot(Vec a) const { return x*a.x+y*a.y; }
    __device__ Vec perp() const { return {-y,x}; }
    __device__ Vec conj() const { return {x,-y}; }
};

template<class T> __device__ Vec<T> mul(Vec<T> a, Vec<T> b) {
    return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};
}

template<class T> struct Frame { Vec<T> rotation; T c2,s2; __device__ Vec<T> conj()const{return rotation.conj();} };
template<class T> __device__ Vec<T> mul(Frame<T> f,Vec<T> u){return mul(f.rotation,u);}
template<class T> struct Mat {
    T a,b,c,d;
    __device__ Mat transpose() const { return {a,c,b,d}; }
    __device__ Vec<T> operator*(Vec<T> v) const { return {a*v.x+b*v.y,c*v.x+d*v.y}; }
    __device__ Mat operator*(Mat v) const {
        return {a*v.a+b*v.c,a*v.b+b*v.d,c*v.a+d*v.c,c*v.b+d*v.d};
    }
};

template<class T> struct Pair {
    Mat<T> a{T(1),T(0),T(0),T(1)};
    Vec<T> c{};
    __device__ Pair after(Pair left) const { return {a*left.a,a*left.c+c}; }
};

template<class T> struct Pole { Vec<T> x,y,wx,wy; };
template<class T> struct Control { T b,d,phi,tau; };
template<class T> __device__ T magnitude(Vec<T> z) { return sqrt(z.dot(z)); }
template<class T> struct Decay { Vec<T> alpha; T radius; };
template<class T> __device__ Decay<T> decay(Vec<T> z) { return {z,T(0)}; }
template<class T> __device__ T ratio(T x,T y) { return x/y; }
// Six symmetric entries define C and D; no spectral cap or pole correction.
// The small-radius polynomial continues sinc analytically at the origin.
template<class T> struct Coupling { Vec<T> v; T den,h,m,sinc,dsinc,scale,kc,kd,c2,s2,s1,c1,c00,c01,c11,d00,d01,d11,sm,cm; };
template<class T> __device__ Coupling<T> coupling(Vec<T> u,Control<T> p,Frame<T> phase) {
    auto v=mul(phase,u);
    T r2=v.dot(v),den=r2+T(.01),diff=p.b-p.d,h=T(.5)*ratio(r2,den)*diff,m=p.d+h;
    if (r2>T(.01)) {
        T t=p.d+T(2)*h,s1,c1,s2=phase.s2,c2=phase.c2;
        if constexpr(std::is_same_v<T,float>) __sincosf(t, &s1, &c1); else sincos(t, &s1, &c1);
        T xx=ratio(v.x*v.x,r2),yy=ratio(v.y*v.y,r2),xy=ratio(v.x*v.y,r2);
        return {v,den,h,m,T(0),T(0),T(0),ratio(c1-c2,r2),ratio(s1-s2,r2),c2,s2,s1,c1,
                c1*xx+c2*yy,(c1-c2)*xy,c1*yy+c2*xx,s1*xx+s2*yy,(s1-s2)*xy,s1*yy+s2*xx,T(0),T(0)};
    }
    T h2=h*h,si,ds;
    if constexpr (std::is_same_v<T,float>) {
        si=T(1)+h2*(T(-1.0/6)+h2*(T(1.0/120)+h2*(T(-1.0/5040)+h2*T(1.0/362880))));
        ds=h*(T(-1.0/3)+h2*(T(1.0/30)+h2*(T(-1.0/840)+h2*T(1.0/45360))));
    } else if (abs(h)<T(.001)) {
        si=T(1)-h2/T(6)+h2*h2/T(120)-h2*h2*h2/T(5040);
        ds=-h/T(3)+h*h2/T(30)-h*h2*h2/T(840);
    } else { si=sin(h)/h; ds=(cos(h)-si)/h; }
    T scale=ratio(si*diff,den);
    T c2=phase.c2,s2=phase.s2,sm,cm;
    if constexpr(std::is_same_v<T,float>) {
        T ch=T(1)+h2*(T(-.5)+h2*(T(1.0/24)+h2*(T(-1.0/720)+h2*(T(1.0/40320)-h2*T(1.0/3628800)))));
        T sh=h*si;sm=s2*ch+c2*sh;cm=c2*ch-s2*sh;
    } else {sm=sin(m);cm=cos(m);}
    T kc=-sm*scale,kd=cm*scale;
    if (r2>T(.01)) { kc=ratio(cos(p.d+T(2)*h)-c2,r2); kd=ratio(sin(p.d+T(2)*h)-s2,r2); }
    return {v,den,h,m,si,ds,scale,kc,kd,c2,s2,T(0),T(0),
            c2+kc*v.x*v.x,kc*v.x*v.y,c2+kc*v.y*v.y,s2+kd*v.x*v.x,kd*v.x*v.y,s2+kd*v.y*v.y,sm,cm};
}
// Evaluate the rank-one correction through its regular half-angle form.
template<> __device__ Coupling<float> coupling(Vec<float> u, Control<float> p, Frame<float> phase) {
    const auto v = mul(phase, u);
    const float r2 = v.dot(v), den = r2 + .01f, inv = 1.f / den;
    const float diff = p.b - p.d, h = .5f * diff * (r2 * inv), m = p.d + h;
    float sh, ch, sm, cm;
#if defined(VA_V10_SERIAL_ONLY) && defined(VA_SMALL_ANGLE_POLY)
    float si, ds;
    if (fabsf(h) <= .25f) {
        const float h2 = h*h;
        si = 1.f + h2 * (-1.f/6 + h2 * (1.f/120 - h2/5040));
        ds = h * (-1.f/3 + h2 * (1.f/30 + h2 * (-1.f/840 + h2/45360)));
        sh = h * si;
        ch = 1.f + h2 * (-.5f + h2 * (1.f/24 + h2 * (-1.f/720 + h2/40320)));
    } else {
        __sincosf(h, &sh, &ch);
        si = sh / h;
        ds = (ch-si) / h;
    }
    sm = fmaf(phase.c2, sh, phase.s2 * ch);
    cm = fmaf(-phase.s2, sh, phase.c2 * ch);
#elif defined(VA_V10_SERIAL_ONLY)
    __sincosf(h, &sh, &ch);
    sm = fmaf(phase.c2, sh, phase.s2 * ch);
    cm = fmaf(-phase.s2, sh, phase.c2 * ch);
    float si, ds;
    if (fabsf(h) <= .25f) {
        const float h2 = h*h;
        si = 1.f + h2 * (-1.f/6 + h2 * (1.f/120 - h2/5040));
        ds = h * (-1.f/3 + h2 * (1.f/30 + h2 * (-1.f/840 + h2/45360)));
    } else {
        si = sh / h;
        ds = (ch-si) / h;
    }
#else
    __sincosf(h, &sh, &ch);
    __sincosf(m, &sm, &cm);
    float si, ds;
    if (fabsf(h) <= .25f) {
        const float h2 = h*h;
        si = 1.f + h2 * (-1.f/6 + h2 * (1.f/120 - h2/5040));
        ds = h * (-1.f/3 + h2 * (1.f/30 + h2 * (-1.f/840 + h2/45360)));
    } else {
        si = sh / h;
        ds = (ch-si) / h;
    }
#endif
    const float gain = si * diff * inv, kc = -sm*gain, kd = cm*gain;
    const float c2 = phase.c2, s2 = phase.s2;
    float s1,c1;
    __sincosf(fmaf(2.f,h,p.d), &s1, &c1);
    const bool x_larger=fabsf(v.x)>=fabsf(v.y);
#ifdef VA_V10_SERIAL_ONLY
    const float minor=x_larger?v.y:v.x;
#ifdef VA_SMALL_ANGLE_POLY
    const float inv_projector = r2 > 0.f ? __fdividef(1.f,r2) : 0.f;
#else
    const float inv_projector = r2 > 0.f ? __frcp_rn(r2) : 0.f;
#endif
    const float w=(minor*minor)*inv_projector, cross=(v.x*v.y)*inv_projector;
#else
    const float major=x_larger?v.x:v.y, minor=x_larger?v.y:v.x;
    const float ratio=major==0.f ? 0.f : __fdiv_rn(minor,major);
    const float inv_projector=__frcp_rn(fmaf(ratio,ratio,1.f));
    const float w=ratio*ratio*inv_projector, cross=ratio*inv_projector;
#endif
    const float ca=fmaf(c2-c1,w,c1), cb=fmaf(c1-c2,w,c2);
    const float sa=fmaf(s2-s1,w,s1), sb=fmaf(s1-s2,w,s2);
    return {v,den,h,m,si,ds,gain,kc,kd,c2,s2,s1,c1,
            x_larger?ca:cb,(c1-c2)*cross,x_larger?cb:ca,
            x_larger?sa:sb,(s1-s2)*cross,x_larger?sb:sa,sm,cm};
}
template<class T> __device__ Vec<T> carry(Coupling<T> c,Vec<T> x) { return {c.c00*x.x+c.c01*x.y,c.c01*x.x+c.c11*x.y}; }
template<class T> __device__ Vec<T> drive(Coupling<T> c,Vec<T> x) { return {c.d00*x.x+c.d01*x.y,c.d01*x.x+c.d11*x.y}; }
template<bool Active,class T> __device__ Pair<T> step(Vec<T> u,Decay<T> pole,Vec<T> w,Control<T> p,Frame<T> phase) {
    auto c=coupling(u,p,phase); auto z=pole.alpha;
    auto x=carry(c,z),y=carry(c,z.perp());
    return {{x.x,y.x,x.y,y.y},drive(c,mul(w,u))};
}
template<bool Active,class T>
__device__ Vec<T> step_vjp(Vec<T> u,Decay<T> pole,Vec<T> w,Control<T> p,Frame<T> phase,
                         Vec<T> previous,Vec<T> g,Vec<T>& dz,Vec<T>& dw,Control<T>& dp) {
    auto c=coupling(u,p,phase); auto a=mul(pole.alpha,previous),b=mul(w,u);
    T vg=c.v.dot(g),va=c.v.dot(a),vb=c.v.dot(b),gkc=vg*va,gkd=vg*vb;
    auto gv=(g*va+a*vg)*c.kc+(g*vb+b*vg)*c.kd;
    T r2=c.v.dot(c.v);
    if(r2>T(.01)) {
        T inv=ratio(T(1),r2),alpha=r2/c.den;
        T gt=(-c.s1*gkc+c.c1*gkd)*inv;
        T g2=-c.s2*(g.dot(a)-gkc*inv)+c.c2*(g.dot(b)-gkd*inv);
        T radial=-(c.kc*gkc+c.kd*gkd)*inv+(p.b-p.d)*T(.01)/(c.den*c.den)*gt;
        dp.b+=alpha*gt;dp.d+=(T(1)-alpha)*gt+g2;
        gv=gv+c.v*(T(2)*radial);
        dp.phi+=gv.dot(c.v.perp());
        auto ga=carry(c,g),gb=drive(c,g);
        dz=dz+mul(previous.conj(),ga);dw=dw+mul(u.conj(),gb);
        return mul(phase.conj(),gv)+mul(w.conj(),gb);
    }
    T gm=c.scale*(-c.cm*gkc-c.sm*gkd);
    T gs=-c.sm*gkc+c.cm*gkd;
    T diff=p.b-p.d,gh=gm+gs*diff/c.den*c.dsinc;
    T gd=gs*c.sinc/c.den+gh*T(.5)*c.v.dot(c.v)/c.den;
    T gr=-gs*c.sinc*diff/(c.den*c.den)+gh*T(.005)*diff/(c.den*c.den);
    dp.b+=gd; dp.d+=-phase.s2*g.dot(a)+phase.c2*g.dot(b)+gm-gd;
    dp.phi+=gv.dot(c.v.perp());
    auto ga=carry(c,g),gb=drive(c,g);
    dz=dz+mul(previous.conj(),ga); dw=dw+mul(u.conj(),gb);
    return mul(phase.conj(),gv+c.v*(T(2)*gr))+mul(w.conj(),gb);
}

template<bool Active,class T>
__device__ void reduce_parameters(Pole<T>* pole,Control<T>* control,Pole<T> gp,Control<T> gc) {
    constexpr int K=Active?12:8;
    __shared__ T partial[K][8];
    T values[12]={gp.x.x,gp.x.y,gp.y.x,gp.y.y,gp.wx.x,gp.wx.y,gp.wy.x,gp.wy.y,gc.b,gc.d,gc.phi,gc.tau};
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    #pragma unroll
    for(int k=0;k<K;k++) {
        T v=values[k];
        #pragma unroll
        for(int shift=16;shift;shift/=2)v+=__shfl_down_sync(0xffffffff,v,shift);
        if(lane==0)partial[k][warp]=v;
    }
    __syncthreads();
    if(threadIdx.x<K) {
        int k=threadIdx.x;T sum=T(0);
        for(int w=0;w<blockDim.x/32;w++)sum+=partial[k][w];
        T* target=k<8?reinterpret_cast<T*>(pole)+k:reinterpret_cast<T*>(control)+k-8;
        atomicAdd(target,sum);
    }
}

template<class T, bool Reverse>
__device__ T shuffle(T x, int offset, int width) {
    if constexpr (Reverse) return __shfl_down_sync(0xffffffff,x,offset,width);
    return __shfl_up_sync(0xffffffff,x,offset,width);
}

template<int Width, bool Reverse, class T>
__device__ Pair<T> prefix(Pair<T> value, Pair<T>* exchange) {
    constexpr int W = Width < 32 ? Width : 32;
    const int lane=threadIdx.x%W;
    #pragma unroll
    for (int shift=1;shift<W;shift*=2) {
        const auto [a,c]=value;
        Pair<T> neighbor{{shuffle<T,Reverse>(a.a,shift,W),shuffle<T,Reverse>(a.b,shift,W),
                         shuffle<T,Reverse>(a.c,shift,W),shuffle<T,Reverse>(a.d,shift,W)},
                        {shuffle<T,Reverse>(c.x,shift,W),shuffle<T,Reverse>(c.y,shift,W)}};
        if (Reverse ? lane+shift<W : lane>=shift) value=value.after(neighbor);
    }
    if constexpr (Width==64) {
        const int pos=threadIdx.x%64, line=threadIdx.x/64;
        if (pos==(Reverse?32:31)) exchange[line]=value;
        __syncthreads();
        if (Reverse ? pos<32 : pos>=32) value=value.after(exchange[line]);
        __syncthreads();
    }
    return value;
}

template<int Width, class T>
__device__ void neighbors(Mat<T> a, Vec<T> state, Mat<T>& next, Vec<T>& previous, Pair<T>* exchange) {
    constexpr int W = Width < 32 ? Width : 32;
    next = {shuffle<T,true>(a.a,1,W),shuffle<T,true>(a.b,1,W),
            shuffle<T,true>(a.c,1,W),shuffle<T,true>(a.d,1,W)};
    previous = {shuffle<T,false>(state.x,1,W),shuffle<T,false>(state.y,1,W)};
    if (threadIdx.x%W==0) previous={};
    if (threadIdx.x%W==W-1) next=Pair<T>{}.a;
    if constexpr (Width==64) {
        const int pos=threadIdx.x%64, line=threadIdx.x/64;
        if (pos==32) exchange[2*line].a=a;
        if (pos==31) exchange[2*line+1].c=state;
        __syncthreads();
        if (pos==31) next=exchange[2*line].a;
        if (pos==32) previous=exchange[2*line+1].c;
        __syncthreads();
    }
}

template<class T> __device__ T warp_sum(T value) {
    #pragma unroll
    for (int offset=16;offset>0;offset/=2) value+=__shfl_down_sync(0xffffffff,value,offset);
    return value;
}

template<class T> __device__ void add_reduced(T* dest, T x) {
    const T sum=warp_sum(x);
    if (threadIdx.x%32==0) atomicAdd(dest,sum);
}

template<class T> __device__ void add_reduced(Vec<T>* dest, Vec<T> v) {
    add_reduced(&dest->x,v.x);
    add_reduced(&dest->y,v.y);
}

template<class T> __device__ void add(Vec<T>* output, Vec<T> value) {
    atomicAdd(&output->x,value.x);
    atomicAdd(&output->y,value.y);
}

template<class T, class Storage>
__device__ Vec<T> load(const void* ptr, size_t i) {
    if constexpr (std::is_same_v<Storage,__nv_bfloat16>) {
        const auto* src=static_cast<const __nv_bfloat162*>(ptr);
        const auto v=__bfloat1622float2(src[i]);
        return {T(v.x),T(v.y)};
    } else {
        return static_cast<const Vec<T>*>(ptr)[i];
    }
}

template<class T, class Storage>
__device__ void store(void* ptr, size_t i, Vec<T> value) {
    if constexpr (std::is_same_v<Storage,__nv_bfloat16>)
        static_cast<__nv_bfloat162*>(ptr)[i]=__floats2bfloat162_rn(value.x,value.y);
    else
        static_cast<Vec<T>*>(ptr)[i]=value;
}

template<int N> __device__ size_t physical(int b,int row,int col,int q,int lane,int lanes) {
    const int y=q&2?N-1-row:row, x=q&1?N-1-col:col;
    return ((size_t(b)*N+y)*N+x)*lanes+lane;
}

template<class T> struct Args {
    const void* drive;
    const Pole<T>* poles;
    const Control<T>* controls;
    void* output;
    const void* upstream;
    Vec<T>* grad_drive;
    Pole<T>* grad_poles;
    Control<T>* grad_controls;
    int lanes;
    const float* inverse;
};

template<int N,class T>
__device__ size_t drive_index(const Args<T>& a,int image,int row,int col,int q,int lane) {
    if (sizeof(T)==4 && a.inverse) {
        const int y=q&2?N-1-row:row, x=q&1?N-1-col:col;
        return ((size_t(image)*a.lanes+lane)*N+y)*N+x;
    }
    return physical<N>(image,row,col,q,lane,a.lanes);
}

template<class T,class S>
__device__ Vec<T> load_field(const void* raw,size_t at,int lanes) {
    if constexpr (std::is_same_v<S,__nv_bfloat16>) {
        const auto* ptr=static_cast<const __nv_bfloat16*>(raw);
        return {T(__bfloat162float(ptr[at])),T(__bfloat162float(ptr[at+lanes]))};
    } else {
        const auto* ptr=static_cast<const T*>(raw);
        return {ptr[at],ptr[at+lanes]};
    }
}

template<class T,class S>
__device__ void store_field(void* raw,size_t at,int lanes,Vec<T> z) {
    if constexpr (std::is_same_v<S,__nv_bfloat16>) {
        auto* ptr=static_cast<__nv_bfloat16*>(raw);
        ptr[at]=__float2bfloat16(z.x);
        ptr[at+lanes]=__float2bfloat16(z.y);
    } else {
        auto* ptr=static_cast<T*>(raw);
        ptr[at]=z.x;
        ptr[at+lanes]=z.y;
    }
}

#ifndef VA_V10_SERIAL_ONLY
template<int N,int W,bool Active,class T,class Storage>
__device__ void x_forward(Args<T> a, Vec<T>* tile, Pair<T>* exchange, int image,int lane,int q,
                          Pole<T> pole,Control<T> ctrl,Frame<T> phase,Decay<T> px,T strength) {
    constexpr int Lines=(N>=28 && sizeof(T)==4?256:128)/W;
    const int site=threadIdx.x%W;
    for (int base=0;base<N;base+=Lines) {
        const int row=base+threadIdx.x/W;
        const bool valid=row<N && site<N;
        Pair<T> item{};
        if (valid) {
            const auto u=load<T,Storage>(a.drive,drive_index<N>(a,image,row,site,q,lane));
            item=step<Active>(u,px,pole.wx,ctrl,phase);
        }
        const auto result=prefix<W,false>(item,exchange).c;
        if (valid) tile[row*N+site]=result;
    }
}

template<int N,bool Crop,bool Active,bool Back,class T,class Storage>
__global__ __launch_bounds__((sizeof(T)==8?128:256),(sizeof(T)==8?1:3)) void associative_scan(Args<T> a) {
    constexpr int W=N<=8?8:N<=16?16:N<=32?32:64;
    constexpr int Lines=(N>=28 && sizeof(T)==4?256:128)/W, M=Crop?N/2:N;
    const int q=blockIdx.y, lane=blockIdx.x%a.lanes, image=blockIdx.x/a.lanes;
    const auto pole=a.poles[4*lane+q];
    const auto ctrl=Active?a.controls[lane]:Control<T>{};
    const Frame<T> phase{{cos(ctrl.phi),sin(ctrl.phi)},cos(ctrl.d),sin(ctrl.d)};
    const T strength=magnitude(Vec<T>{ctrl.b,ctrl.d});
    const auto px=decay(pole.x), py=decay(pole.y);
    const bool fields=sizeof(T)==4 && a.inverse!=nullptr;
    extern __shared__ __align__(16) unsigned char space[];
    auto* tile = reinterpret_cast<Vec<T>*>(space);
    __shared__ Pair<T> exchange[W==64?2*Lines:1];
    x_forward<N,W,Active,T,Storage>(a,tile,exchange,image,lane,q,pole,ctrl,phase,px,strength);
    __syncthreads();

    const int site=threadIdx.x%W;
    Pole<T> gp{};
    Control<T> gc{};
    for (int base=0;base<N;base+=Lines) {
        const int col=base+threadIdx.x/W;
        const bool valid=site<N && col<N;
        Pair<T> item{};
        Vec<T> u{}, x{};
        size_t index=0;
        if (valid) {
            index=drive_index<N>(a,image,site,col,q,lane);
            u=load<T,Storage>(a.drive,index);
            x=tile[site*N+col];
            item=step<Active>(x,py,pole.wy,ctrl,phase);
        }
        const auto state=prefix<W,false>(item,exchange).c;
        const bool observed=valid && (!Crop || (site%2 && col%2));
        size_t out=0, packed=0;
        T gain=T(1);
        if (observed) {
            const int r=Crop?site/2:site, c=Crop?col/2:col;
            out=physical<M>(image,r,c,q,lane,a.lanes)*4+q;
            if (fields) {
                const size_t pixel=physical<M>(image,r,c,q,0,1);
                const int direction=!Crop && (q==1 || q==2)?3-q:q;
                packed=(4*pixel+direction)*2*a.lanes+lane;
                gain=T(a.inverse[(pixel%(M*M)*a.lanes+lane)*4+q]);
            }
        }
        if constexpr (Back) {
            Mat<T> next;
            Vec<T> prev;
            neighbors<W>(item.a,state,next,prev,exchange);
            Vec<T> dy{};
            if (observed)
                dy=fields?load_field<T,Storage>(a.upstream,packed,a.lanes)*gain
                            :load<T,Storage>(a.upstream,out);
            const auto grad=prefix<W,true>(Pair<T>{next.transpose(),dy},exchange).c;
            if (valid) {
                const auto du=step_vjp<Active>(x,py,pole.wy,ctrl,phase,prev,grad,gp.y,gp.wy,gc);
                tile[site*N+col]=du;
            }
        } else {
            if (observed) {
                if (fields) store_field<T,Storage>(a.output,packed,a.lanes,state*gain);
                else store<T,Storage>(a.output,out,state);
            }
        }
    }
    if constexpr (Back) {
        __syncthreads();
        for (int base=0;base<N;base+=Lines) {
            const int row=base+threadIdx.x/W;
            const bool valid=site<N && row<N;
            Vec<T> u{}, dy{};
            size_t index=0;
            Pair<T> item{};
            if (valid) {
                index=drive_index<N>(a,image,row,site,q,lane);
                u=load<T,Storage>(a.drive,index);
                dy=tile[row*N+site];
                item=step<Active>(u,px,pole.wx,ctrl,phase);
            }
            const auto state=prefix<W,false>(item,exchange).c;
            Mat<T> next;
            Vec<T> prev;
            neighbors<W>(item.a,state,next,prev,exchange);
            const auto grad=prefix<W,true>(Pair<T>{next.transpose(),dy},exchange).c;
            if (valid) {
                const auto du=step_vjp<Active>(u,px,pole.wx,ctrl,phase,prev,grad,gp.x,gp.wx,gc);
                add(a.grad_drive+index,du);
            }
        }
        reduce_parameters<Active>(a.grad_poles+4*lane+q,a.grad_controls+lane,gp,gc);
    }
}

template<int N,bool Crop,bool Active,bool Back,class T,class Storage>
cudaError_t launch(Args<T> a,int batch,cudaStream_t stream) {
    constexpr int shared=N*N*sizeof(Vec<T>);
    auto kernel=associative_scan<N,Crop,Active,Back,T,Storage>;
    static const bool configured=[](){cudaFuncSetAttribute(associative_scan<N,Crop,Active,Back,T,Storage>,cudaFuncAttributePreferredSharedMemoryCarveout,100);return true;}();
    (void)configured;
    if constexpr (shared>48*1024) {
        auto status=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
        if (status!=cudaSuccess) return status;
    }
    kernel<<<dim3(batch*a.lanes,4),N>=28 && sizeof(T)==4?256:128,shared,stream>>>(a);
    return cudaGetLastError();
}

template<int N,bool Crop,class T,class S>
cudaError_t mode(Args<T> a,int batch,bool active,cudaStream_t stream) {
    if (a.upstream) return active?launch<N,Crop,true,true,T,S>(a,batch,stream)
                                 :launch<N,Crop,false,true,T,S>(a,batch,stream);
    return active?launch<N,Crop,true,false,T,S>(a,batch,stream)
                 :launch<N,Crop,false,false,T,S>(a,batch,stream);
}

template<class T,class S>
int invoke(const void* drive,const void* poles,const void* controls,void* output,const void* upstream,
           void* gd,void* gp,void* gc,int b,int n,int lanes,int active,int crop,cudaStream_t stream,
           const float* inverse=nullptr) {
    Args<T> a{drive,static_cast<const Pole<T>*>(poles),static_cast<const Control<T>*>(controls),
              output,upstream,static_cast<Vec<T>*>(gd),static_cast<Pole<T>*>(gp),
              static_cast<Control<T>*>(gc),lanes,inverse};
    #define DISPATCH(N) if (n==N) return crop?mode<N,true,T,S>(a,b,active,stream):mode<N,false,T,S>(a,b,active,stream)
    DISPATCH(7);
    DISPATCH(14);
    DISPATCH(28);
    DISPATCH(56);
    #undef DISPATCH
    return cudaErrorInvalidValue;
}

} // namespace

extern "C" int alphabet_v10_scan(const void* drive,const void* poles,const void* controls,void* output,
    const void* upstream,void* gd,void* gp,void* gc,int b,int n,int lanes,int active,int crop,
    int dtype,cudaStream_t stream) {
    if (dtype==0) return invoke<float,float>(drive,poles,controls,output,upstream,gd,gp,gc,b,n,lanes,active,crop,stream);
    if (dtype==1) return invoke<double,double>(drive,poles,controls,output,upstream,gd,gp,gc,b,n,lanes,active,crop,stream);
    if (dtype==2) return invoke<float,__nv_bfloat16>(drive,poles,controls,output,upstream,gd,gp,gc,b,n,lanes,active,crop,stream);
    return cudaErrorInvalidValue;
}

extern "C" int alphabet_v10_early(const void* drive,const void* poles,const void* controls,const float* inverse,
    const void* upstream,void* output,void* gd,void* gp,void* gc,int b,int n,int lanes,int active,int crop,
    int dtype,cudaStream_t stream) {
    if (dtype==0) return invoke<float,float>(drive,poles,controls,output,upstream,gd,gp,gc,b,n,lanes,active,crop,stream,inverse);
    if (dtype==2) return invoke<float,__nv_bfloat16>(drive,poles,controls,output,upstream,gd,gp,gc,b,n,lanes,active,crop,stream,inverse);
    return cudaErrorInvalidValue;
}

#else
} // namespace
#endif
#include "va_v10_late.cuh"

// Native coefficient diagnostic, compiled with the same arithmetic flags.
namespace {
template<class T> __global__ void probe(const Vec<T>* u,const Control<T>* p,T* out,int n) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 auto c=coupling(u[i],p[i],Frame<T>{{cos(p[i].phi),sin(p[i].phi)},cos(p[i].d),sin(p[i].d)});
 auto cx=carry(c,Vec<T>{T(1),T(0)}),cy=carry(c,Vec<T>{T(0),T(1)});
 auto dx=drive(c,Vec<T>{T(1),T(0)}),dy=drive(c,Vec<T>{T(0),T(1)});
 T values[]={cx.x,cy.x,cx.y,cy.y,dx.x,dy.x,dx.y,dy.y};
 for(int j=0;j<8;j++)out[8*i+j]=values[j];
}
}
extern "C" int alphabet_v10_coefficients(void* u,void* p,void* out,int n,int dtype,cudaStream_t stream){
 if(dtype)probe<double><<<(n+255)/256,256,0,stream>>>((Vec<double>*)u,(Control<double>*)p,(double*)out,n);
 else probe<float><<<(n+255)/256,256,0,stream>>>((Vec<float>*)u,(Control<float>*)p,(float*)out,n);
 return cudaGetLastError();
}
