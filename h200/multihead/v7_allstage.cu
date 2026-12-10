#include "v63_tile.h"

namespace allstage {
using namespace late_tile;

#ifdef __CUDACC__
#define DEVICE __device__ __forceinline__
#define ENTRY extern "C" __global__
#define BARRIER() __syncthreads()
#define SITES(stmt) for (int s=threadIdx.x;s<L*L;s+=blockDim.x) { stmt; }
#define LINES(stmt) if (threadIdx.x<L) { int line=threadIdx.x; stmt; }
#define PAIRS(stmt) if (threadIdx.x<2*L) { int line=threadIdx.x%L, reverse=threadIdx.x/L; stmt; }
#define LEADER(stmt) if (threadIdx.x==0) { stmt; }
#define ITEMS(stmt) { int item=blockIdx.x; stmt; }
#else
#define DEVICE inline
#define ENTRY extern "C"
#define BARRIER()
#define SITES(stmt) for (int s=0;s<L*L;++s) { stmt; }
#define LINES(stmt) for (int line=0;line<L;++line) { stmt; }
#define PAIRS(stmt) for (int reverse=0;reverse<2;++reverse) for (int line=0;line<L;++line) { stmt; }
#define LEADER(stmt) stmt
#define ITEMS(stmt) for (int item=0;item<batch*heads;++item) { stmt; }
#endif

struct CompactMatrix { Packed values[8]; };

DEVICE Matrix unpack(CompactMatrix x) {
    Matrix result;
    for (int k=0;k<4;++k) result.e[k]={widen(x.values[2*k]),widen(x.values[2*k+1])};
    return result;
}
DEVICE CompactMatrix pack(Matrix x) {
    CompactMatrix result;
    for (int k=0;k<4;++k) {
        result.values[2*k]=narrow(x.e[k].r);
        result.values[2*k+1]=narrow(x.e[k].i);
    }
    return result;
}

// Accumulate the X recurrence at sufficient precision to round to BF16
// directly, including values close to a rounding midpoint.
struct WideComplex {
    double r,i;
    DEVICE WideComplex operator+(WideComplex b) const { return {r+b.r,i+b.i}; }
    DEVICE WideComplex operator*(WideComplex b) const { return {r*b.r-i*b.i,r*b.i+i*b.r}; }
    DEVICE WideComplex conj() const { return {r,-i}; }
};
struct WideMatrix {
    WideComplex e[4];
    DEVICE WideMatrix operator*(WideMatrix b) const {
        return {{e[0]*b.e[0]+e[1]*b.e[2],e[0]*b.e[1]+e[1]*b.e[3],
                 e[2]*b.e[0]+e[3]*b.e[2],e[2]*b.e[1]+e[3]*b.e[3]}};
    }
    DEVICE WideMatrix adjoint() const {
        return {{e[0].conj(),e[2].conj(),e[1].conj(),e[3].conj()}};
    }
};

DEVICE WideMatrix promote(Matrix x) {
    return {{{x.e[0].r,x.e[0].i},{x.e[1].r,x.e[1].i},
             {x.e[2].r,x.e[2].i},{x.e[3].r,x.e[3].i}}};
}

DEVICE Packed direct_round(double x) {
#ifdef __CUDACC__
    return __double2bfloat16(x);
#else
    float nearest=static_cast<float>(x);
    uint32_t bits;
    memcpy(&bits,&nearest,sizeof(bits));
    if ((bits&0xffffu)==0x8000u && nearest!=x)
        nearest=nextafterf(nearest,x>nearest ? INFINITY : -INFINITY);
    return narrow(nearest);
#endif
}

struct Input {
    const void* u;
    const void* q;
    const void* frames;
    const Axis* axes;
    int head;
    bool bf16, unified, crop;

    DEVICE Matrix matrix(const void* ptr,int site) const {
        return bf16 ? unpack(static_cast<const CompactMatrix*>(ptr)[site])
                    : static_cast<const Matrix*>(ptr)[site];
    }
    DEVICE Matrix frame(int site) const { return static_cast<const Matrix*>(frames)[site]; }
    struct Query {
        Spinor value;
        float inverse;
    };
    DEVICE Spinor raw_query(int site) const {
        if (!bf16) return static_cast<const Spinor*>(q)[site];
        auto p=static_cast<const Packed*>(q)+4*site;
        return {{widen(p[0]),widen(p[1])},{widen(p[2]),widen(p[3])}};
    }
    DEVICE Query query(int site) const {
        Spinor q=raw_query(site);
        float scale=1.f;
        if (unified) {
            scale=fmaxf(1.e-12f,fmaxf(fmaxf(fabsf(q.a.r),fabsf(q.a.i)),
                                     fmaxf(fabsf(q.b.r),fabsf(q.b.i))));
            q={{q.a.r/scale,q.a.i/scale},{q.b.r/scale,q.b.i/scale}};
        }
        const float squared=dot(q.a,q.a)+dot(q.b,q.b);
        const float threshold=1.e-12f/scale;
        if (unified && squared<threshold*threshold) return {{{1,0},{0,0}},0};
        const float inverse=1.f/sqrtf(unified ? squared : 1.f+squared);
        return {{q.a*inverse,q.b*inverse},inverse/scale};
    }
    DEVICE Axis coefficients(int axis, bool reverse) const {
        Axis a=axes[2*head+axis];
        return reverse ? Axis{conjugate(a.pole),conjugate(a.weight)} : a;
    }
};

struct Gradient {
    Matrix* u;
    Spinor* q;
    Matrix* frames;
    Axis* axes;
};

DEVICE Axis add(Axis a, Axis b) { return {a.pole+b.pole,a.weight+b.weight}; }
DEVICE Spinor add(Spinor a, Spinor b) { return {a.a+b.a,a.b+b.b}; }
DEVICE Matrix advance(Axis a,Matrix f,Matrix prev,Matrix u) {
    return hadamard(a.pole,congruence(f,prev))+hadamard(a.weight,u);
}
DEVICE StepGrad pullback(Axis a,Matrix f,Matrix prev,Matrix u,Matrix grad) {
    const Matrix left=f*prev;
    const Matrix observed=left*adjoint(f);
    const auto local=congruence_grad(f,prev,hadamard(grad,conjugate(a.pole)));
    return {local.state,hadamard(grad,conjugate(a.weight)),local.frame,
            {hadamard(grad,conjugate(observed)),hadamard(grad,conjugate(u))}};
}

template<int L, bool Y>
DEVICE int site_at(int line,int t,bool reverse) {
    const int step=reverse ? L-1-t : t;
    return Y ? step*L+line : line*L+step;
}

template<int L>
DEVICE int output_index(Input p,int site,int xdir,int ydir) {
    const int y=site/L, x=site%L, path=2*xdir+ydir;
    if (!p.crop) return 4*site+path;
    if (x>=2*(L/2) || y>=2*(L/2)) return -1;
    if ((y&1)==ydir || (x&1)==xdir) return -1;
    return 4*((y/2)*(L/2)+(x/2))+path;
}

template<int L>
DEVICE void scan_x(Input p,int base,int line,bool reverse,CompactMatrix* first) {
    const Axis a=p.coefficients(0,reverse);
    const WideMatrix pole=promote(a.pole), weight=promote(a.weight);
    WideMatrix carry{};
    for (int t=0;t<L;++t) {
        int site=site_at<L,false>(line,t,reverse), k=base+site;
        const auto f=promote(p.frame(k));
        const auto u=promote(p.matrix(p.u,k));
        const auto transported=(f*carry)*f.adjoint();
        CompactMatrix handoff;
        for (int i=0;i<4;++i) {
            carry.e[i]=pole.e[i]*transported.e[i]+weight.e[i]*u.e[i];
            handoff.values[2*i]=direct_round(carry.e[i].r);
            handoff.values[2*i+1]=direct_round(carry.e[i].i);
        }
        first[site]=handoff;
    }
}

template<int L>
DEVICE void scan_y(Input p,int base,int line,int xdir,bool reverse,
                   const CompactMatrix* first,void* output,int output_base) {
    const Axis a=p.coefficients(1,reverse);
    Matrix carry{};
    for (int t=0;t<L;++t) {
        int site=site_at<L,true>(line,t,reverse), k=base+site;
        carry=advance(a,p.frame(k),carry,unpack(first[site]));
        int target=output_index<L>(p,site,xdir,reverse);
        if (target>=0) {
            Matrix value=readout(carry,p.matrix(p.u,k),p.query(k).value,p.unified);
            if (p.bf16) static_cast<CompactMatrix*>(output)[output_base+target]=pack(value);
            else static_cast<Matrix*>(output)[output_base+target]=value;
        }
    }
}

template<int L>
struct Forward {
    CompactMatrix x[2][L*L];
};

template<int L>
struct Backward {
    static constexpr int span=L<8 ? L : 8;
    static constexpr int sections=(L+span-1)/span;
    CompactMatrix first[L*L];
    Matrix dfirst[L*L];
    Matrix replay[L][span+sections-1];
    Axis reductions[L];
};

template<int L>
DEVICE void forward(Input p,int item,void* output,Forward<L>& tile) {
    const int base=item*L*L, side=p.crop ? L/2 : L, output_base=4*item*side*side;
    PAIRS((scan_x<L>(p,base,line,reverse,tile.x[reverse])));
    BARRIER();
    for (int xdir=0;xdir<2;++xdir) {
        PAIRS((scan_y<L>(p,base,line,xdir,reverse,tile.x[xdir],output,output_base)));
    }
}

template<int L, bool Y>
DEVICE Matrix replay_step(Input p,int base,int site,Axis a,Matrix state,const Backward<L>& tile) {
    int k=base+site;
    Matrix source=Y ? unpack(tile.first[site]) : p.matrix(p.u,k);
    return advance(a,p.frame(k),state,source);
}

template<int L,bool Y>
DEVICE Axis adjoint_line(Input p,Gradient g,int base,int line,bool reverse,int xdir,
                          Backward<L>& tile,const void* grad,int output_base) {
    constexpr int span=Backward<L>::span, sections=Backward<L>::sections;
    const Axis a=p.coefficients(Y,reverse);
    Matrix* replay=tile.replay[line];
    Matrix* checkpoints=replay+span;
    Matrix state{};
    for (int t=0;t<(sections-1)*span;++t) {
        const int site=site_at<L,Y>(line,t,reverse);
        state=replay_step<L,Y>(p,base,site,a,state,tile);
        if ((t+1)%span==0) checkpoints[t/span]=state;
    }

    Matrix carry{};
    Axis total{};
    for (int section=sections-1;section>=0;--section) {
        const int begin=section*span, end=begin+span<L ? begin+span : L;
        const Matrix checkpoint=section ? checkpoints[section-1] : Matrix{};
        state=checkpoint;
        // Replay the unrounded recurrence within each pass. Only the X-to-Y
        // handoff uses BF16. Cotangents through that handoff stay in FP32.
        for (int t=begin;t<end;++t) {
            const int site=site_at<L,Y>(line,t,reverse);
            state=replay_step<L,Y>(p,base,site,a,state,tile);
            replay[t-begin]=state;
        }
        for (int t=end-1;t>=begin;--t) {
            const int site=site_at<L,Y>(line,t,reverse), k=base+site;
            const Matrix prev=t==begin ? checkpoint : replay[t-begin-1];
            Matrix incoming=carry;
            if constexpr (Y) {
                const int target=output_index<L>(p,site,xdir,reverse);
                ReadGrad r{};
                if (target>=0) {
                    Matrix value=p.matrix(grad,output_base+target);
                    r=read_grad(replay[t-begin],p.matrix(p.u,k),p.query(k).value,value,p.unified);
                }
                incoming=incoming+r.state;
                g.q[k]=xdir || reverse ? add(g.q[k],r.query) : r.query;
                g.u[k]=xdir || reverse ? g.u[k]+r.write : r.write;
            } else {
                incoming=incoming+tile.dfirst[site];
            }

            Matrix source=Y ? unpack(tile.first[site]) : p.matrix(p.u,k);
            auto d=pullback(a,p.frame(k),prev,source,incoming);
            carry=d.state;
            total=add(total,d.axis);
            if constexpr (Y) {
                g.frames[k]=xdir || reverse ? g.frames[k]+d.frame : d.frame;
                tile.dfirst[site]=reverse ? tile.dfirst[site]+d.write : d.write;
            } else {
                g.frames[k]=g.frames[k]+d.frame;
                g.u[k]=g.u[k]+d.write;
            }
        }
    }
    return reverse ? Axis{conjugate(total.pole),conjugate(total.weight)} : total;
}

template<int L>
DEVICE void reduce(Axis* out,const Axis* reductions,bool accumulate) {
    Axis total{};
    for (int l=0;l<L;++l) total=add(total,reductions[l]);
    *out=accumulate ? add(*out,total) : total;
}

template<int L>
DEVICE void backward(Input p,Gradient g,int item,const void* grad,Backward<L>& tile) {
    const int base=item*L*L, side=p.crop ? L/2 : L, output_base=4*item*side*side;
    for (int xdir=0;xdir<2;++xdir) {
        LINES((scan_x<L>(p,base,line,xdir,tile.first)));
        BARRIER();
        for (int reverse=0;reverse<2;++reverse) {
            LINES((tile.reductions[line]=adjoint_line<L,true>(
                p,g,base,line,reverse,xdir,tile,grad,output_base)));
            BARRIER();
            LEADER((reduce<L>(g.axes+2*item+1,tile.reductions,xdir || reverse)));
            BARRIER();
        }
        LINES((tile.reductions[line]=adjoint_line<L,false>(
            p,g,base,line,xdir,xdir,tile,grad,output_base)));
        BARRIER();
        LEADER((reduce<L>(g.axes+2*item,tile.reductions,xdir)));
        BARRIER();
    }
    SITES(
        const int k=base+s;
        const auto q=p.query(k);
        const auto dq=g.q[k];
        const float parallel=dot(dq.a,q.value.a)+dot(dq.b,q.value.b);
        g.q[k]=(q.inverse==0 ? Spinor{} : Spinor{
            (dq.a+q.value.a*(-parallel))*q.inverse,
            (dq.b+q.value.b*(-parallel))*q.inverse});
    );
}

template<int L>
constexpr bool fits() { return sizeof(Backward<L>)<=232448 && sizeof(Forward<L>)<=232448; }
static_assert(fits<56>() && fits<28>() && fits<14>() && fits<7>());

#ifdef __CUDACC__
#define TILE(T) extern __shared__ __align__(16) unsigned char bytes[]; auto& tile=*reinterpret_cast<T*>(bytes)
#else
#define TILE(T) T tile
#endif

#define INPUT const void* u,const void* q,const void* frames,const Axis* axes, \
              int batch,int heads,int bf16,int unified,int crop
#define INSTANTIATE(L) \
ENTRY void v7_allstage_forward_##L(INPUT,void* output) { \
    TILE(Forward<L>); \
    ITEMS((forward<L>({u,q,frames,axes,item%heads,bf16!=0,unified!=0,crop!=0},item,output,tile))); \
} \
ENTRY void v7_allstage_backward_##L(INPUT,const void* grad,Matrix* du,Spinor* dq,Matrix* df,Axis* da) { \
    TILE(Backward<L>); \
    ITEMS((backward<L>({u,q,frames,axes,item%heads,bf16!=0,unified!=0,crop!=0}, \
                       {du,dq,df,da},item,grad,tile))); \
}

INSTANTIATE(7)
INSTANTIATE(14)
INSTANTIATE(28)
INSTANTIATE(56)
}
