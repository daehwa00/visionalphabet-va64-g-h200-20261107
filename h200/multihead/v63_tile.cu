#include "v63_tile.h"

namespace late_tile {
#ifdef __CUDACC__
#define TILE_FN __device__ __forceinline__
#else
#define TILE_FN inline
#endif

// Mode 3 and 4 have no first-axis matrix operands.
template<int Mode> constexpr bool MemoryMode=Mode>=2;
template<int Mode> constexpr bool StaticFirst=Mode==3 || Mode==4 || Mode==6;
template<int Mode> constexpr bool TorqueOnly=Mode==4 || Mode==5;
template<int Mode> constexpr bool NoTorque=Mode==6 || Mode==7;

struct Operands {
    const Matrix *write, *frames, *basis;
    const Spinor* query;
    const float* feature;
    const Axis* axes;
    const Memory* memory;
};
struct Gradients {
    Matrix *write, *frames, *basis;
    Spinor* query;
    float* feature;
    Axis* axes;
    Memory* memory;
};
struct LineGrad { Axis axis; Matrix basis; Memory memory; };
TILE_FN Axis operator+(Axis a, Axis b) { return {a.pole+b.pole,a.weight+b.weight}; }
TILE_FN Spinor operator+(Spinor a, Spinor b) { return {a.a+b.a,a.b+b.b}; }
TILE_FN Memory operator+(Memory a, Memory b) {
    for (int j=0;j<3;++j)
        for (int k=0;k<7;++k) a.weights[j][k]+=b.weights[j][k];
    a.cap+=b.cap;
    return a;
}
template<int N> struct ForwardTile { Matrix write[N], first[N]; };
template<int L> struct BackwardTile {
    static constexpr int Span=L==7 ? L : 5;
    Matrix first[L*L], dfirst[L*L];
    // These are disjoint phases. Reuse the replay window for ordered line
    // partials after all lines have completed their reverse traversal.
    union Scratch {
        Matrix replay[L][Span+(L-1)/Span];
        LineGrad lines[L];
    } scratch;
};
static_assert(sizeof(ForwardTile<196>) == 12544);
static_assert(sizeof(ForwardTile<49>) == 3136);
static_assert(sizeof(BackwardTile<14>) == 15680);

// axis 0 = horizontal, axis 1 = vertical. The first-direction bit and
// second-direction bit are mapped to the same physical Pauli order.
template<int L>
TILE_FN int site_at(int axis, int row, int t, bool reverse) {
    int j=reverse ? L-1-t : t;
    return axis ? j*L+row : row*L+j;
}
TILE_FN int path_at(int first_axis, bool first_reverse, bool second_reverse) {
    return first_axis ? 2*second_reverse+first_reverse : 2*first_reverse+second_reverse;
}
TILE_FN Axis coefficients(const Operands& p, int head, int axis, bool reverse) {
    Axis a=p.axes[2*head+axis];
    return reverse ? Axis{conjugate(a.pole),conjugate(a.weight)} : a;
}

template<int L, int Mode>
TILE_FN void first_scan(const Operands& p, Matrix* first, const Matrix* cached, int base, int head,
                        int axis, int line, bool reverse) {
    Matrix carry{};
    Axis a=coefficients(p,head,axis,reverse);
    for (int t=0;t<L;++t) {
        int s=site_at<L>(axis,line,t,reverse);
        Matrix source=cached ? cached[s] : p.write[base+s];
        if constexpr (Mode==0)
            if (!cached) source=congruence(adjoint(p.basis[head]),source);
        if constexpr (StaticFirst<Mode>) {
            carry=hadamard(a.pole,carry)+hadamard(a.weight,source);
        } else {
            Matrix f=orient<Mode>(p.frames[(base+s)*2+axis],reverse);
            carry=step<Mode>(a,f,carry,source);
        }
        first[s]=carry;
    }
}

struct OutputLayout {
    int item, heads, batch, sites;
    bool packed;
    TILE_FN long offset(int site, int path, int lane) const {
        return ((((static_cast<long>(lane)*batch+item/heads)*sites+site)*4+path)*2*heads)+item%heads;
    }
    TILE_FN void put(void* out, int site, int path, Matrix value) const {
        if (!packed) {
            static_cast<Matrix*>(out)[(item*sites+site)*4+path]=value;
            return;
        }
        Packed* data=static_cast<Packed*>(out);
        for (int lane=0;lane<4;++lane) {
            long i=offset(site,path,lane);
            data[i]=narrow(value.e[lane].r);
            data[i+heads]=narrow(value.e[lane].i);
        }
    }
    TILE_FN Matrix get(const void* in, int site, int path) const {
        if (!packed) return static_cast<const Matrix*>(in)[(item*sites+site)*4+path];
        const Packed* data=static_cast<const Packed*>(in);
        Matrix value;
        for (int lane=0;lane<4;++lane) {
            long i=offset(site,path,lane);
            value.e[lane]={widen(data[i]),widen(data[i+heads])};
        }
        return value;
    }
};

template<int L,int Mode>
TILE_FN void second_scan(const Operands& p, ForwardTile<L*L>& tile, int base, int head,
                         int axis, int line, bool reverse, int path, bool unified,
                         void* out, OutputLayout layout, const Matrix* prepared) {
    Axis a=coefficients(p,head,axis,reverse);
    Matrix carry{};
    for (int t=0;t<L;++t) {
        int s=site_at<L>(axis,line,t,reverse);
        Matrix f;
        if constexpr (MemoryMode<Mode>)
            f=prepared ? prepared[s] : memory_site<TorqueOnly<Mode>,NoTorque<Mode>>(tile.first[s],p.feature+4*(base+s),p.memory[head]).frame.matrix;
        else f=p.frames[(base+s)*2+axis];
        carry=step<Mode>(a,orient<Mode>(f,reverse),carry,tile.first[s]);
        {
            Matrix state=Mode==0 ? congruence(p.basis[head],carry) : carry;
            Matrix u=Mode==0 ? p.write[base+s] : tile.write[s];
            layout.put(out,s,path,readout(state,u,p.query[base+s],unified));
        }
    }
}

template<int Mode>
TILE_FN void second_site_adjoint(const Operands& p,const Gradients& g,Matrix source,
    Matrix prev,Matrix current,Matrix& carry,Matrix& dfirst,LineGrad& total,Axis a,
    int s,int k,int head,int axis,bool reverse,int path,bool unified,const void* grad,OutputLayout layout,
    bool observe=true) {
    ReadGrad read{};
    if (observe) {
        Matrix state=Mode==0 ? congruence(p.basis[head],current) : current;
        read=read_grad(state,p.write[k],p.query[k],layout.get(grad,s,path),unified);
        g.query[k]=g.query[k]+read.query;
        g.write[k]=g.write[k]+read.write;
        if constexpr (Mode==0) {
            auto basis=congruence_grad(p.basis[head],current,read.state);
            total.basis=total.basis+basis.frame;
            read.state=basis.state;
        }
    }
    Matrix f;
    MemorySite local;
    if constexpr (MemoryMode<Mode>) {
        local=memory_site<TorqueOnly<Mode>,NoTorque<Mode>>(source,p.feature+4*k,p.memory[head]);
        f=local.frame.matrix;
    } else f=p.frames[k*2+axis];
    auto d=step_grad<Mode>(a,orient<Mode>(f,reverse),prev,source,read.state+carry);
    carry=d.state;
    total.axis=total.axis+d.axis;
    Matrix df=orient<Mode>(d.frame,reverse);
    if constexpr (MemoryMode<Mode>)
        d.write=d.write+memory_grad<TorqueOnly<Mode>,NoTorque<Mode>>(local,p.memory[head],df,g.feature+4*k,total.memory);
    else g.frames[k*2+axis]=g.frames[k*2+axis]+df;
    dfirst=reverse ? dfirst+d.write : d.write;
}

template<int Mode>
TILE_FN Matrix second_replay(const Operands& p,Matrix source,Matrix previous,Axis a,
                             int k,int head,int axis,bool reverse) {
    Matrix f;
    if constexpr (MemoryMode<Mode>)
        f=memory_site<TorqueOnly<Mode>,NoTorque<Mode>>(source,p.feature+4*k,p.memory[head]).frame.matrix;
    else f=p.frames[k*2+axis];
    return step<Mode>(a,orient<Mode>(f,reverse),previous,source);
}

template<int L,int Mode>
TILE_FN void second_adjoint(const Operands& p,const Gradients& g,BackwardTile<L>& tile,
    int base,int head,int axis,int line,bool reverse,int path,bool unified,
    const void* grad,OutputLayout layout,LineGrad& total) {
    constexpr int ReplaySpan=BackwardTile<L>::Span;
    constexpr int Sections=(L+ReplaySpan-1)/ReplaySpan;
    Axis a=coefficients(p,head,axis,reverse);
    Matrix* replay=tile.scratch.replay[line];
    Matrix* checkpoints=replay+ReplaySpan;
    Matrix state{};
    for (int t=0;t<(Sections-1)*ReplaySpan;++t) {
        int s=site_at<L>(axis,line,t,reverse);
        state=second_replay<Mode>(p,tile.first[s],state,a,base+s,head,axis,reverse);
        if ((t+1)%ReplaySpan==0) checkpoints[t/ReplaySpan]=state;
    }
    Matrix carry{};
    for (int section=Sections-1;section>=0;--section) {
        const int first=section*ReplaySpan;
        const int end=first+ReplaySpan<L ? first+ReplaySpan : L;
        const Matrix checkpoint=section ? checkpoints[section-1] : Matrix{};
        state=checkpoint;
        for (int t=first;t<end;++t) {
            int s=site_at<L>(axis,line,t,reverse);
            state=second_replay<Mode>(p,tile.first[s],state,a,base+s,head,axis,reverse);
            replay[t-first]=state;
        }
        for (int t=end-1;t>=first;--t) {
            int s=site_at<L>(axis,line,t,reverse);
            Matrix prev=t==first ? checkpoint : replay[t-first-1];
            second_site_adjoint<Mode>(p,g,tile.first[s],prev,replay[t-first],carry,tile.dfirst[s],
                                      total,a,s,base+s,head,axis,reverse,path,unified,grad,layout);
        }
    }
    if (reverse) total.axis={conjugate(total.axis.pole),conjugate(total.axis.weight)};
}

template<int L,int Mode>
TILE_FN void first_adjoint(const Operands& p,const Gradients& g,BackwardTile<L>& tile,
                           int base,int head,int axis,int line,bool reverse) {
    Axis a=coefficients(p,head,axis,reverse);
    Matrix carry{};
    LineGrad total{};
    for (int t=L-1;t>=0;--t) {
        int s=site_at<L>(axis,line,t,reverse), k=base+s;
        Matrix prev=t ? tile.first[site_at<L>(axis,line,t-1,reverse)] : Matrix{};
        Matrix source=p.write[k];
        if constexpr (Mode==0) source=congruence(adjoint(p.basis[head]),source);
        Matrix incoming=tile.dfirst[s]+carry;
        Matrix dwrite;
        if constexpr (StaticFirst<Mode>) {
            carry=hadamard(incoming,conjugate(a.pole));
            dwrite=hadamard(incoming,conjugate(a.weight));
            total.axis=total.axis+Axis{hadamard(incoming,conjugate(prev)),
                                      hadamard(incoming,conjugate(source))};
        } else {
            Matrix f=orient<Mode>(p.frames[k*2+axis],reverse);
            auto d=step_grad<Mode>(a,f,prev,source,incoming);
            carry=d.state;
            dwrite=d.write;
            total.axis=total.axis+d.axis;
            g.frames[k*2+axis]=g.frames[k*2+axis]+orient<Mode>(d.frame,reverse);
        }
        if constexpr (Mode==0) {
            auto basis=congruence_grad(adjoint(p.basis[head]),p.write[k],dwrite);
            total.basis=total.basis+adjoint(basis.frame);
            dwrite=basis.state;
        }
        g.write[k]=g.write[k]+dwrite;
    }
    if (reverse) total.axis={conjugate(total.axis.pole),conjugate(total.axis.weight)};
    tile.scratch.lines[line]=total;
}

template<int L,int Mode>
TILE_FN void reduce(const Gradients& g,const BackwardTile<L>& tile,
                    int item, int axis) {
    Axis poles{};
    Matrix basis{};
    Memory memory{};
    for (int row=0;row<L;++row) {
        poles=poles+tile.scratch.lines[row].axis;
        if constexpr (Mode==0) basis=basis+tile.scratch.lines[row].basis;
        if constexpr (MemoryMode<Mode>) memory=memory+tile.scratch.lines[row].memory;
    }
    g.axes[2*item+axis]=g.axes[2*item+axis]+poles;
    if constexpr (Mode==0) g.basis[item]=g.basis[item]+basis;
    if constexpr (MemoryMode<Mode>) g.memory[item]=g.memory[item]+memory;
}

template<int L,int Mode>
TILE_FN void load_write(const Operands& p,ForwardTile<L*L>& tile,int base,int head,int s) {
    tile.write[s]=p.write[base+s];
    if constexpr (Mode==0) tile.write[s]=congruence(adjoint(p.basis[head]),tile.write[s]);
}
template<int Mode>
TILE_FN void init_grad(const Gradients& g,int k) {
    g.write[k]={}; g.query[k]={};
    if constexpr (!StaticFirst<Mode>) { g.frames[2*k]={}; g.frames[2*k+1]={}; }
    if constexpr (MemoryMode<Mode>)
        for (int j=0;j<4;++j) g.feature[4*k+j]=0;
}
template<int Mode>
TILE_FN void init_sum(const Gradients& g,int item) {
    g.axes[2*item]={}; g.axes[2*item+1]={};
    if constexpr (Mode==0) g.basis[item]={};
    if constexpr (MemoryMode<Mode>) g.memory[item]={};
}

#ifdef __CUDACC__
// The host interpreter runs the identical phases over all logical threads,
// with phase boundaries replacing the CTA barriers.
#define SITES(fn) for (int s=threadIdx.x;s<L*L;s+=blockDim.x) { fn; }
#define LINES(fn) if (threadIdx.x<L) { int line=threadIdx.x; fn; }
#define SECOND_LINES(fn) if (threadIdx.x<2*L) { int line=threadIdx.x%L, direction=threadIdx.x/L; fn; }
#define LEADER(fn) if (threadIdx.x==0) { fn; }
#define BARRIER() __syncthreads()
#else
#define SITES(fn) for (int s=0;s<L*L;++s) { fn; }
#define LINES(fn) for (int line=0;line<L;++line) { fn; }
#define SECOND_LINES(fn) for (int direction=0;direction<2;++direction) for (int line=0;line<L;++line) { fn; }
#define LEADER(fn) fn
#define BARRIER()
#endif

template<int L,int Mode>
TILE_FN void forward(const Operands& p,ForwardTile<L*L>& tile,int item,int head,
                     int axis,bool unified,void* out,OutputLayout layout,Matrix* prepared) {
    int base=item*L*L;
    SITES((load_write<L,Mode>(p,tile,base,head,s)));
    BARRIER();
    for (int branch=0;branch<2;++branch) {
        LINES((first_scan<L,Mode>(p,tile.first,tile.write,base,head,axis,line,branch)));
        BARRIER();
        if constexpr (MemoryMode<Mode>) {
            SITES((prepared[s]=memory_site<TorqueOnly<Mode>,NoTorque<Mode>>(
                tile.first[s],p.feature+4*(base+s),p.memory[head]).frame.matrix));
            BARRIER();
        }
        SECOND_LINES((second_scan<L,Mode>(p,tile,base,head,1-axis,line,direction,
                      path_at(axis,branch,direction),unified,out,layout,prepared)));
        BARRIER();
    }
}

template<int L,int Mode>
TILE_FN void backward(const Operands& p,const Gradients& g,BackwardTile<L>& tile,
                      int item,int head,int axis,bool unified,const void* grad,OutputLayout layout) {
    int base=item*L*L;
    SITES(init_grad<Mode>(g,base+s));
    LEADER(init_sum<Mode>(g,item));
    BARRIER();
    for (int branch=0;branch<2;++branch) {
        LINES((first_scan<L,Mode>(p,tile.first,nullptr,base,head,axis,line,branch)));
        BARRIER();
        for (int direction=0;direction<2;++direction) {
            int path=path_at(axis,branch,direction);
#ifdef __CUDACC__
            LineGrad total{};
            LINES((second_adjoint<L,Mode>(p,g,tile,base,head,1-axis,line,direction,path,unified,grad,layout,total)));
            BARRIER();
            LINES(tile.scratch.lines[line]=total);
#else
            LineGrad partials[L]{};
            LINES((second_adjoint<L,Mode>(p,g,tile,base,head,1-axis,line,direction,path,unified,grad,layout,partials[line])));
            LINES(tile.scratch.lines[line]=partials[line]);
#endif
            BARRIER();
            LEADER((reduce<L,Mode>(g,tile,item,1-axis)));
            BARRIER();
        }
        LINES((first_adjoint<L,Mode>(p,g,tile,base,head,axis,line,branch)));
        BARRIER();
        LEADER((reduce<L,Mode>(g,tile,item,axis)));
        BARRIER();
    }
}
#undef SITES
#undef LINES
#undef SECOND_LINES
#undef LEADER
#undef BARRIER
#undef TILE_FN
}

using namespace late_tile;
#define OPERANDS const Matrix* u,const Spinor* q,const Matrix* f,const Matrix* b,const Axis* a, \
                 const float* x,const Memory* m,int heads,int axis,int unified,int packed,int batch
#define GRADIENTS Matrix* du,Spinor* dq,Matrix* df,Matrix* db,Axis* da,float* dx,Memory* dm
#ifdef __CUDACC__
#define ITEM int item=blockIdx.x;
#define STORAGE __shared__
#define ENTRY extern "C" __global__
#define ADJOINT_BOUNDS __launch_bounds__(32,16)
#else
#define ITEM for (int item=0;item<batch*heads;++item)
#define STORAGE
#define ENTRY extern "C"
#define ADJOINT_BOUNDS
#endif

#define ModeBufferSize(L,M) (MemoryMode<M> ? (L)*(L) : 1)
#define INSTANTIATE(L,M) \
ENTRY void v63_forward_##L##_##M(OPERANDS,void* out) { \
    ITEM { \
        STORAGE ForwardTile<L*L> tile; \
        STORAGE Matrix prepared[ModeBufferSize(L,M)]; \
        forward<L,M>({u,f,b,q,x,a,m},tile,item,item%heads,axis,unified,out,{item,heads,batch,L*L,packed!=0},prepared); \
    } \
} \
ENTRY ADJOINT_BOUNDS void v63_backward_##L##_##M(OPERANDS,const void* grad,GRADIENTS) { \
    ITEM { \
        STORAGE BackwardTile<L> tile; \
        backward<L,M>({u,f,b,q,x,a,m},{du,df,db,dq,dx,da,dm},tile,item,item%heads,axis,unified,grad,{item,heads,batch,L*L,packed!=0}); \
    } \
}

INSTANTIATE(7,0)
INSTANTIATE(7,1)
INSTANTIATE(7,2)
INSTANTIATE(7,3)
INSTANTIATE(7,4)
INSTANTIATE(7,5)
INSTANTIATE(7,6)
INSTANTIATE(7,7)
INSTANTIATE(14,0)
INSTANTIATE(14,1)
INSTANTIATE(14,2)
INSTANTIATE(14,3)
INSTANTIATE(14,4)
INSTANTIATE(14,5)
INSTANTIATE(14,6)
INSTANTIATE(14,7)
