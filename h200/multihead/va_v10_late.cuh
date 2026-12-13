// Fused coherent observation over eight independently scanned moment entries.
namespace {

using C = Vec<float>;

#ifdef VA_V10_SERIAL_ONLY
struct alignas(16) Query {
#else
struct Query {
#endif
    C a, b;
};

__device__ C entry_value(Query query, int index) {
    const auto [a, b] = query;
    switch (index) {
        case 0: return a.conj() * 0.5f;
        case 1: return b.conj() * 0.5f;
        case 2: return a * 0.5f;
        case 3: return {0.5f * a.dot(a), 0};
        case 4: return (mul(a,b.conj())) * 0.5f;
        case 5: return b * 0.5f;
        case 6: return (mul(a.conj(),b)) * 0.5f;
        default: return {0.5f * b.dot(b), 0};
    }
}

__device__ Query entry_adjoint(Query query, C delta, int index) {
    const auto [a, b] = query;
    const auto half = delta * 0.5f;
    switch (index) {
        case 0: return {half.conj(), {}};
        case 1: return {{}, half.conj()};
        case 2: return {half, {}};
        case 3: return {a * delta.x, {}};
        case 4: return {mul(half,b), mul(half.conj(),a)};
        case 5: return {{}, half};
        case 6: return {mul(half.conj(),b), mul(half,a)};
        default: return {{}, b * delta.x};
    }
}

struct LatePole { C x,y,wx,wy; };

struct LateArgs {
    const Query* input;
    const LatePole* poles;
    const Control<float>* controls;
    void* output;
    const void* upstream;
    Query* grad_input;
    LatePole* grad_poles;
    Control<float>* grad_controls;
    int heads;
    bool bf16, promote;
};

__device__ float round_scalar(float value, bool bf16) {
    return bf16 ? __bfloat162float(__float2bfloat16(value)) : value;
}

__device__ C quantize(C value,bool bf16) {
    return {round_scalar(value.x,bf16),round_scalar(value.y,bf16)};
}

__device__ C read_observed(const LateArgs& a, int at) {
    if (a.bf16) {
        auto* buffer = static_cast<const __nv_bfloat16*>(a.upstream);
        return {__bfloat162float(buffer[at]), __bfloat162float(buffer[at+a.heads])};
    }
    auto* buffer = static_cast<const float*>(a.upstream);
    return {buffer[at], buffer[at+a.heads]};
}

__device__ void write_observed(const LateArgs& a, int at, C value) {
    if (a.bf16) {
        auto* buffer = static_cast<__nv_bfloat16*>(a.output);
        buffer[at] = __float2bfloat16(value.x);
        buffer[at+a.heads] = __float2bfloat16(value.y);
    } else {
        auto* buffer = static_cast<float*>(a.output);
        buffer[at] = value.x;
        buffer[at+a.heads] = value.y;
    }
}

__device__ int observation_index(int row, int pixel, int q, int head, int pixels, int heads) {
    const int path = (q == 1 || q == 2) ? 3 - q : q;
    return ((row * pixels + pixel) * 4 + path) * 2 * heads + head;
}

__device__ void observe_query(Query query, bool bf16, C (&v)[3], float& norm) {
    constexpr float isqrt2 = 0.7071067811865475f;
    const C a = query.a * isqrt2;
    const C b = query.b * isqrt2;
    v[0] = {round_scalar(isqrt2, bf16), 0};
    v[1] = quantize(a, bf16);
    v[2] = quantize(b, bf16);
    norm = round_scalar(isqrt2 * isqrt2 + a.dot(a) + b.dot(b), bf16);
}

__device__ C observed_product(C z, C v, bool bf16) {
    return quantize({round_scalar(z.x * v.x, bf16) - round_scalar(z.y * v.y, bf16),
                     round_scalar(z.x * v.y, bf16) + round_scalar(z.y * v.x, bf16)}, bf16);
}

__device__ C late_local_adjoint(const LateArgs& a, C state, Query source, int pixel,
                               int q, int entry, int head, int pixels, C& dv) {
    constexpr float isqrt2 = 0.7071067811865475f;
    const int i = (entry + 1) / 3;
    const int j = (entry + 1) % 3;
    const auto up = read_observed(a, observation_index(i, pixel, q, head, pixels, a.heads));
    const C choice=j==0?C{round_scalar(isqrt2,a.bf16),0}:quantize((j==1?source.a:source.b)*isqrt2,a.bf16);
    const C scaled = quantize(up * 2.f, a.bf16);
    C g = mul(scaled,choice.conj());
    if (entry == 4)
        g = g + read_observed(a, observation_index(3, pixel, q, head, pixels, a.heads));
    if (j > 0) {
        dv = quantize(mul(quantize(state,a.bf16).conj(),scaled),a.bf16)*isqrt2;
    }
    return quantize(g, a.bf16);
}

__device__ Query norm_adjoint(const LateArgs& a, Query source, int pixel, int q, int head, int pixels) {
    constexpr float isqrt2 = 0.7071067811865475f;
    C v[3];
    float norm;
    observe_query(source, a.bf16, v, norm);
    float dn = 0;
    C dv[2]{};
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const auto gy = read_observed(a, observation_index(k,pixel,q,head,pixels,a.heads));
        dn -= gy.dot(v[k]);
        if (k > 0) dv[k-1] = quantize(gy * (-norm), a.bf16) * isqrt2;
    }
    dn = round_scalar(dn, a.bf16);
    return {dv[0] + source.a * dn, dv[1] + source.b * dn};
}

__device__ bool first_coordinate(int entry) {
    return entry == 0 || entry == 2 || entry == 3 || entry == 4 || entry == 6;
}


#ifndef VA_V10_SERIAL_ONLY
template<int N,bool Active,bool Back,bool BF16>
__global__ __launch_bounds__(256,3) void associative_late(LateArgs a,int batch) {
    constexpr int W=N==7?8:16;
    constexpr int Lines=32/W, Cells=N*N;
    const int entry=threadIdx.x/32, axis=threadIdx.x%32/W, site=threadIdx.x%W;
    const int q=blockIdx.y, head=blockIdx.x%a.heads, image=blockIdx.x/a.heads;
    const int lane=head*8+entry;
    a.bf16=BF16;
    const auto pole=a.poles[4*lane+q];
    const auto ctrl=Active?a.controls[lane]:Control<float>{};
    const Frame<float> phase{{cosf(ctrl.phi),sinf(ctrl.phi)},cosf(ctrl.d),sinf(ctrl.d)};
    const float strength=magnitude(Vec<float>{ctrl.b,ctrl.d});
    const auto px=decay(pole.x),py=decay(pole.y);
    const int pixels=batch*Cells;
    __shared__ C shared[(Back?18:8)*Cells];
    __shared__ Query source[Cells];
    for (int t=threadIdx.x;t<Cells;t+=blockDim.x) {
        const int r=t/N,c=t%N;
        const int y=q&2?N-1-r:r, x=q&1?N-1-c:c;
        source[t]=a.input[((image*a.heads+head)*N+y)*N+x];
    }
    __syncthreads();
    C* tile=shared+entry*Cells;
    C* delta=Back?shared+(8+entry)*Cells:nullptr;
    C* second=Back?shared+(16+int(entry==6))*Cells:nullptr;
    for (int base=0;base<N;base+=Lines) {
        const int row=base+axis;
        const bool valid=site<N && row<N;
        Pair<float> item{};
        if (valid) {
            const auto query=source[row*N+site];
            const C u=entry_value(query,entry);
            item=step<Active>(u,px,pole.wx,ctrl,phase);
        }
        const C state=prefix<W,false>(item,(Pair<float>*)nullptr).c;
        if (valid) tile[row*N+site]=state;
    }
    __syncthreads();

    C gx{}, gy{},gwx{},gwy{};
    Control<float> gc{};
    for (int base=0;base<N;base+=Lines) {
        const int col=base+axis;
        const bool valid=site<N && col<N;
        Pair<float> item{};
        size_t at=0;
        Query query{};
        C u{};
        if (valid) {
            at=physical<N>(image,site,col,q,head,a.heads);
            query=source[site*N+col];
            u=entry_value(query,entry);
            u=tile[site*N+col];
            item=step<Active>(u,py,pole.wy,ctrl,phase);
        }
        const C state=prefix<W,false>(item,(Pair<float>*)nullptr).c;
        if constexpr (Back) {
            Mat<float> next;
            C previous,dv{},seed{};
            neighbors<W>(item.a,state,next,previous,(Pair<float>*)nullptr);
            if (valid)
                seed=late_local_adjoint(a,state,query,at/a.heads,q,entry,head,pixels,dv);
            const C g=prefix<W,true>(Pair<float>{next.transpose(),seed},(Pair<float>*)nullptr).c;
            if (valid) {
                const auto du=step_vjp<Active>(u,py,pole.wy,ctrl,phase,previous,g,gy,gwy,gc);
                Query dq{};
                const int column=(entry+1)%3;
                if (column==1) dq.a=dq.a+dv;
                if (column==2) dq.b=dq.b+dv;
                const int index=site*N+col;
                tile[index]=du;
                delta[index]=first_coordinate(entry)?dq.a:dq.b;
                if (entry==4 || entry==6) second[index]=dq.b;
            }
        } else {
            if (valid) tile[site*N+col]=state;
        }
    }
    __syncthreads();

    if constexpr (!Back) {
        for (int t=threadIdx.x;t<4*Cells;t+=blockDim.x) {
            const int out=t%4, index=t/4, r=index/N,c=index%N;
            const auto at=physical<N>(image,r,c,q,head,a.heads);
            C value{};
            if (out==3) {
                value=quantize(shared[4*Cells+index],BF16);
            } else {
                C v[3];
                float norm;
                observe_query(source[index],BF16,v,norm);
                #pragma unroll
                for (int j=0;j<3;++j) {
                    const int e=out*3+j-1;
                    if (e>=0) value=value+observed_product(quantize(shared[e*Cells+index],BF16),v[j],BF16);
                }
                value=quantize(value,BF16 && !a.promote)*2.f-quantize(v[out]*norm,BF16);
            }
            write_observed(a,observation_index(out,at/a.heads,q,head,pixels,a.heads),value);
        }
    } else {
        for (int base=0;base<N;base+=Lines) {
            const int row=base+axis, index=row*N+site;
            const bool valid=row<N && site<N;
            Pair<float> item{};
            Query query{};
            C u{},dy{};
            if (valid) {
                query=source[row*N+site];
                u=entry_value(query,entry);
                dy=tile[index];
                item=step<Active>(u,px,pole.wx,ctrl,phase);
            }
            const C state=prefix<W,false>(item,(Pair<float>*)nullptr).c;
            Mat<float> next;
            C previous;
            neighbors<W>(item.a,state,next,previous,(Pair<float>*)nullptr);
            const C g=prefix<W,true>(Pair<float>{next.transpose(),dy},(Pair<float>*)nullptr).c;
            if (valid) {
                const auto du=step_vjp<Active>(u,px,pole.wx,ctrl,phase,previous,g,gx,gwx,gc);
                const auto dq=entry_adjoint(query,du,entry);
                delta[index]=delta[index]+(first_coordinate(entry)?dq.a:dq.b);
                if (entry==4 || entry==6) second[index]=second[index]+dq.b;
            }
        }
        __syncthreads();
        for (int t=threadIdx.x;t<Cells;t+=blockDim.x) {
            const auto at=physical<N>(image,t/N,t%N,q,head,a.heads);
            Query dq{};
            #pragma unroll
            for (int k=0;k<8;++k) {
                const C local=shared[(8+k)*Cells+t];
                if (first_coordinate(k)) dq.a=dq.a+local;
                else dq.b=dq.b+local;
            }
            dq.b=dq.b+shared[16*Cells+t]+shared[17*Cells+t];
            auto offset=norm_adjoint(a,source[t],at/a.heads,q,head,pixels);
            const int r=t/N,c=t%N;
            const int y=q&2?N-1-r:r, x=q&1?N-1-c:c;
            const int dst=((image*a.heads+head)*N+y)*N+x;
            add(&a.grad_input[dst].a,dq.a+offset.a);
            add(&a.grad_input[dst].b,dq.b+offset.b);
        }
        auto* dp=a.grad_poles+4*lane+q;
        add_reduced(&dp->x,gx);
        add_reduced(&dp->y,gy);
        add_reduced(&dp->wx,gwx);
        add_reduced(&dp->wy,gwy);
        if constexpr (Active) {
            auto* g=a.grad_controls+lane;
            add_reduced(&g->b,gc.b);
            add_reduced(&g->d,gc.d);
            add_reduced(&g->phi,gc.phi);
            add_reduced(&g->tau,gc.tau);
        }
    }
}

template<int N,bool Active,bool Back>
cudaError_t launch_late(LateArgs a,int batch,cudaStream_t stream) {
    const dim3 blocks(batch*a.heads,4);
    static const bool configured=[](){
        cudaFuncSetAttribute(associative_late<N,Active,Back,true>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
        cudaFuncSetAttribute(associative_late<N,Active,Back,false>,cudaFuncAttributePreferredSharedMemoryCarveout,100);
        return true;}();
    (void)configured;
    if (a.bf16) associative_late<N,Active,Back,true><<<blocks,256,0,stream>>>(a,batch);
    else associative_late<N,Active,Back,false><<<blocks,256,0,stream>>>(a,batch);
    return cudaGetLastError();
}

template<int N>
cudaError_t dispatch_late(LateArgs a,int batch,bool active,cudaStream_t stream) {
    if (a.upstream) return active?launch_late<N,true,true>(a,batch,stream):launch_late<N,false,true>(a,batch,stream);
    return active?launch_late<N,true,false>(a,batch,stream):launch_late<N,false,false>(a,batch,stream);
}

} // namespace

extern "C" int alphabet_v10_late(const void* input,const void* poles,const void* controls,void* output,
    const void* upstream,void* gd,void* gp,void* gc,int b,int n,int heads,int active,int bf16,
    int promote,cudaStream_t stream) {
    LateArgs a{static_cast<const Query*>(input),static_cast<const LatePole*>(poles),
               static_cast<const Control<float>*>(controls),output,upstream,static_cast<Query*>(gd),
               static_cast<LatePole*>(gp),static_cast<Control<float>*>(gc),heads,bool(bf16),bool(promote)};
    if (n==7) return dispatch_late<7>(a,b,active,stream);
    if (n==14) return dispatch_late<14>(a,b,active,stream);
    return cudaErrorInvalidValue;
}

#else
} // namespace
#endif
