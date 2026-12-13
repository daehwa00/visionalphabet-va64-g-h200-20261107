// Cartesian mixing at the existing normalized-query boundary. The four
// producer directions share one gradient because their mean is the link input.
namespace {
__device__ C rotate_link(C z,float4 w){
    return {__fsub_rn(__fmul_rn(w.z,z.x),__fmul_rn(w.w,z.y)),
            __fadd_rn(__fmul_rn(w.w,z.x),__fmul_rn(w.z,z.y))};
}
template<bool BF> __device__ C mix_mode(C u,C z,float4 w){
    auto v=rotate_link(z,w);
    C mixed={__fadd_rn(__fmul_rn(w.x,u.x),__fmul_rn(w.y,v.x)),
             __fadd_rn(__fmul_rn(w.x,u.y),__fmul_rn(w.y,v.y))};
    return quantize(mixed,BF);
}
template<bool BF> __device__ Query read_pair(const void* raw,int at,int stride){
    if constexpr(BF){
        const auto* data=static_cast<const __nv_bfloat162*>(raw);
        float2 re=__bfloat1622float2(data[at/2]),im=__bfloat1622float2(data[(at+stride)/2]);
        return {{re.x,im.x},{re.y,im.y}};
    } else {
        const auto* data=static_cast<const float2*>(raw);
        float2 re=data[at/2],im=data[(at+stride)/2];
        return {{re.x,im.x},{re.y,im.y}};
    }
}
template<bool BF> __device__ void write_pair(void* raw,int at,int stride,Query v){
    if constexpr(BF){
        auto* data=static_cast<__nv_bfloat162*>(raw);
        data[at/2]=__floats2bfloat162_rn(v.a.x,v.b.x);
        data[(at+stride)/2]=__floats2bfloat162_rn(v.a.y,v.b.y);
    } else {
        auto* data=static_cast<float2*>(raw);
        data[at/2]=make_float2(v.a.x,v.b.x);
        data[(at+stride)/2]=make_float2(v.a.y,v.b.y);
    }
}
template<bool BF> __global__ void link_normalize(const void* raw,const Query* prev,
 const float4* weights,Query* q,float* scale,int count,int heads){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int h=i%heads, stride=2*heads, at=(i/heads)*2*stride+2*h;
    Query z=prev[i],drive=read_pair<BF>(raw,at,stride);
    C a=mix_mode<BF>(drive.a,z.a,weights[2*h]);
    C b=mix_mode<BF>(drive.b,z.b,weights[2*h+1]);
    float ra=hypotf(a.x,a.y),rb=hypotf(b.x,b.y),s=rsqrtf(ra*ra+rb*rb+1.f);
    q[i]={a*s,b*s};scale[i]=s;
}
template<bool BF> __global__ void link_query_adjoint(const void* raw,const Query* prev,
 const float4* weights,const Query* q,const float* scale,const Query* fields,
 void* direct,Query* prev_grad,float4* partial,int count,int heads){
    const int h=threadIdx.x,pixel=8*blockIdx.x+threadIdx.y;
    const int i=pixel*heads+h,stride=2*heads,at=pixel*2*stride+2*h;
    __shared__ float4 tmp[8][32];
    Query z{},g{},gp{},drive{},du{};
    if(i<count){
        Query total{};
        #pragma unroll
        for(int k=0;k<4;k++){
            Query x=fields[k*count+i];total={total.a+x.a,total.b+x.b};
        }
        Query u=q[i];float s=scale[i],dot=u.a.dot(total.a)+u.b.dot(total.b);
        g={quantize((total.a-u.a*dot)*s,BF),quantize((total.b-u.b*dot)*s,BF)};
        z=prev[i];drive=read_pair<BF>(raw,at,stride);
    }
    #pragma unroll
    for(int m=0;m<2;m++){
        float4 dw{};
        if(i<count){
            C v=m?z.b:z.a,up=m?g.b:g.a;
            auto w=weights[2*h+m];C input=m?drive.b:drive.a;
            if(m)du.b=up*w.x;else du.a=up*w.x;
            C gv=up*w.y;
            C carry={w.z*gv.x+w.w*gv.y,w.z*gv.y-w.w*gv.x};
            if(m)gp.b=carry;else gp.a=carry;
            dw=make_float4(up.dot(input),up.dot(rotate_link(v,w)),gv.dot(v),gv.dot(v.perp()));
        }
        tmp[threadIdx.y][h]=dw;
        __syncthreads();
        if(threadIdx.y==0){
            for(int k=1;k<8;k++){
                float4 b=tmp[k][h];dw.x+=b.x;dw.y+=b.y;dw.z+=b.z;dw.w+=b.w;
            }
            partial[(blockIdx.x*heads+h)*2+m]=dw;
        }
        __syncthreads();
    }
    if(i<count){prev_grad[i]=gp;write_pair<BF>(direct,at,stride,du);}
}
}
extern "C" int alphabet_v103_link(const void* raw,const void* prev,const void* weights,
 void* q,void* scale,const void* fields,void* direct,void* gz,void* partial,int count,int heads,int bf,cudaStream_t stream){
    if(heads!=32||count<=0||count%heads)return cudaErrorInvalidValue;
    if(fields){
        dim3 grid((count/heads+7)/8),block(32,8);
        #define LAUNCH(BF) link_query_adjoint<BF><<<grid,block,0,stream>>>(raw,(const Query*)prev,(const float4*)weights,(const Query*)q,(const float*)scale,(const Query*)fields,direct,(Query*)gz,(float4*)partial,count,heads)
        if(bf){LAUNCH(true);}else{LAUNCH(false);}
        #undef LAUNCH
    }else{
        #define LAUNCH(BF) link_normalize<BF><<<(count+255)/256,256,0,stream>>>(raw,(const Query*)prev,(const float4*)weights,(Query*)q,(float*)scale,count,heads)
        if(bf){LAUNCH(true);}else{LAUNCH(false);}
        #undef LAUNCH
    }
    return cudaGetLastError();
}
