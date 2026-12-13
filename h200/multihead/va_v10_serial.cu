#define VA_V10_SERIAL_ONLY
#include "va_v10_quadrature.cu"
namespace {
// Prefer two warp groups when one line of float2 state fits in 16 KiB.
// Other pole counts use the generic strided implementation.
template<int N>
constexpr int line_lanes = N * 64 * sizeof(float2) <= 16 * 1024 ? 64 : 32;

template<bool Active,class T>
__device__ Vec<T> serial_vjp(Vec<T> u,Decay<T> pole,Vec<T> w,Control<T> p,Frame<T> phase,
                         Vec<T> previous,Vec<T> g,Vec<T>& dz,Vec<T>& dw,Control<T>& dp,Vec<T>& prior) {
    auto c=coupling(u,p,phase); auto a=mul(pole.alpha,previous),b=mul(w,u);
    T vg=c.v.dot(g),va=c.v.dot(a),vb=c.v.dot(b),gkc=vg*va,gkd=vg*vb;
    auto gv=(g*va+a*vg)*c.kc+(g*vb+b*vg)*c.kd;
    T r2=c.v.dot(c.v);
    T gm=c.scale*(-c.cm*gkc-c.sm*gkd);
    T gs=-c.sm*gkc+c.cm*gkd;
    const T inv_den=T(1)/c.den;
    const T diff=p.b-p.d, diff_over_den=diff*inv_den;
    const T gs_sinc=gs*c.sinc;
    const T gh=gm+gs*diff_over_den*c.dsinc;
    const T gd=(gs_sinc+T(.5)*gh*r2)*inv_den;
    const T gr=(T(.005)*gh-gs_sinc)*diff_over_den*inv_den;
    dp.b+=gd; dp.d+=-phase.s2*g.dot(a)+phase.c2*g.dot(b)+gm-gd;
    dp.phi+=gv.dot(c.v.perp());
    auto ga=g*c.c2+c.v*(c.kc*vg),gb=g*c.s2+c.v*(c.kd*vg); prior=mul(pole.alpha.conj(),ga);
    dz=dz+mul(previous.conj(),ga); dw=dw+mul(u.conj(),gb);
    return mul(phase.conj(),gv+c.v*(T(2)*gr))+mul(w.conj(),gb);
}


__device__ C observed_product_packed(C z, C v, bool bf16) {
    if(bf16){
        auto a=__hmul2(__float2bfloat162_rn(z.x),__floats2bfloat162_rn(v.x,v.y));
        auto b=__hmul2(__float2bfloat162_rn(z.y),__floats2bfloat162_rn(v.y,v.x));
        auto signed_b=__halves2bfloat162(__low2bfloat16(__hneg2(b)),__high2bfloat16(b));
        auto result=__bfloat1622float2(__hadd2(a,signed_b));return {result.x,result.y};
    }

    const C a=quantize({z.x*v.x,z.x*v.y},bf16),b=quantize({z.y*v.y,z.y*v.x},bf16);
    return quantize({a.x-b.x,a.y+b.y},bf16);
}

__device__ C operator*(C a,C b){return mul(a,b);}
struct EarlyReadout {
    C anchor[4], anti[4], vacuum, matrix[4][4];
};

template<bool Crop>
__device__ C quadratic(const EarlyReadout& ep, const C (&z)[4]) {
    C rows[4]{};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) rows[i] = rows[i] + ep.matrix[i][j] * z[j];
        rows[i] = z[i].conj() * rows[i];
    }
    return (rows[0] + rows[Crop ? 1 : 2]) + (rows[Crop ? 2 : 1] + rows[3]);
}

template<bool Crop>
__device__ float inverse_rms(const C (&z)[4]) {
    const int p = Crop ? 1 : 2;
    const int q = Crop ? 2 : 1;
    return rsqrtf(0.25f * ((z[0].dot(z[0]) + z[p].dot(z[p])) +
                            (z[q].dot(z[q]) + z[3].dot(z[3]))) + 1e-6f);
}

struct EarlyPartial {
    C anchor, anti, vacuum, matrix[4];
};

template<bool Crop>
__device__ C readout_adjoint(const EarlyReadout& ep, const C (&u)[4], const C (&z)[4],
                             C upstream, int q, EarlyPartial& grad) {
    const float inv = inverse_rms<Crop>(z);
    const C dq = upstream * inv;
    C dz = z[q] * (-0.25f * inv * inv * dq.dot(quadratic<Crop>(ep, z)));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        dz = dz + ep.matrix[q][j] * z[j] * dq.conj()
                + ep.matrix[j][q].conj() * z[j] * dq;
        grad.matrix[j] = grad.matrix[j] + z[q] * z[j].conj() * dq;
    }
    grad.anchor = grad.anchor + u[q] * upstream.conj();
    grad.anti = grad.anti + (u[q] * upstream).conj();
    if (q == 0) grad.vacuum = grad.vacuum + upstream;
    return dz
           + ep.anchor[q] * upstream + (ep.anti[q] * upstream).conj();
}


template<bool Crop>
__device__ C readout_adjoint_cached(const EarlyReadout& ep, const C (&u)[4], const C (&z)[4],
                             C upstream, int q, EarlyPartial& grad,float inv,C quad) {
    const C dq = upstream * inv;
    C dz = z[q] * (-0.25f * inv * inv * dq.dot(quad));
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const C upper=ep.matrix[q][j],lower=ep.matrix[j][q];
        C coefficient{(upper.x+lower.x)*dq.x+(upper.y+lower.y)*dq.y,
                      (upper.y-lower.y)*dq.x+(lower.x-upper.x)*dq.y};
        dz=dz+coefficient*z[j];
        grad.matrix[j] = grad.matrix[j] + z[q] * z[j].conj() * dq;
    }
    grad.anchor = grad.anchor + u[q] * upstream.conj();
    grad.anti = grad.anti + (u[q] * upstream).conj();
    if (q == 0) grad.vacuum = grad.vacuum + upstream;
    return dz
           + ep.anchor[q] * upstream + (ep.anti[q] * upstream).conj();
}


} // namespace
#include "va_v103_link.cuh"
namespace {
struct SerialArgs {
 const void* input; const Pole<float>* poles; const Control<float>* controls;
 const float* inverse; void* output; C *x,*y; const void* upstream;
 void* gd; Pole<float>* gp; Control<float>* gc; float* partial; C* dx;
 int batch,lanes; bool bf16,crop,promote;
 // On a linked horizontal reverse sweep, output and y hold the raw
 // drive and predecessor. ep and epartial hold link weights and dz.
 const EarlyReadout* ep; EarlyReadout* gep; float* epartial; void* field_grad; bool paired;bool packed;bool compact;bool export_carry,linked;
};
template<int N> __device__ int state_index(SerialArgs a,int q,int image,int row,int col,int lane){
 return ((((int)q*a.batch+image)*N+row)*N+col)*a.lanes+lane;
}
template<int N> __device__ int x_index(SerialArgs a,int q,int image,int row,int col,int lane){
 if(a.paired){if(q&2)row=N-1-row;q&=1;}return state_index<N>(a,q,image,row,col,lane);
}
template<int N> __device__ int y_index(SerialArgs a,int q,int image,int row,int col,int lane){
 int m=a.crop?N/2:N;
 if(N%2==0 && a.crop && a.ep && a.bf16 && a.lanes==line_lanes<N>)
   return ((((int)q*a.batch+image)*m+row/2)*m+col/2)*a.lanes+lane;
 return ((((int)q*a.batch+image)*N+row)*m+(a.crop?col/2:col))*a.lanes+lane;
}
// Retain the already-rounded readout values in the first half of
// the tape. The next quarter holds FP32 states after each fourth row.
// The paired vertical adjoint reconstructs the intervening states.
template<int N> __host__ __device__ bool checkpointed(SerialArgs a){
 return N%4==0 && !a.crop && a.ep && a.bf16 && a.paired && a.compact && a.lanes==line_lanes<N>;
}
template<int N> __device__ int checkpoint_index(SerialArgs a,int q,int image,int row,int col,int lane){
 int offset=2*a.batch*N*N*a.lanes;
 return offset+((((int)q*a.batch+image)*(N/4)+row/4)*N+col)*a.lanes+lane;
}
// Select moment coordinates without a divergent switch in each subgroup.
// Evaluate the two mixed products in the original operand order.
__device__ C moment_value(Query query,int i){
 const C a=query.a,b=query.b;
 const bool cross=i==4||i==6, diagonal=i==3||i==7;
 const C base=(i==1||i==5||i==7)?b:a;
 const C product=mul(i==6?a.conj():a,i==4?b.conj():b);
 const C single=i<2?base.conj():base;
 const C z=diagonal?C{base.dot(base),0.f}:single;
 return (cross?product:z)*.5f;
}
__device__ Query moment_adjoint(Query query,C delta,int i){
 const C half=delta*.5f;
 const C da=mul(i==6?half.conj():half,query.b);
 const C db=mul(i==4?half.conj():half,query.a);
 const C single=i<2?half.conj():half;
 const C a=i==3?query.a*delta.x:((i==0||i==2)?single:C{});
 const C b=i==7?query.b*delta.x:((i==1||i==5)?single:C{});
 const bool cross=i==4||i==6;
 return {cross?da:a,cross?db:b};
}
template<int N,bool Late> __device__ C serial_input(SerialArgs a,int image,int row,int col,int q,int lane){
 const int y=q&2?N-1-row:row,x=q&1?N-1-col:col;
 if constexpr(Late) return moment_value(((const Query*)a.input)[((image*N+y)*N+x)*(a.lanes/8)+lane/8],lane%8);
 int at=((int(image)*N+y)*N+x)*2*a.lanes+lane;
 return a.bf16?load_field<float,__nv_bfloat16>(a.input,at,a.lanes):load_field<float,float>(a.input,at,a.lanes);
}
__device__ C next_serial(C u,C state,C z,C w,Control<float> ctrl,Frame<float> phase){
 auto c = coupling(u,ctrl,phase);
 return carry(c,mul(z,state)) + drive(c,mul(w,u));
}
__device__ C subgroup(C z,int index){return {__shfl_sync(__activemask(),z.x,index,8),__shfl_sync(__activemask(),z.y,index,8)};}
// Exchange a pair of BF16 storage values with one shuffle. Keep the
// full-width path for unrounded inputs and all arithmetic in float.
template<bool BF16> __device__ C plane_shuffle(C value,int source){
 if constexpr(BF16){
  auto pair=__floats2bfloat162_rn(value.x,value.y);
  auto result=__bfloat1622float2(__shfl_sync(__activemask(),pair,source,8));
  return {result.x,result.y};
 }else return subgroup(value,source);
}
__device__ Query query_sum(Query g){
 #pragma unroll
 for(int i=4;i;i/=2){
  const unsigned mask=__activemask();
  g.a.x+=__shfl_xor_sync(mask,g.a.x,i,8);
  g.a.y+=__shfl_xor_sync(mask,g.a.y,i,8);
  g.b.x+=__shfl_xor_sync(mask,g.b.x,i,8);
  g.b.y+=__shfl_xor_sync(mask,g.b.y,i,8);
 }
 return g;
}
__device__ void add_query(Query* p,Query g){add(&p->a,g.a);add(&p->b,g.b);}
template<int N,bool Late,bool Y,bool BF16,bool Fixed=false>
__global__ __launch_bounds__(128) void serial_forward(SerialArgs a){
 // Traverse the producer's last tiles first for cache reuse.
 const unsigned block=(Late && !Y)?blockIdx.x:gridDim.x-1-blockIdx.x;

 if constexpr(Fixed){
   a.lanes = Late ? 256 : line_lanes<N>;
   a.paired = true;
   a.bf16 = true;
   if constexpr(Late){a.crop=false;a.promote=true;}
 }

 int linearBlock,direction;
 if constexpr(Y){linearBlock=block/4;int d=block%4;direction=(d%2)*2+d/2;}
 else if(a.paired){linearBlock=block/2;direction=block%2;}
 else{linearBlock=block/4;int d=block%4;direction=(d%2)*2+d/2;}

 if constexpr(Late)a.bf16=BF16;
 const int t=linearBlock*blockDim.x+threadIdx.x,lane=t%a.lanes,line=t/a.lanes;
 if(line>=a.batch*N)return;
 const int image=line/N,q=direction;
 // Schedule mirrored columns together so the four paths reuse each physical query.
 const int fixed=Fixed && Late && Y && (q&1)?N-1-line%N:line%N;
 if constexpr(Y&&!Late)if(a.crop&&!(fixed&1))return;
 const auto p=a.poles[lane*4+q]; const auto ctrl=a.controls[lane];
 const Frame<float> phase{{cosf(ctrl.phi),sinf(ctrl.phi)},cosf(ctrl.d),sinf(ctrl.d)};
 C state{};
 constexpr int ForwardUnroll=Fixed && Late && N%2==0 ? 2 : 1;
 #pragma unroll ForwardUnroll
 for(int step=0;step<N;step++){
  int row=Y?step:fixed,col=Y?fixed:step;int at=state_index<N>(a,q,image,row,col,lane);
  C u=Y?a.x[x_index<N>(a,q,image,row,col,lane)]:serial_input<N,Late>(a,image,row,col,q,lane);
  state=next_serial(u,state,Y?p.y:p.x,Y?p.wy:p.wx,ctrl,phase);
  if constexpr(Y){if constexpr(!Late || N>14)a.y[y_index<N>(a,q,image,row,col,lane)]=state;}else a.x[at]=state;
  if constexpr(Y&&Late){
   int pixel=(int)(physical<N>(image,row,col,q,0,1)),head=lane/8,entry=lane%8;
   LateArgs la{};la.heads=a.lanes/8;la.bf16=a.bf16;la.promote=a.promote;la.output=a.output;
   Query query=((const Query*)a.input)[pixel*la.heads+head]; C v[3];float norm;observe_query(query,a.bf16,v,norm);
   int out=entry%4;C result{};
   // Eight nontrivial entries per query. Form each product once, then
   // gather the three consecutive columns in their original reduction order.
   C product=observed_product_packed(quantize(state,a.bf16),v[(entry+1)%3],a.bf16);
   #pragma unroll
   for(int j=0;j<3;j++){
    int ix=out*3+j-1;
    C term=subgroup(product,(ix+8)%8);
    if(ix>=0&&out<3)result=quantize(result+term,a.bf16&&!a.promote);
   }
   C tail=subgroup(state,4);
   if(out<3)result=result*2.f-quantize(v[out]*norm,a.bf16);else result=tail;
   if(entry<4)write_observed(la,observation_index(out,pixel,q,head,a.batch*N*N,la.heads),result);
  }
  if constexpr(Y&&!Late){
   int m=a.crop?N/2:N;
   if(!a.ep && (!a.crop||((row&1)&&(col&1)))){
    int r=a.crop?row/2:row,c=a.crop?col/2:col;
    int yy=q&2?m-1-r:r,xx=q&1?m-1-c:c,path=a.crop?q:((q==1||q==2)?3-q:q);
    float factor=a.inverse[((yy*m+xx)*a.lanes+lane)*4+q];
    int dst=(((int(image)*m+yy)*m+xx)*4+path)*2*a.lanes+lane;
    if(a.bf16)store_field<float,__nv_bfloat16>(a.output,dst,a.lanes,state*factor);
    else store_field<float,float>(a.output,dst,a.lanes,state*factor);
   }
  }
 }
}
// One CTA owns four heads in one physical column. A warp computes each
// orientation, preserving the serial scan order; the tile exchanges just
// the two coherent entries needed by the successor.
template<int N,bool BF> __global__ void serial_export(SerialArgs a){
    __shared__ C tape[4][N][8];
    const int tiles=a.lanes/32,tile=blockIdx.x%tiles,line=blockIdx.x/tiles;
    const int image=line/N,col=line%N,q=threadIdx.x/32,lane=tile*32+threadIdx.x%32;
    const int logical_col=(q&1)?N-1-col:col,head=lane/8,entry=lane%8;
    const auto pole=a.poles[lane*4+q];const auto control=a.controls[lane];
    const Frame<float> phase{{cosf(control.phi),sinf(control.phi)},cosf(control.d),sinf(control.d)};
    const int pixels=a.batch*N*N,heads=a.lanes/8;
    LateArgs la{};la.heads=heads;la.bf16=BF;la.promote=a.promote;la.output=a.output;
    C state{};
    #pragma unroll 1
    for(int step=0;step<N;step++){
        const int row=(q&2)?N-1-step:step,pixel=(image*N+row)*N+col;
        const C input=a.x[x_index<N>(a,q,image,step,logical_col,lane)];
        state=next_serial(input,state,pole.y,pole.wy,control,phase);
        if constexpr(N>14)a.y[y_index<N>(a,q,image,step,logical_col,lane)]=state;
        if(entry==2||entry==5)tape[q][row][2*(head%4)+(entry==5)]=state;
        Query query=((const Query*)a.input)[pixel*heads+head];C v[3];float norm;
        observe_query(query,BF,v,norm);C result{};int out=entry%4;
        C product=observed_product_packed(quantize(state,BF),v[(entry+1)%3],BF);
        #pragma unroll
        for(int k=0;k<3;k++){
            int ix=out*3+k-1; C term=subgroup(product,(ix+8)%8);
            if(ix>=0&&out<3)result=quantize(result+term,BF&&!a.promote);
        }
        C tail=subgroup(state,4);
        result=out<3?result*2.f-quantize(v[out]*norm,BF):tail;
        if(entry<4)write_observed(la,observation_index(out,pixel,q,head,pixels,heads),result);
    }
    __syncthreads();
    auto* output=N>14?reinterpret_cast<C*>(a.epartial):a.y;
    for(int t=threadIdx.x;t<N*8;t+=blockDim.x){
        int row=t/8,k=t%8,pixel=(image*N+row)*N+col;
        output[pixel*heads*2+tile*8+k]=((tape[0][row][k]+tape[1][row][k])+
            (tape[2][row][k]+tape[3][row][k]))*.25f;
    }
}
template<int N,bool Late,bool Y,bool BF16,bool Tiled=false,bool Fixed=false,int Export=-1>
__device__ __forceinline__ void reverse_axis(SerialArgs a){
 // Traverse the producer's last tiles first for cache reuse.
 const unsigned block=Y?blockIdx.x:gridDim.x-1-blockIdx.x;

 if constexpr(Fixed){
   a.lanes = Late ? 256 : line_lanes<N>;
   a.paired = true;
   a.bf16 = true;
   if constexpr(Late){a.crop=false;a.promote=true;}
 }

 int linearBlock,direction;
 if constexpr(Y){linearBlock=block/4;int d=block%4;direction=(d%2)*2+d/2;}
 else if(a.paired){linearBlock=block/2;direction=block%2;}
 else{linearBlock=block/4;int d=block%4;direction=(d%2)*2+d/2;}

 if constexpr(Late)a.bf16=BF16;
 int t=linearBlock*blockDim.x+threadIdx.x,lane=t%a.lanes,line=t/a.lanes;
 if constexpr(Tiled){int tiles=a.lanes/32;lane=(linearBlock%tiles)*32+threadIdx.x%32;line=(linearBlock/tiles)*4+threadIdx.x/32;}
 constexpr bool Fold=Fixed && Tiled && (Late ? N<=14 : N%2==0 && N>=28);
 constexpr bool Horizontal=Fixed && Tiled && !Late && !Y && (N%2==0);
 constexpr bool QueryPair=Fixed && Tiled && Late && N<=14 && N%2==0 && !Y;
 if constexpr(Horizontal || QueryPair){
  direction=(threadIdx.x/16)%2;
  lane=(block%(a.lanes/16))*16+threadIdx.x%16;
  line=(block/(a.lanes/16))*4+threadIdx.x/32;
 }
 if constexpr(Fold && Y){
  direction=block%2+2*((threadIdx.x/16)%2);
  lane=((block/2)%(a.lanes/16))*16+threadIdx.x%16;
  line=(block/(a.lanes/8))*4+threadIdx.x/32;
 }
 if constexpr(Fixed && !Late && Y && Tiled) {
  if(a.crop){
   // Place both active lines in each half-CTA, retaining two partial rows.
   line=(Fold?block/(a.lanes/8):linearBlock/(a.lanes/32))*8+2*(threadIdx.x/32)+1;
  }
 }
 if(line>=a.batch*N)return;
 int image=line/N,fixed=line%N,q=direction;
 const bool active=!(Y&&!Late&&a.crop&&!(fixed&1));if constexpr(!Tiled)if(!active)return;
 auto p=a.poles[lane*4+q];auto ctrl=a.controls[lane];
 Frame<float> phase{{cosf(ctrl.phi),sinf(ctrl.phi)},cosf(ctrl.d),sinf(ctrl.d)};
 C prior{},gz{},gw{};Control<float> gc{};
 // The two half-warps read one copy of each gradient.
 __shared__ C shared_link[Export==1?N*16:1];
 if constexpr(Export==1){
  #pragma unroll
  for(int j=threadIdx.x;j<N*16;j+=128){
   int l=(line/4)*4+(j%16)/4;
   int column=(q&1)?N-1-l%N:l%N;
   int pix=(l/N*N+j/16)*N+column;
   shared_link[j]=reinterpret_cast<const C*>(a.gep)[pix*64+(lane/16)*4+j%4]*.25f;
  }
  __syncthreads();
 }
 float4 wd[2]{};
 constexpr bool Replay=Late && Y && N<=14;
 C replay[Replay ? N : 1];
 __shared__ C drives[Fold && Y && Late && N%2==0 ? (N/2)*128 : 1];
 if constexpr(Fold && Y && Late && N%2==0){
  #pragma unroll
  for(int k=0;k<N/2;k++)drives[k*128+threadIdx.x]=a.x[x_index<N>(a,q,image,k,fixed,lane)];
  __syncwarp();
 }
 __shared__ Query qfirst[QueryPair || (Fold && Y && Late && N%2==0) ? (N/2)*16 : 1];
 __shared__ C first[(Fold && Y) || Horizontal ? ((N+1)/2)*128 : 1];
 if constexpr(Replay){C state{};
  #pragma unroll
  for(int row=0;row<N;row++){C u=(Fold&&N%2==0)?drives[(row<N/2?row:N-1-row)*128+(threadIdx.x^(row<N/2?0:16))]:a.x[x_index<N>(a,q,image,row,fixed,lane)];state=next_serial(u,state,p.y,p.wy,ctrl,phase);replay[row]=state;}
 }
 constexpr int ReverseUnroll=(Replay || (QueryPair && Export!=2))?N:(Fixed && !Late ? 4 : 1);

 // Export==3 requests four-step Early history reconstruction.
 constexpr bool CanSegment=Fixed && !Late && Y && N%4==0 && Export==3;
 C history[CanSegment?4:1],inputs[CanSegment?4:1];
 #pragma unroll ReverseUnroll
 for(int step=N-1;step>=0;step--)if(active){
  int row=Y?step:fixed,col=Y?fixed:step;int at=state_index<N>(a,q,image,row,col,lane);
  C u=(Fold&&Late&&Y&&N%2==0)?drives[(row<N/2?row:N-1-row)*128+(threadIdx.x^(row<N/2?0:16))]:Y?a.x[x_index<N>(a,q,image,row,col,lane)]:serial_input<N,Late>(a,image,row,col,q,lane),seed{};
  Query local{};int pixel=(int)physical<N>(image,row,col,q,0,1),head=lane/8,entry=lane%8;
  if constexpr(Y&&Late){
   LateArgs la{};la.heads=a.lanes/8;la.bf16=a.bf16;la.promote=a.promote;la.upstream=a.upstream;
   if constexpr(N%2==0){
   Query query=((const Query*)a.input)[pixel*la.heads+head];
   const int pixels=a.batch*N*N, i=(entry+1)/3, j=(entry+1)%3;
   const C plane=read_observed(la,observation_index(entry&3,pixel,q,head,pixels,la.heads));
   C v[3]; float norm; observe_query(query,la.bf16,v,norm);
   const C up=quantize(plane_shuffle<BF16>(plane,i)*2.f,la.bf16);
   const C tail=plane_shuffle<BF16>(plane,3);
   seed=mul(up,v[j].conj());
   if(entry==4)seed=seed+tail;
   seed=quantize(seed,la.bf16);
   constexpr float inv_sqrt_two=.7071067811865475f;
   const C dv=quantize(mul(quantize((Replay?replay[step]:a.y[at]),la.bf16).conj(),up),la.bf16)*inv_sqrt_two;
   // Gather only the nonzero entries, preserving the butterfly sum order.
   // Lane zero consumes its own (0,6) and the (1,7) pair from lane one.
   const C pair=dv+subgroup(dv,entry^6);
   local.a=pair+subgroup(dv,3);
   local.b=subgroup(dv,4)+subgroup(pair,1);
   const C gy0=plane,gy1=plane_shuffle<BF16>(plane,1),gy2=plane_shuffle<BF16>(plane,2);
   if constexpr(Fold)if(step==N/2-1)__syncwarp();
   if(entry==0){
    const float dn=round_scalar((-gy0.dot(v[0])-gy1.dot(v[1]))-gy2.dot(v[2]),la.bf16);
    const C da=quantize(gy1*(-norm),la.bf16)*inv_sqrt_two+query.a*dn;
    const C db=quantize(gy2*(-norm),la.bf16)*inv_sqrt_two+query.b*dn;
    local.a=local.a+da;local.b=local.b+db;
    if constexpr(Fold){
     if(step>=N/2)qfirst[(N-1-step)*16+threadIdx.x/8]=local;
     else{
      auto peer=qfirst[step*16+((threadIdx.x/8)^2)];
      ((Query*)a.field_grad)[((q&1)*pixels+pixel)*la.heads+head]={local.a+peer.a,local.b+peer.b};
     }
    }else if(a.field_grad)((Query*)a.field_grad)[(q*pixels+pixel)*la.heads+head]=local;
    else add_query(((Query*)a.gd)+pixel*la.heads+head,local);
   }
   }else{
   Query query=((const Query*)a.input)[pixel*la.heads+head];C dv{};
   seed=late_local_adjoint(la,(Replay?replay[step]:a.y[at]),query,pixel,q,entry,head,a.batch*N*N,dv);
   int coord=(entry+1)%3;if(coord==1)local.a=dv;if(coord==2)local.b=dv;
   local=query_sum(local);
   if(entry==0){auto ng=norm_adjoint(la,query,pixel,q,head,a.batch*N*N);local.a=local.a+ng.a;local.b=local.b+ng.b;if(a.field_grad)((Query*)a.field_grad)[(q*a.batch*N*N+pixel)*la.heads+head]=local;else add_query(((Query*)a.gd)+pixel*la.heads+head,local);}
   }
   if constexpr(Export==1){
    C extra=shared_link[(q<2?step:N-1-step)*16+(threadIdx.x/32)*4+(head%2)*2+(entry==5)];
    if(entry==2||entry==5)seed=seed+extra;
   }else if(Export<0 && a.export_carry && (entry==2||entry==5)){
    int index=(pixel*(a.lanes/8)+head)*2+(entry==5);
    seed=seed+reinterpret_cast<const C*>(a.gep)[index]*.25f;
   }
  }
  if constexpr(Y&&!Late){
   int m=a.crop?N/2:N;
   if(!a.crop||((row&1)&&(col&1))){
    int r=a.crop?row/2:row,c=a.crop?col/2:col,yy=q&2?m-1-r:r,xx=q&1?m-1-c:c;
    int path=a.crop?q:((q==1||q==2)?3-q:q);
    int src=(((int(image)*m+yy)*m+xx)*4+path)*2*a.lanes+lane;
    seed=a.bf16?load_field<float,__nv_bfloat16>(a.ep?a.field_grad:a.upstream,src,a.lanes):load_field<float,float>(a.ep?a.field_grad:a.upstream,src,a.lanes);
    seed=seed*a.inverse[((yy*m+xx)*a.lanes+lane)*4+q];
   }
  }
  if constexpr(!Y){
   if(!Late&&a.crop&&!(col&1))seed={};else{seed=a.dx[at];if(a.paired && !Fold)seed=seed+a.dx[state_index<N>(a,q+2,image,N-1-row,col,lane)];}
  }
  C previous{};
  if constexpr(CanSegment){
   if((step&3)==3){
     history[0]=step>3?a.y[checkpoint_index<N>(a,q,image,step-4,col,lane)]:C{};
     #pragma unroll
     for(int j=0;j<4;j++){
      inputs[j]=a.x[x_index<N>(a,q,image,step-3+j,col,lane)];
      if(j<3)history[j+1]=next_serial(inputs[j],history[j],p.y,p.wy,ctrl,phase);
     }
    }
   u=inputs[step%4];previous=history[step%4];
  }else if constexpr(Y && !Late && N%2==0){
   if(a.crop && a.ep && a.bf16 && a.lanes==line_lanes<N> && (row&1)){
    C start=row>1?a.y[y_index<N>(a,q,image,row-2,col,lane)]:C{};
    previous=next_serial(a.x[x_index<N>(a,q,image,row-1,col,lane)],start,p.y,p.wy,ctrl,phase);
   }else if(step)previous=a.y[y_index<N>(a,q,image,row-1,col,lane)];
  }else previous=step?(Y?(Replay?replay[step-1]:a.y[y_index<N>(a,q,image,row-1,col,lane)]):a.x[x_index<N>(a,q,image,row,col-1,lane)]):C{};
  C du=serial_vjp<true>(u,decay(Y?p.y:p.x),Y?p.wy:p.wx,ctrl,phase,previous,seed+prior,gz,gw,gc,prior);
  if constexpr((Y && Fold) || Horizontal){
   // Opposing half-warps meet at the midpoint. Sum each pair once in FP32.
   if constexpr(N%2!=0){
    if(step>=N/2)first[(N-1-step)*128+threadIdx.x]=du;
    if(step==N/2)__syncwarp();
    if(step<N/2 || (step==N/2 && q<2))a.dx[x_index<N>(a,q,image,row,col,lane)]=du+first[step*128+(threadIdx.x^16)];
   }else if(step>=N/2){
    first[(N-1-step)*128+threadIdx.x]=du;
   }else{
    // Even Late sweeps already fenced both exchanges above.
    if constexpr(!Late)if(step==N/2-1)__syncwarp();
    const C partner=first[step*128+(threadIdx.x^16)];
    if constexpr(Horizontal){
     const int x=q?N-1-col:col;
     const int dst=((image*N+row)*N+x)*2*a.lanes+lane;
     store_field<float,__nv_bfloat16>(a.gd,dst,a.lanes,du+partner);
    }else a.dx[x_index<N>(a,q,image,row,col,lane)]=du+partner;
   }
  }else if constexpr(Y)a.dx[at]=du;
  else if constexpr(Late){
   auto query=((const Query*)a.input)[pixel*(a.lanes/8)+head];auto g=query_sum(moment_adjoint(query,du,entry));
   if constexpr(QueryPair){
    if(step==N/2-1)__syncwarp();
    if(entry==0){
     int index=pixel*32+head,count=a.batch*N*N*32;
     auto* fields=(const Query*)a.field_grad;
     auto v=fields[q*count+index];
     Query merged{v.a+g.a,v.b+g.b};
     if(step>=N/2)qfirst[(N-1-step)*16+threadIdx.x/8]=merged;
     else{
      auto other=qfirst[step*16+((threadIdx.x/8)^2)];
      Query sum{merged.a+other.a,merged.b+other.b};
      if constexpr(Export==2){
       const float scale=a.inverse[index],dot=query.a.dot(sum.a)+query.b.dot(sum.b);
       const Query up{quantize((sum.a-query.a*dot)*scale,true),quantize((sum.b-query.b*dot)*scale,true)};
       const int at=pixel*128+head*2;
       Query z=reinterpret_cast<const Query*>(a.y)[index],drive=read_pair<true>(a.output,at,64);
       Query prev{},direct{};
       #pragma unroll
       for(int m=0;m<2;m++){
          auto w=reinterpret_cast<const float4*>(a.ep)[2*head+m];
          C input=m?drive.b:drive.a,g=m?up.b:up.a,v=m?z.b:z.a;
          C gv=g*w.y,carry={w.z*gv.x+w.w*gv.y,w.z*gv.y-w.w*gv.x};
          if(m){prev.b=carry;direct.b=g*w.x;}else{prev.a=carry;direct.a=g*w.x;}
          wd[m].x+=g.dot(input);wd[m].y+=g.dot(rotate_link(v,w));
          wd[m].z+=gv.dot(v);wd[m].w+=gv.dot(v.perp());
       }
       reinterpret_cast<Query*>(a.epartial)[index]=prev;
       write_pair<true>(a.gd,at,64,direct);
      }
      else if(a.packed){
       float scale=a.inverse[index],dot=query.a.dot(sum.a)+query.b.dot(sum.b);
       int out=pixel*128+head*2;
       store_field<float,__nv_bfloat16>(a.gd,out,64,(sum.a-query.a*dot)*scale);
       store_field<float,__nv_bfloat16>(a.gd,out+1,64,(sum.b-query.b*dot)*scale);
      }else ((Query*)a.gd)[index]=sum;
     }
    }
   }else if(entry==0){if(a.field_grad){auto& target=((Query*)a.field_grad)[(q*a.batch*N*N+pixel)*(a.lanes/8)+head];target={target.a+g.a,target.b+g.b};}else add_query(((Query*)a.gd)+pixel*(a.lanes/8)+head,g);}
  }else{
   a.dx[at]=du;
  }
 }
 if constexpr(Export==2){
  if(lane%8==0){
    auto* parts=reinterpret_cast<float4*>(a.field_grad)+2*a.batch*N*N*32;
    const int at=(q*a.batch*N+line)*64+lane/4;
    parts[at]=wd[0];parts[at+1]=wd[1];
  }
 }
 float values[7]={gz.x,gz.y,gw.x,gw.y,gc.b,gc.d,gc.phi};
 if constexpr(Tiled){
  __shared__ float sums[4][7][32];int warp=threadIdx.x/32,col=threadIdx.x%32;
  #pragma unroll
  for(int f=0;f<7;f++)sums[warp][f][col]=values[f];
  __syncthreads();
  if constexpr(Fixed && !Late && Y){
   if(a.crop){
    if(warp%2==0){
     #pragma unroll
     for(int f=0;f<7;f++)
      a.partial[(((Y*7+f)*4+q)*(a.batch*N/4)+line/4)*a.lanes+lane]=sums[warp][f][col]+sums[warp+1][f][col];
    }
    return;
   }
  }
  if(warp==0){
   #pragma unroll
   for(int f=0;f<7;f++){float total=((sums[0][f][col]+sums[1][f][col])+sums[2][f][col])+sums[3][f][col];a.partial[(((Y*7+f)*4+q)*(a.batch*N/4)+line/4)*a.lanes+lane]=total;}
  }
 }else{
  #pragma unroll
  for(int f=0;f<7;f++)a.partial[(((Y*7+f)*4+q)*a.batch*N+line)*a.lanes+lane]=values[f];
 }
}

template<int N,bool Late,bool Y,bool BF16,bool Tiled=false,bool Fixed=false,int Export=-1>
// Limit registers on paired even sweeps where a full replay or folded query is live.
__global__ __launch_bounds__(128, (Fixed && Late && N%2==0 && Export!=2) ? (Y?5:8) : 4) void serial_backward(const __grid_constant__ SerialArgs args){
 reverse_axis<N,Late,Y,BF16,Tiled,Fixed,Export>(args);
}
template<int N,bool Fixed=false> __global__ void serial_drive_reduce(SerialArgs a){
 if constexpr(Fixed){a.lanes=line_lanes<N>;a.bf16=true;a.paired=true;}
 int t=int(blockIdx.x)*blockDim.x+threadIdx.x;int lane=t%a.lanes,pixel=t/a.lanes;
 if(pixel>=a.batch*N*N)return;int image=pixel/(N*N),y=pixel/N%N,x=pixel%N;C total{};
 #pragma unroll
 for(int q=0;q<(a.paired?2:4);q++)total=total+a.dx[state_index<N>(a,q,image,q&2?N-1-y:y,q&1?N-1-x:x,lane)];
 int at=int(pixel)*2*a.lanes+lane;
 if(a.bf16)store_field<float,__nv_bfloat16>(a.gd,at,a.lanes,total);else store_field<float,float>(a.gd,at,a.lanes,total);
}

__global__ void serial_reduce(SerialArgs a,int n){
 int lane=blockIdx.x*32+threadIdx.x,q=blockIdx.y,field=blockIdx.z,rows=a.batch*n/(a.compact?4:1);
 if(a.paired&&field<7&&q>=2)return;
 __shared__ float sums[8][32];float total=0;
 if(lane<a.lanes)for(int row=threadIdx.y;row<rows;row+=8)if(!(a.crop&&field>=7&&!a.compact&&!((row%n)&1)))total+=a.partial[((field*4+q)*rows+row)*a.lanes+lane];
 sums[threadIdx.y][threadIdx.x]=total;__syncthreads();
 if(threadIdx.y==0&&lane<a.lanes){
  #pragma unroll
  for(int j=1;j<8;j++)total+=sums[j][threadIdx.x];
  int axis=field/7,f=field%7;
  if(f<4){float* dst=(float*)(a.gp+lane*4+q);dst[(f/2)*4+axis*2+f%2]=total;}
  // All row readers in this block have finished. Reuse row zero for
  // the per-axis partial and finish in a fixed order on the same stream.
  else a.partial[(field*4+q)*rows*a.lanes+lane]=total;
 }
}

__global__ void finish_controls(SerialArgs a,int n){
 int lane=blockIdx.x*128+threadIdx.x,f=blockIdx.y;
 if(lane>=a.lanes)return;
 int rows=a.batch*n/(a.compact?4:1);
 float total=0;
 #pragma unroll
 for(int axis=0;axis<2;axis++){
  #pragma unroll
  for(int q=0;q<4;q++){
   if(axis==0&&a.paired&&q>=2)continue;
   total+=a.partial[(((axis*7+4+f)*4+q)*rows)*a.lanes+lane];
  }
 }
 ((float*)a.gc)[lane*4+f]=total;
}

template<int N,bool Crop> __device__ void serial_fields(SerialArgs a,int image,int y,int x,int lane,C (&u)[4],C (&z)[4]){
 constexpr int M=Crop?N/2:N;const auto& ep=a.ep[lane];
 #pragma unroll
 for(int q=0;q<4;q++){
  int r=q&2?M-1-y:y,c=q&1?M-1-x:x;
  if(checkpointed<N>(a)){
   float2 v=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.y)[y_index<N>(a,q,image,r,c,lane)]);
   u[q]={v.x,v.y};
  }else u[q]=quantize(a.y[y_index<N>(a,q,image,Crop?2*r+1:r,Crop?2*c+1:c,lane)]*a.inverse[((y*M+x)*a.lanes+lane)*4+q],a.bf16);
  z[q]=u[q];
 }
}
// Keep the rounded four-orientation readout inputs on chip. The full
// precision replay states still feed the analytical reverse sweeps.
template<int N,bool Crop,int Width,bool Paired=true> __global__ __launch_bounds__(128, 4) void vertical_readout(SerialArgs a){
 constexpr int M=Crop?N/2:N;
 __shared__ __nv_bfloat162 input[4][M][32];
 const int t=threadIdx.x,q=t/32,lane=t%32+(blockIdx.x%(Width/32))*32;
 const int line=blockIdx.x/(Width/32),image=line/M,x=line%M;
 const int col=(q&1)?M-1-x:x,selected=Crop?col*2+1:col;
 const auto p=a.poles[lane*4+q];const auto ctrl=a.controls[lane];
 const Frame<float> phase{{cosf(ctrl.phi),sinf(ctrl.phi)},cosf(ctrl.d),sinf(ctrl.d)};
 a.lanes=Width;a.paired=Paired;a.crop=Crop;
 C state{};
 #pragma unroll 4
 for(int r=0;r<N;r++){
   C u=a.x[x_index<N>(a,q,image,r,selected,lane)];
   state=next_serial(u,state,p.y,p.wy,ctrl,phase);
   if(checkpointed<N>(a)){
    if((r&3)==3)a.y[checkpoint_index<N>(a,q,image,r,selected,lane)]=state;
   }else if(!Crop || (r&1))a.y[y_index<N>(a,q,image,r,selected,lane)]=state;
   if(!Crop||(r&1)){
     int row=Crop?r/2:r,y=(q&2)?M-1-row:row;
     C v=state*a.inverse[((y*M+x)*Width+lane)*4+q];
     input[q][y][t%32]=__floats2bfloat162_rn(v.x,v.y);
     if(checkpointed<N>(a))reinterpret_cast<__nv_bfloat162*>(a.y)[y_index<N>(a,q,image,r,selected,lane)]=input[q][y][t%32];
   }
 }
 __syncthreads();
 const auto ep=a.ep[lane];
 #pragma unroll 1
 for(int y=q;y<M;y+=4){
   C u[4],z[4],terms[4];
   #pragma unroll
   for(int i=0;i<4;i++){
     float2 v=__bfloat1622float2(input[i][y][t%32]);
     u[i]={v.x,v.y};
     z[i]=u[i];
     terms[i]=ep.anchor[i].conj()*u[i]+ep.anti[i].conj()*u[i].conj();
   }
   C result=(terms[0]+terms[Crop?1:2])+(terms[Crop?2:1]+terms[3])+ep.vacuum+quadratic<Crop>(ep,z)*inverse_rms<Crop>(z);
   int at=((image*M+y)*M+x)*2*Width+lane;
   if constexpr(Crop)store_field<float,float>(a.output,at,Width,result);
   else store_field<float,__nv_bfloat16>(a.output,at,Width,result);
 }
}
template<int N,bool Crop> __global__ __launch_bounds__(128) void serial_collapse(SerialArgs a){
 constexpr int M=Crop?N/2:N;int t=blockIdx.x*blockDim.x+threadIdx.x,lane=t%a.lanes,pixel=t/a.lanes;
 if(pixel>=a.batch*M*M)return;int image=pixel/(M*M),y=pixel/M%M,x=pixel%M;
 C u[4],z[4];serial_fields<N,Crop>(a,image,y,x,lane,u,z);const auto& ep=a.ep[lane];
 C terms[4];
 #pragma unroll
 for(int q=0;q<4;q++)terms[q]=ep.anchor[q].conj()*u[q]+ep.anti[q].conj()*u[q].conj();
 C result=(terms[0]+terms[Crop?1:2])+(terms[Crop?2:1]+terms[3])+ep.vacuum+quadratic<Crop>(ep,z)*inverse_rms<Crop>(z);
 int at=int(pixel)*2*a.lanes+lane;
 if(a.bf16&&!Crop)store_field<float,__nv_bfloat16>(a.output,at,a.lanes,result);else store_field<float,float>(a.output,at,a.lanes,result);
}
template<int N,bool Crop> __global__ __launch_bounds__(128) void serial_collapse_adjoint(SerialArgs a){
 constexpr int M=Crop?N/2:N;int t=blockIdx.x*blockDim.x+threadIdx.x,lane=t%a.lanes,line=t/a.lanes;
 if(line>=a.batch*M)return;int image=line/M,x=line%M,q=blockIdx.y;
 EarlyPartial grad{};const auto& ep=a.ep[lane];
 #pragma unroll 1
 for(int y=0;y<M;y++){
  C u[4],z[4];serial_fields<N,Crop>(a,image,y,x,lane,u,z);
  int at=((int(image)*M+y)*M+x)*2*a.lanes+lane;
  C up=a.bf16&&!Crop?load_field<float,__nv_bfloat16>(a.upstream,at,a.lanes):load_field<float,float>(a.upstream,at,a.lanes);
  C delta=readout_adjoint<Crop>(ep,u,z,up,q,grad);
  int path=Crop?q:((q==1||q==2)?3-q:q);
  int dst=(((int(image)*M+y)*M+x)*4+path)*2*a.lanes+lane;
  if(a.bf16)store_field<float,__nv_bfloat16>(a.field_grad,dst,a.lanes,delta);else store_field<float,float>(a.field_grad,dst,a.lanes,delta);
 }
 int fields[14]={q*2,q*2+1,8+q*2,9+q*2,16,17,18+q*8,19+q*8,20+q*8,21+q*8,22+q*8,23+q*8,24+q*8,25+q*8};
 float* values=(float*)&grad;
 #pragma unroll
 for(int f=0;f<14;f++)if(q==0||!(f==4||f==5))a.epartial[(fields[f]*a.batch*M+line)*a.lanes+lane]=values[f];
}

template<int N,bool Crop,bool Compact=false> __global__ __launch_bounds__(128, 2) void serial_collapse_adjoint_all(SerialArgs a){
 if constexpr(Compact){a.lanes=line_lanes<N>;a.crop=Crop;a.bf16=true;}
 constexpr int M=Crop?N/2:N;int t=(gridDim.x-1-blockIdx.x)*blockDim.x+threadIdx.x,lane=t%a.lanes,line=t/a.lanes;
 if(line>=a.batch*M)return;int image=line/M,x=line%M;
 EarlyPartial grads[4]{};const auto ep=a.ep[lane]; // Cache invariant coefficients across the axial line.
 #pragma unroll 1
 for(int y=0;y<M;y++){
  C u[4],z[4];if constexpr(Compact && !Crop){
   // The first two planes contain the four rounded readout fields.
   #pragma unroll
   for(int q=0;q<4;q++){
    int row=q&2?M-1-y:y,col=q&1?M-1-x:x;
    auto v=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(a.y)[state_index<N>(a,q,image,row,col,lane)]);
    u[q]={v.x,v.y};
    z[q]=u[q];
   }
  }else serial_fields<N,Crop>(a,image,y,x,lane,u,z);
  int at=((int(image)*M+y)*M+x)*2*a.lanes+lane;
  C up=a.bf16&&!Crop?load_field<float,__nv_bfloat16>(a.upstream,at,a.lanes):load_field<float,float>(a.upstream,at,a.lanes);
  float inv=inverse_rms<Crop>(z);C quad=quadratic<Crop>(ep,z);
  #pragma unroll
  for(int q=0;q<4;q++){
   C delta=readout_adjoint_cached<Crop>(ep,u,z,up,q,grads[q],inv,quad);
   int path=Crop?q:((q==1||q==2)?3-q:q);
   int dst=(((int(image)*M+y)*M+x)*4+path)*2*a.lanes+lane;
   if(a.bf16)store_field<float,__nv_bfloat16>(a.field_grad,dst,a.lanes,delta);else store_field<float,float>(a.field_grad,dst,a.lanes,delta);
  }
 }
 #pragma unroll
 for(int q=0;q<4;q++){
  int fields[14]={q*2,q*2+1,8+q*2,9+q*2,16,17,18+q*8,19+q*8,20+q*8,21+q*8,22+q*8,23+q*8,24+q*8,25+q*8};
  float* values=(float*)&grads[q];
  #pragma unroll
  for(int f=0;f<14;f++)if(q==0||!(f==4||f==5))a.epartial[(fields[f]*a.batch*M+line)*a.lanes+lane]=values[f];
 }
}

__global__ void serial_collapse_reduce(SerialArgs a,int m){
 int lane=blockIdx.x*32+threadIdx.x,field=blockIdx.y;float sum=0;__shared__ float part[8][32];
 if(lane<a.lanes){
  #pragma unroll 8
  for(int row=threadIdx.y;row<a.batch*m;row+=8)sum+=a.epartial[(field*a.batch*m+row)*a.lanes+lane];
 }
 part[threadIdx.y][threadIdx.x]=sum;__syncthreads();
 if(threadIdx.y==0&&lane<a.lanes){
  #pragma unroll
  for(int j=1;j<8;j++)sum+=part[j][threadIdx.x];
  ((float*)a.gep)[lane*50+field]=sum;
 }
}


template<int N> __global__ void serial_query_reduce(SerialArgs a){
 int index=int(blockIdx.x)*blockDim.x+threadIdx.x;int count=int(a.batch)*N*N*(a.lanes/8);
 if(index>=count)return;const Query* fields=(const Query*)a.field_grad;Query sum{};
 #pragma unroll
 for(int q=0;q<4;q++){auto value=fields[q*count+index];sum.a=sum.a+value.a;sum.b=sum.b+value.b;}
 if(a.packed){
 int heads=a.lanes/8,pixel=index/heads,head=index%heads;Query u=((const Query*)a.input)[index];float scale=a.inverse[index],dot=u.a.dot(sum.a)+u.b.dot(sum.b);
 Query grad{(sum.a-u.a*dot)*scale,(sum.b-u.b*dot)*scale};int at=int(pixel)*heads*4+head*2;
 if(a.bf16){store_field<float,__nv_bfloat16>(a.gd,at,heads*2,grad.a);store_field<float,__nv_bfloat16>(a.gd,at+1,heads*2,grad.b);}
 else{store_field<float,float>(a.gd,at,heads*2,grad.a);store_field<float,float>(a.gd,at+1,heads*2,grad.b);}
 }else ((Query*)a.gd)[index]=sum;
}


template<int N,bool Late> int launch_serial(SerialArgs a,cudaStream_t stream){
 int base=(a.batch*N*a.lanes+127)/128;dim3 blocks(base*4,1),xblocks(base*(a.paired?2:4),1);
 if constexpr(Late && N>14){
  // The long-axis replay tape follows the two paired X histories.
  if(a.export_carry || a.linked){
   if(!a.upstream)a.epartial=reinterpret_cast<float*>(a.y);
   a.y=a.x+2LL*a.batch*N*N*a.lanes;
  }
 }
 if(a.upstream){
  if constexpr(!Late)if(a.ep){
   int m=a.crop?N/2:N;dim3 eb((a.batch*m*a.lanes+127)/128);
   if(checkpointed<N>(a))serial_collapse_adjoint_all<N,false,true><<<eb,128,0,stream>>>(a);
   else if(N%2==0 && a.crop && a.bf16 && a.lanes==line_lanes<N>)serial_collapse_adjoint_all<N,true,true><<<eb,128,0,stream>>>(a);
   else if(a.crop)serial_collapse_adjoint_all<N,true><<<eb,128,0,stream>>>(a);else serial_collapse_adjoint_all<N,false><<<eb,128,0,stream>>>(a);
   serial_collapse_reduce<<<dim3((a.lanes+31)/32,50),dim3(32,8),0,stream>>>(a,m);
  }
  if (a.compact && (Late || !a.crop || (a.batch*N)%8==0) && a.bf16 && a.paired && a.lanes == (Late ? 256 : line_lanes<N>) && (!Late || (a.promote && !a.crop && a.field_grad))) {
   if constexpr(Late){
    if(a.export_carry && N<=14)serial_backward<N,true,true,true,true,true,1><<<blocks,128,0,stream>>>(a);
    else serial_backward<N,true,true,true,true,true,(N<=14?0:-1)><<<blocks,128,0,stream>>>(a);
   } else if(checkpointed<N>(a)){
    serial_backward<N,false,true,true,true,true,3><<<blocks,128,0,stream>>>(a);
   } else serial_backward<N,false,true,true,true,true><<<(a.crop&&!Late?dim3(base*2):blocks),128,0,stream>>>(a);
   if constexpr(Late&&N<=14&&N%2==0){
    if(a.linked)serial_backward<N,true,false,true,true,true,2><<<xblocks,128,0,stream>>>(a);
    else serial_backward<N,true,false,true,true,true><<<xblocks,128,0,stream>>>(a);
   }else serial_backward<N,Late,false,true,true,true><<<xblocks,128,0,stream>>>(a);
  } else {
  if(a.compact){  if(a.bf16)serial_backward<N,Late,true,true,true><<<blocks,128,0,stream>>>(a);else serial_backward<N,Late,true,false,true><<<blocks,128,0,stream>>>(a);}else{  if(a.bf16)serial_backward<N,Late,true,true><<<blocks,128,0,stream>>>(a);else serial_backward<N,Late,true,false><<<blocks,128,0,stream>>>(a);}
  if(a.compact){  if(a.bf16)serial_backward<N,Late,false,true,true><<<xblocks,128,0,stream>>>(a);else serial_backward<N,Late,false,false,true><<<xblocks,128,0,stream>>>(a);}else{  if(a.bf16)serial_backward<N,Late,false,true><<<xblocks,128,0,stream>>>(a);else serial_backward<N,Late,false,false><<<xblocks,128,0,stream>>>(a);}
  }
  if constexpr(!Late){
   const bool reduced=(N%2==0) && a.compact && (!a.crop || (a.batch*N)%8==0)
       && a.bf16 && a.paired && a.lanes==line_lanes<N>;
   if(!reduced){
   if(a.bf16 && a.paired && a.lanes==line_lanes<N>)
     serial_drive_reduce<N,true><<<(a.batch*N*N*a.lanes+255)/256,256,0,stream>>>(a);
   else serial_drive_reduce<N><<<(a.batch*N*N*a.lanes+255)/256,256,0,stream>>>(a);
   }
  }
  if constexpr(Late)if(a.field_grad && !a.linked && !(N%2==0 && N<=14 && a.compact && a.bf16 && a.paired && a.lanes==256 && a.promote && !a.crop))serial_query_reduce<N><<<(a.batch*N*N*(a.lanes/8)+255)/256,256,0,stream>>>(a);
  serial_reduce<<<dim3((a.lanes+31)/32,4,14),dim3(32,8),0,stream>>>(a,N);
  finish_controls<<<dim3((a.lanes+127)/128,3),128,0,stream>>>(a,N);
 }else{
  if (a.bf16 && a.paired && a.lanes == (Late ? 256 : line_lanes<N>) && (!Late || (a.promote && !a.crop))) {
   serial_forward<N,Late,false,true,true><<<xblocks,128,0,stream>>>(a);
   if constexpr(!Late&&N%2==0){
     if(a.ep){
       constexpr int Width=line_lanes<N>;
       if(a.crop)vertical_readout<N,true,Width><<<a.batch*(N/2)*(Width/32),128,0,stream>>>(a);
       else vertical_readout<N,false,Width><<<a.batch*N*(Width/32),128,0,stream>>>(a);
       return cudaGetLastError();
     }
   }
   if constexpr(Late){if(a.export_carry)serial_export<N,true><<<a.batch*N*(a.lanes/32),128,0,stream>>>(a);else serial_forward<N,true,true,true,true><<<blocks,128,0,stream>>>(a);}
   else serial_forward<N,false,true,true,true><<<blocks,128,0,stream>>>(a);
  } else {
  if(a.bf16)serial_forward<N,Late,false,true><<<xblocks,128,0,stream>>>(a);else serial_forward<N,Late,false,false><<<xblocks,128,0,stream>>>(a);
  // Preserve one vertical arithmetic order on both horizontal layouts.
  // The unpaired layout has four independent histories in a.x.
  if constexpr(!Late && N%2==0){
   constexpr int Width=line_lanes<N>;
   if(a.ep && a.bf16 && !a.paired && a.lanes==Width){
    if(a.crop)vertical_readout<N,true,Width,false><<<a.batch*(N/2)*(Width/32),128,0,stream>>>(a);
    else vertical_readout<N,false,Width,false><<<a.batch*N*(Width/32),128,0,stream>>>(a);
    return cudaGetLastError();
   }
  }
  if constexpr(Late){if(a.export_carry){
   if(a.bf16)serial_export<N,true><<<a.batch*N*(a.lanes/32),128,0,stream>>>(a);
   else serial_export<N,false><<<a.batch*N*(a.lanes/32),128,0,stream>>>(a);
   return cudaGetLastError();}}
  if(a.bf16)serial_forward<N,Late,true,true><<<blocks,128,0,stream>>>(a);else serial_forward<N,Late,true,false><<<blocks,128,0,stream>>>(a);
  }
  if constexpr(!Late)if(a.ep){int m=a.crop?N/2:N;int count=(a.batch*m*m*a.lanes+127)/128;
   if(a.crop)serial_collapse<N,true><<<count,128,0,stream>>>(a);else serial_collapse<N,false><<<count,128,0,stream>>>(a);
  }
 }return cudaGetLastError();
}
}
extern "C" int alphabet_v10_serial(const void* input,const void* poles,const void* controls,const float* inverse,
 void* output,void* x,void* y,const void* up,void* gd,void* gp,void* gc,void* partial,void* dx,
 const void* ep,void* gep,void* epartial,void* field_grad,
 int b,int n,int lanes,int late,int bf16,int crop,int promote,cudaStream_t stream){
 if(4LL*b*n*n*lanes>2147483647LL || 50LL*b*n*lanes>2147483647LL)return cudaErrorInvalidValue;
 SerialArgs a{input,(const Pole<float>*)poles,(const Control<float>*)controls,inverse,output,(C*)x,(C*)y,up,gd,(Pole<float>*)gp,(Control<float>*)gc,(float*)partial,(C*)dx,b,lanes,(bool)bf16,(bool)(crop&1),(bool)promote,(const EarlyReadout*)ep,(EarlyReadout*)gep,(float*)epartial,field_grad,(bool)(crop&2),(bool)(late&2),(lanes%32==0 && (b*n)%4==0 && (!(crop&1)||n%2==0)),bool(late&4),bool(late&8)};
 if(late){if(n==7)return launch_serial<7,true>(a,stream);if(n==14)return launch_serial<14,true>(a,stream);if(n==28)return launch_serial<28,true>(a,stream);if(n==56)return launch_serial<56,true>(a,stream);return cudaErrorInvalidValue;}
 #define S(N) if(n==N)return launch_serial<N,false>(a,stream)
 S(7);S(14);S(28);S(56);
 #undef S
 return cudaErrorInvalidValue;
}

namespace {
template<bool BF16> __global__ void serial_normalize(const void* input,Query* output,float* scale,int count,int heads){
 int index=blockIdx.x*blockDim.x+threadIdx.x;if(index>=count)return;
 int pixel=index/heads,head=index%heads;int at=int(pixel)*heads*4+head*2;Query u;
 if constexpr(BF16){const auto* raw=(const __nv_bfloat162*)input;float2 re=__bfloat1622float2(raw[at/2]),im=__bfloat1622float2(raw[at/2+heads]);u={{re.x,im.x},{re.y,im.y}};}
 else{const auto* raw=(const float*)input;u={{raw[at],raw[at+heads*2]},{raw[at+1],raw[at+heads*2+1]}};}
 float a=hypotf(u.a.x,u.a.y),b=hypotf(u.b.x,u.b.y),factor=rsqrtf(a*a+b*b+1.f);output[index]={u.a*factor,u.b*factor};scale[index]=factor;
}
}
extern "C" int alphabet_v10_normalize(const void* input,void* output,float* scale,int count,int heads,int bf16,cudaStream_t stream){
 if(bf16)serial_normalize<true><<<(count+255)/256,256,0,stream>>>(input,(Query*)output,scale,count,heads);
 else serial_normalize<false><<<(count+255)/256,256,0,stream>>>(input,(Query*)output,scale,count,heads);
 return cudaGetLastError();
}
