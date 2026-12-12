#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
namespace {
constexpr int Count=160, Tile=1024, Threads=256;
struct Metadata {float *p[Count],*g[Count],*m[Count],*v[Count],*step[Count];int size[Count],end[Count],count;};
struct Factors {float step_size,second;double decay;};
__global__ void factors(Metadata meta,double b1,double b2,const float* lr_ptr,double decay,Factors* result){
 int t=threadIdx.x;if(t>=meta.count)return;
 float step=*meta.step[t]+1.f;*meta.step[t]=step;
 float first=float(1.-pow(b1,double(step)));double lr=double(*lr_ptr);
 result[t]={float(lr/first),float(sqrt(1.-pow(b2,double(step)))),lr*decay};
}
__global__ __launch_bounds__(Threads) void update(Metadata meta,const Factors* factors,double b1,double b2,double one1,double one2,double eps){
 int low=0,high=meta.count;
 while(low<high){int mid=(low+high)/2;if(int(blockIdx.x)<meta.end[mid])high=mid;else low=mid+1;}
 int t=low,chunk=int(blockIdx.x)-(t?meta.end[t-1]:0),first=chunk*Tile+threadIdx.x;
 float* __restrict__ p=meta.p[t];const float* __restrict__ g=meta.g[t];float* __restrict__ m=meta.m[t];float* __restrict__ v=meta.v[t];
 Factors correction=factors[t];float step_size=correction.step_size;
 #pragma unroll
 for(int j=0;j<Tile/Threads;j++){
  int i=first+j*Threads;if(i<meta.size[t]){
   float value=p[i],grad=g[i],mean=m[i],variance=v[i];
   if(correction.decay!=0.)value-=correction.decay*value;
   mean=b1*mean+one1*grad;
   variance=b2*variance+one2*grad*grad;
   float denom=(sqrtf(variance)/correction.second)+eps;
   value-=step_size*mean/denom;
   p[i]=value;m[i]=mean;v[i]=variance;
  }
 }
}
}
extern "C" int alphabet_v12_adamw(const uintptr_t* pointers,const int64_t* sizes,int count,const float* lr,double b1,double b2,double decay,double eps,void* buffer,cudaStream_t stream){
 auto* workspace=(Factors*)buffer;
 for(int start=0;start<count;start+=Count){
  Metadata meta{};meta.count=count-start<Count?count-start:Count;int blocks=0;
  for(int j=0;j<meta.count;j++){
   int at=start+j;if(sizes[at]<=0||sizes[at]>2147482623LL)return cudaErrorInvalidValue;
   meta.p[j]=(float*)pointers[5*at];meta.g[j]=(float*)pointers[5*at+1];meta.m[j]=(float*)pointers[5*at+2];meta.v[j]=(float*)pointers[5*at+3];meta.step[j]=(float*)pointers[5*at+4];
   meta.size[j]=int(sizes[at]);blocks+=(meta.size[j]+Tile-1)/Tile;meta.end[j]=blocks;
  }
  factors<<<1,256,0,stream>>>(meta,b1,b2,lr,decay,workspace);
  update<<<blocks,Threads,0,stream>>>(meta,workspace,b1,b2,1.-b1,1.-b2,eps);
 }
 return cudaGetLastError();
}

extern "C" int alphabet_v12_adamw_capacity(){return Count;}
