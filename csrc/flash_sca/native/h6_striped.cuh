// H6 parallel-turn stripe support. Scratch is [S,nqt,G,128,128] FP32.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "flash_sca/native/params.h"
#include "flash_sca/native/visibility.cuh"
#ifndef SCA_H6_SKIP_CLEAR
#define SCA_H6_SKIP_CLEAR 1
#endif
namespace xattn::ops::flash_sca_native::h6 {
#ifndef SCA_H6_STRIPES
#define SCA_H6_STRIPES 2
#endif
constexpr int kStripes = SCA_H6_STRIPES;
static_assert(kStripes == 1 || kStripes == 2 || kStripes == 4);

// Admission uses the union of the two external 64-row bounding intervals.
// The fused body MUST use ordinal >= 0 as its admission predicate, including
// false positives whose arithmetic is entirely masked by exact row bounds.
template<int S>
__global__ void BuildStripeOrdinals(const Params p, int* ordinal, int* qrange) {
 const int qt=blockIdx.x*blockDim.x+threadIdx.x;
 const int nqt=(p.q_length+127)/128,nkt=(p.total_length+127)/128,b=blockIdx.y;
 if(qt>=nqt)return;
 int4 a=make_int4(1,0,1,0),c=a;
 if(2*qt<p.tile_count)a=reinterpret_cast<const int4*>(p.tile_bounds)[b*p.tile_count+2*qt];
 if(2*qt+1<p.tile_count)c=reinterpret_cast<const int4*>(p.tile_bounds)[b*p.tile_count+2*qt+1];
 int counters[S]={};
 for(int kt=0;kt<nkt;++kt){
  const int lo=kt*128,hi=lo+127;
  bool live=(a.x<=a.y&&a.x<=hi&&a.y>=lo)||(c.x<=c.y&&c.x<=hi&&c.y>=lo);
  const int s=kt%S;
  ordinal[(int64_t(b)*nkt+kt)*nqt+qt]=live?counters[s]++:-1;
 }
 // Per-query count for each stripe, useful to audit/reset finalization.
 #pragma unroll
 for(int s=0;s<S;s++)qrange[(int64_t(b)*S+s)*nqt+qt]=counters[s];
}

template<typename E> __device__ E Convert(float x);
template<> __device__ inline __nv_bfloat16 Convert(float x){return __float2bfloat16_rn(x);}
template<> __device__ inline __half Convert(float x){return __float2half_rn(x);}

// Absent stripes have no ordinal-zero COPY and may hold stale cohort data.
// Never load them; retain literal +0 at their original position in the sum.
template<int S>
__device__ __forceinline__ int Present(const Params& p,const int* masks,int b,int qt){
#if SCA_H6_SKIP_CLEAR
 return masks[int64_t(b)*((p.q_length+127)/128)+qt];
#else
 return (1<<S)-1;
#endif
}
__device__ __forceinline__ float4 LoadStripe(const float* ptr,int64_t i,int present,int s){
 return (present & (1<<s)) ? reinterpret_cast<const float4*>(ptr)[i] : make_float4(0.f,0.f,0.f,0.f);
}

template<typename E,int S>
__global__ void FinalizeReduceDqKernel(const Params p,const float* partial,int b,int hk,const int* masks){
 const int64_t stripe_elements=((p.q_length+127)/128)*p.group*16384;
 const int64_t e=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)*4;
 if(e>=stripe_elements)return;
 const int tilehead=e/16384;
 const int qt=tilehead/p.group,h=tilehead%p.group;
 const int row=qt*128+(e/128)%128,col=e%128;
 if(row>=p.q_length)return;
 const int present=Present<S>(p,masks,b,qt);
 float4 sum=LoadStripe(partial,e/4,present,0);
 #pragma unroll
 for(int s=1;s<S;s++){
  float4 v=LoadStripe(partial+s*stripe_elements,e/4,present,s);
  sum.x=__fadd_rn(sum.x,v.x);sum.y=__fadd_rn(sum.y,v.y);
  sum.z=__fadd_rn(sum.z,v.z);sum.w=__fadd_rn(sum.w,v.w);
 }
 const auto bounds=detail::RowBounds(p,b,row);
 const bool live=bounds.lo<=bounds.hi;
 union {E v[4];uint2 bits;} out;
 out.v[0]=Convert<E>(live?__fmul_rn(sum.x,p.scale):0.f);
 out.v[1]=Convert<E>(live?__fmul_rn(sum.y,p.scale):0.f);
 out.v[2]=Convert<E>(live?__fmul_rn(sum.z,p.scale):0.f);
 out.v[3]=Convert<E>(live?__fmul_rn(sum.w,p.scale):0.f);
 const int64_t dst=((int64_t(b)*p.q_length+row)*p.query_heads+hk*p.group+h)*128+col;
 *reinterpret_cast<uint2*>(static_cast<E*>(p.dq)+dst)=out.bits;
}
// AoS4 core layout: [stripe,qt,head,col/4,row,4].
// Sum FP32 in stripe order before rounding, then transpose packed outputs.
template<typename E,int S>
__global__ void FinalizeReduceDqAoS4(const Params p,const float* partial,int b,int hk,const int* masks){
 __shared__ uint2 packed[128*32];
 __shared__ uint8_t s_live[128];
 const int gh=blockIdx.x%p.group,qt=blockIdx.x/p.group;
 const int64_t stride=((p.q_length+127)/128)*p.group*16384;
 const int64_t base=(int64_t(qt)*p.group+gh)*4096;
 const int present=Present<S>(p,masks,b,qt);
 if(threadIdx.x<128){
  const int qrow=qt*128+threadIdx.x;
  bool lv=false;
  if(qrow<p.q_length){
   const auto bounds=detail::RowBounds(p,b,qrow);
   lv=bounds.lo<=bounds.hi;
  }
  s_live[threadIdx.x]=lv?1:0;
 }
 __syncthreads();
 for(int i=threadIdx.x;i<4096;i+=blockDim.x){
  const int group=i/128,row=i%128;
  float4 sum=LoadStripe(partial,base+i,present,0);
  #pragma unroll
  for(int s=1;s<S;s++){
   const float4 v=LoadStripe(partial+s*stride,base+i,present,s);
   sum.x=__fadd_rn(sum.x,v.x);sum.y=__fadd_rn(sum.y,v.y);
   sum.z=__fadd_rn(sum.z,v.z);sum.w=__fadd_rn(sum.w,v.w);
  }
  const bool live=s_live[row]!=0;
  union {E v[4];uint2 bits;} out;
  out.v[0]=Convert<E>(live?__fmul_rn(sum.x,p.scale):0.f);
  out.v[1]=Convert<E>(live?__fmul_rn(sum.y,p.scale):0.f);
  out.v[2]=Convert<E>(live?__fmul_rn(sum.z,p.scale):0.f);
  out.v[3]=Convert<E>(live?__fmul_rn(sum.w,p.scale):0.f);
  packed[row*32+(group^(row&15))]=out.bits;
 }
 __syncthreads();
 for(int i=threadIdx.x;i<4096;i+=blockDim.x){
  const int row=i/32,group=i%32,qrow=qt*128+row;
  if(qrow<p.q_length){
   const int64_t dst=((int64_t(b)*p.q_length+qrow)*p.query_heads+hk*p.group+gh)*32+group;
   reinterpret_cast<uint2*>(p.dq)[dst]=packed[row*32+(group^(row&15))];
  }
 }
}
} // namespace xattn::ops::flash_sca_native::h6
