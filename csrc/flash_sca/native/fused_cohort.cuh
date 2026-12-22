#pragma once
#include "flash_sca/native/fused_cohort.h"
#include "flash_sca/native/umma_bwd_kv_r128.cuh"

namespace xattn::ops::flash_sca_native::umma {
namespace fused_cohort {
// Correctness-first, single-buffered cohort. No floating point atomics.
struct Plan {
  static constexpr int Slab=16384, Q=0, G=32768, K=65536, V=98304;
  static constexpr int DS=131072, DQ=163840, Ctrl=229376;
  static constexpr int Bytes=231424;
};
__device__ __forceinline__ int Swizzle(int row,int col) {
  return (col/64)*Plan::Slab+row*128+(((col%64)/8)^(row&7))*16+(col%8)*2;
}
__device__ __forceinline__ int Acquire(const int* p) {
  int x; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(x):"l"(p):"memory"); return x;
}
__device__ __forceinline__ void Release(int* p,int v) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p),"r"(v):"memory");
}
__device__ __forceinline__ void PublishStart(float* dst, float* src,bool first) {
  const uint32_t sa=SmemAddr(src);
  if(first) asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst),"r"(sa),"n"(65536):"memory");
  else asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(dst),"r"(sa),"n"(65536):"memory");
  asm volatile("cp.async.bulk.commit_group;" :::"memory");
}
__device__ __forceinline__ void Publish(float* dst,float* src,bool first) {
  PublishStart(dst,src,first);
  asm volatile("cp.async.bulk.wait_group 0;" :::"memory");
}
// MN-major packed dS^T: no explicit transpose. Silicon witness J63.
__device__ __forceinline__ void TransposeDs(unsigned char* sd,int key,int q0,const uint32_t* words) {
  uint4* dst=reinterpret_cast<uint4*>(sd+(q0/64)*Plan::Slab+key*128);
#pragma unroll
  for(int x=0;x<4;++x) {
    dst[((q0%64)/8+x)^(key&7)]=make_uint4(words[x*4],words[x*4+1],words[x*4+2],words[x*4+3]);
  }
}
__device__ __forceinline__ void IssueDq(uint32_t dst,unsigned char* sd,unsigned char* sk,int fmt) {
  const uint64_t a=MakeSmemDesc(SmemAddr(sd),Plan::Slab/16,64,2).value;
  const uint64_t b=MakeSmemDesc(SmemAddr(sk),Plan::Slab/16,64,2).value;
  const uint32_t id=MakeInstrDesc(fmt,128,128,1,1);
#pragma unroll
  for(int k=0;k<8;++k) {
    const uint64_t off=(k*16*128)/16;
    MmaSsRaw(dst,a+off,b+off,id,k!=0);
  }
}
__global__ __launch_bounds__(256,1) void Core(const __grid_constant__ UmmaLaunchParams lp,
                                            FusedCohortScratch sc,int batch,int hk) {
  using E=__nv_bfloat16;
  const Params& p=lp.params;
  extern __shared__ __align__(1024) unsigned char sm[];
  unsigned char* sq=sm+Plan::Q; unsigned char* sg=sm+Plan::G;
  unsigned char* sk=sm+Plan::K; unsigned char* sv=sm+Plan::V;
  unsigned char* sd=sm+Plan::DS; float* so=reinterpret_cast<float*>(sm+Plan::DQ);
  uint32_t* slot=reinterpret_cast<uint32_t*>(sm+Plan::Ctrl);
  int* claimed=reinterpret_cast<int*>(sm+Plan::Ctrl+4);
  uint32_t bar=SmemAddr(sm+Plan::Ctrl+16);
  float* nl=reinterpret_cast<float*>(sm+Plan::Ctrl+32);
  float* dl=nl+128;
  const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
  const int row=(warp%4)*32+lane,ch=warp/4;
  const uint32_t lane_base=uint32_t((warp%4)*32)<<16;
  if(tid==0) { MbarInit(bar,1); MbarInitFence(); }
  if(warp==0) { TmemAlloc(512,slot); TmemRelinquish(); }
  TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
  const uint32_t tb=*slot&511u;
  uint32_t phase=0;
  const int fmt=BwdTok<E>::kFormat;
  const uint32_t sid=MakeInstrDesc(fmt,128,128,0,0);
  const uint32_t gid=MakeInstrDesc(fmt,128,128,0,1);
  for(;;) {
    if(tid==0) *claimed=atomicAdd(sc.counter,1u);
    __syncthreads();
    const int kt=*claimed;
    if(kt>=sc.nkt) break;
    const int kb=kt*128;
    if(tid==0) {
      const CUtensorMap *km,*vm; int r0;
      ResolveKeyMap(lp,kb,&km,&vm,&r0);
      MbarArriveExpectTx(bar,65536);
      for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows) {
        TmaLoad4D(sk+s*Plan::Slab+r*128,km,bar,s*64,hk,r0+r,batch);
        TmaLoad4D(sv+s*Plan::Slab+r*128,vm,bar,s*64,hk,r0+r,batch);
      }
    }
    MbarWait(bar,phase); phase^=1;
    __syncthreads();
    bool any=false;
    for(int qt=sc.nqt-1;qt>=0;--qt) {
      const int pair=sc.pairs[(batch*sc.nkt+kt)*sc.nqt+qt];
      if(pair<0) continue;
      const int ord=pair>>1;
      for(int gh=0;gh<p.group;++gh) {
        const int hq=hk*p.group+gh;
        if(tid<128) {
          const int64_t ix=(int64_t(batch)*p.query_heads+hq)*p.q_length+qt*128+tid;
          const float l=p.lse_in[ix]; nl[tid]=isnan(l)?l:(isfinite(l)?-l*pt::kLog2e:-INFINITY);
          dl[tid]=p.delta[ix];
        }
        if(tid==0) {
          MbarArriveExpectTx(bar,65536);
          for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows) {
            TmaLoad4D(sq+s*Plan::Slab+r*128,&lp.maps.q,bar,s*64,hq,qt*128+r,batch);
            TmaLoad4D(sg+s*Plan::Slab+r*128,&lp.maps.dy,bar,s*64,hq,qt*128+r,batch);
          }
        }
        MbarWait(bar,phase); phase^=1;
        __syncthreads(); TmemFenceAfterSync();
        if(tid==0) {
          const uint64_t kd=MakeSmemDesc(SmemAddr(sk)).value,qd=MakeSmemDesc(SmemAddr(sq)).value;
          const uint64_t vd=MakeSmemDesc(SmemAddr(sv)).value,gd=MakeSmemDesc(SmemAddr(sg)).value;
#pragma unroll
          for(int k=0;k<8;++k) {
            const int off=((k/4)*Plan::Slab+(k%4)*32)/16;
            MmaSsRaw(tb+256,kd+off,qd+off,sid,k!=0);
            MmaSsRaw(tb+384,vd+off,gd+off,sid,k!=0);
          }
          MmaCommitRaw(bar);
        }
        MbarWait(bar,phase); phase^=1; TmemFenceAfterSync();
        float pe[2][32]; uint32_t masks[2];
#pragma unroll
        for(int blk=0;blk<2;++blk) {
          const int q0=ch*64+blk*32;
          uint32_t mask=0;
#pragma unroll
          for(int x=0;x<32;++x) {
            const int64_t i=int64_t(batch)*p.q_length+qt*128+q0+x;
            if(kb+row>=p.row_lo[i] && kb+row<=p.row_hi[i]) mask|=1u<<x;
          }
          masks[blk]=mask;
          TmemLoad32(lane_base|(tb+256+q0),pe[blk]); TmemWaitLd();
          uint32_t packed[16];
          kvr128::PStageVmInPlace<E>(pe[blk],nl+q0,mask,p.scale_log2,packed);
          dkpipe::TmemStore16(lane_base|(tb+256+q0),packed);
        }
        TmemWaitSt(); TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
        if(tid==0) {
          const uint64_t gd=MakeSmemDesc(SmemAddr(sg),Plan::Slab/16,64).value;
#pragma unroll
          for(int k=0;k<8;++k) MmaTsRaw(tb+128,tb+kvr128::PackedCol(256,k),gd+k*128,gid,any||k!=0);
          MmaCommitRaw(bar);
        }
        MbarWait(bar,phase); phase^=1; TmemFenceAfterSync();
#pragma unroll
        for(int blk=0;blk<2;++blk) {
          const int q0=ch*64+blk*32;
          float dp[32]; uint32_t packed[16];
          TmemLoad32(lane_base|(tb+384+q0),dp); TmemWaitLd();
          kvr128::DsStage<E,true>(pe[blk],dp,dl+q0,masks[blk],packed);
          dkpipe::TmemStore16(lane_base|(tb+384+q0),packed);
          TransposeDs(sd,row,q0,packed);
        }
        TmemWaitSt(); TmemFenceBeforeSync(); FenceProxyAsyncShared();
        __syncthreads(); TmemFenceAfterSync();
        if(tid==0) {
          const uint64_t qd=MakeSmemDesc(SmemAddr(sq),Plan::Slab/16,64).value;
#pragma unroll
          for(int k=0;k<8;++k) MmaTsRaw(tb,tb+kvr128::PackedCol(384,k),qd+k*128,gid,any||k!=0);
          IssueDq(tb+256,sd,sk,fmt);
          MmaCommitRaw(bar);
        }
        MbarWait(bar,phase); phase^=1; TmemFenceAfterSync();
        // Eight warps split each query row's 128 FP32 columns in half.
#pragma unroll
        for(int blk=0;blk<2;++blk) {
          const int c0=ch*64+blk*32; float vals[32];
          TmemLoad32(lane_base|(tb+256+c0),vals); TmemWaitLd();
#if XATTN_FUSED_AOS4
#pragma unroll
          for(int x=0;x<32;x+=4) reinterpret_cast<float4*>(so)[((c0+x)/4)*128+row]=
              make_float4(vals[x],vals[x+1],vals[x+2],vals[x+3]);
#else
#pragma unroll
          for(int x=0;x<32;++x) so[row*128+c0+x]=vals[x];
#endif
        }
        FenceProxyAsyncShared(); __syncthreads();
        if(tid==0) {
          const int stripe=kt%SCA_H6_STRIPES;
          int* turn=sc.turns+(stripe*sc.nqt+qt)*p.group+gh;
          while(Acquire(turn)!=ord) __nanosleep(64);
          Publish(sc.dq+((int64_t(stripe)*sc.nqt+qt)*p.group+gh)*16384,so,ord==0);
          Release(turn,ord+1);
        }
        __syncthreads(); any=true;
      }
    }
    // One writer per key/output. No-contributor keys must be explicitly zeroed.
    const bool is_k=ch==0; const int j=kb+row;
    void* out;
    if(j<p.prev_length) out=KeyGradRow<E,false>(is_k?p.dprev_k:p.dprev_v,(int64_t(batch)*p.prev_length+j)*p.kv_heads+hk,128);
    else out=KeyGradRow<E,false>(is_k?p.dk:p.dv,(int64_t(batch)*p.k_length+j-p.prev_length)*p.kv_heads+hk,128);
#pragma unroll
    for(int cc=0;cc<128;cc+=32) {
      float vals[32];
      if(any) { TmemLoad32(lane_base|(tb+(is_k?0:128)+cc),vals); TmemWaitLd(); }
      else {
#pragma unroll
        for(int x=0;x<32;++x) vals[x]=0.f;
      }
      StoreKeyGrad32<E,false>(out,cc,128,vals,is_k?p.scale:1.f);
    }
    TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
  }
  TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
  if(warp==0) TmemDealloc(tb,512);
}
} // namespace fused_cohort
} // namespace xattn::ops::flash_sca_native::umma
