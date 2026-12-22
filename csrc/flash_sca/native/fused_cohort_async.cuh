#pragma once
#include "flash_sca/native/fused_cohort.cuh"
#ifndef XATTN_FUSED_Q_STAGES
#define XATTN_FUSED_Q_STAGES 2
#endif
#ifndef XATTN_FUSED_SG_DS_UNION
#define XATTN_FUSED_SG_DS_UNION 1
#endif
#ifndef XATTN_FUSED_SCORE_FIRST
#define XATTN_FUSED_SCORE_FIRST 1
#endif
static_assert(XATTN_FUSED_Q_STAGES==1 || XATTN_FUSED_Q_STAGES==2,"legal Q stage count");

namespace xattn::ops::flash_sca_native::umma {
namespace fused_cohort {
// Configurable Q buffering and dS alias, independent pack/load/MMA/drain roles.
// Caller must use exactly 352 threads and AsyncPlan::Bytes dynamic shared bytes.
struct AsyncPlan : Plan {
  static constexpr int QStages=XATTN_FUSED_Q_STAGES;
  static constexpr int Q=0, G=32768*QStages, K=G+32768, V=K+32768;
  static constexpr bool SgDsUnion=QStages==2 && XATTN_FUSED_SG_DS_UNION;
  static constexpr bool SoDsUnion=QStages==2 && !SgDsUnion;
  static constexpr int DS=SgDsUnion?G:V+32768, DQ=163840, Ctrl=229376;
  enum { KV=0, LQ, LQ1, LG, SF, PF, DPF, DSF, OFree, QFree, QFree1, DQReady, DQDrained, DQStaged, SdQFree, Count };
  static constexpr int Bars=Ctrl+32, Stats=Ctrl+160;
  static constexpr int Full=Stats+1024;
  static constexpr int Bytes=231424;
};
static_assert(AsyncPlan::Full+4<=AsyncPlan::Bytes,"async control overflow");
static_assert(AsyncPlan::Bars+8*AsyncPlan::Count<=AsyncPlan::Stats,"async barrier overflow");
// Enumeration is descending admitted query tiles, ascending grouped heads.
__device__ __forceinline__ bool AsyncNextRound(
    const int* pairs,int group,int qt,int gh,int& next_qt,int& next_gh) {
  if(gh+1<group) { next_qt=qt; next_gh=gh+1; return true; }
  next_gh=0;
  for(next_qt=qt-1;next_qt>=0;--next_qt)
    if(pairs[next_qt]>=0) return true;
  return false;
}
__device__ __forceinline__ void AsyncPackSync() {
  asm volatile("bar.sync 1, 256;" ::: "memory");
}
__global__ __launch_bounds__(352,1) void AsyncCore(
    const __grid_constant__ UmmaLaunchParams lp,FusedCohortScratch sc,int batch,int hk) {
  using E=__nv_bfloat16;
  using A=AsyncPlan;
  const Params& p=lp.params;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid=threadIdx.x,warp=tid/32,lane=tid%32;
  unsigned char *sq=sm+A::Q,*sg=sm+A::G,*sk=sm+A::K,*sv=sm+A::V,*sd=sm+A::DS;
  float* so=reinterpret_cast<float*>(sm+A::DQ);
  uint32_t* slot=reinterpret_cast<uint32_t*>(sm+A::Ctrl);
  int* claimed=reinterpret_cast<int*>(sm+A::Ctrl+4);
  float* nl=reinterpret_cast<float*>(sm+A::Stats); float* dl=nl+128;
  int* full=reinterpret_cast<int*>(sm+A::Full);
  auto bar=[&](int i) { return SmemAddr(sm+A::Bars+8*i); };
  if(warp==0) { TmemAlloc(512,slot); TmemRelinquish(); }
  TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
  const uint32_t tb=*slot&511u;
  const int fmt=BwdTok<E>::kFormat;
  const uint32_t sid=MakeInstrDesc(fmt,128,128,0,0),gid=MakeInstrDesc(fmt,128,128,0,1);
  const uint32_t lane_base=uint32_t((warp%4)*32)<<16;
  for(;;) {
    if(tid==0) {
      *claimed=atomicAdd(sc.counter,1u);
      for(int i=0;i<A::Count;++i)
        MbarInit(bar(i),(i==A::PF||i==A::DSF||i==A::DQDrained||i==A::DQStaged)?256:1);
      MbarInitFence();
    }
    __syncthreads();
    const int kt=*claimed;
    if(kt>=sc.nkt) break;
    const int kb=kt*128;
    // All roles enumerate identical rounds, so phases may restart at each CTA join.
    if(warp==8 && lane==0) {
      const CUtensorMap *km,*vm; int r0;
      ResolveKeyMap(lp,kb,&km,&vm,&r0);
      MbarArriveExpectTx(bar(A::KV),65536);
      for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows) {
        TmaLoad4D(sk+s*A::Slab+r*128,km,bar(A::KV),s*64,hk,r0+r,batch);
        TmaLoad4D(sv+s*A::Slab+r*128,vm,bar(A::KV),s*64,hk,r0+r,batch);
      }
    }
    const int* pairs=sc.pairs+(batch*sc.nkt+kt)*sc.nqt;
    const int qfirst=sc.ranges?sc.ranges[(batch*sc.nkt+kt)*2]:0;
    const int qlast=sc.ranges?sc.ranges[(batch*sc.nkt+kt)*2+1]:sc.nqt-1;
    float next_l=-INFINITY,next_d=0.f;
    if(tid<128) {
      int first_qt,first_gh;
      if(AsyncNextRound(pairs,p.group,qlast+1,p.group-1,first_qt,first_gh)) {
        const int64_t ix=(int64_t(batch)*p.query_heads+hk*p.group)*p.q_length+first_qt*128+tid;
        const float l=p.lse_in[ix]; next_l=isnan(l)?l:(isfinite(l)?-l*pt::kLog2e:-INFINITY);
        next_d=p.delta[ix];
      }
    }
    int round=0;
    for(int qt=qlast;qt>=qfirst;--qt) {
      const int pair=pairs[qt];
      if(pair<0) continue;
      const int ord=pair>>1;
      uint32_t vm[2]={0xffffffffu,0xffffffffu};
      const bool full_tile=(pair&1)!=0;
      if(warp<8) {
        if(!full_tile) {
          const int key=kb+(warp%4)*32+lane;
#pragma unroll
          for(int blk=0;blk<2;++blk) {
            const int q0=(warp/4)*64+blk*32; uint32_t mask=0;
#pragma unroll
            for(int x=0;x<8;++x) {
              const int64_t qi=int64_t(batch)*p.q_length+qt*128+q0+x*4;
              const int4 l=*reinterpret_cast<const int4*>(p.row_lo+qi);
              const int4 h=*reinterpret_cast<const int4*>(p.row_hi+qi);
              if(key>=l.x&&key<=h.x) mask|=1u<<(x*4);
              if(key>=l.y&&key<=h.y) mask|=1u<<(x*4+1);
              if(key>=l.z&&key<=h.z) mask|=1u<<(x*4+2);
              if(key>=l.w&&key<=h.w) mask|=1u<<(x*4+3);
            }
            vm[blk]=mask;
          }
        }
        // Ensure all cached masks are read before the next tile rewrites bounds.
        AsyncPackSync();
      }
      for(int gh=0;gh<p.group;++gh,++round) {
        const int hq=hk*p.group+gh; const uint32_t ph=round&1u;
        const int qs=round%A::QStages; const uint32_t qph=(round/A::QStages)&1u;
        unsigned char* sqr=sq+qs*32768;
        int next_qt,next_gh;
        const bool has_next=AsyncNextRound(pairs,p.group,qt,gh,next_qt,next_gh);
        if(warp==8) {
          if(lane==0) {
            if(A::QStages==1) {
              if(round) MbarWait(bar(A::OFree),(round-1)&1u);
              MbarArriveExpectTx(bar(A::LG),32768);
              for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows)
                TmaLoad4D(sg+s*A::Slab+r*128,&lp.maps.dy,bar(A::LG),s*64,hq,qt*128+r,batch);
              if(round) MbarWait(bar(A::QFree),(round-1)&1u);
              MbarArriveExpectTx(bar(A::LQ),32768);
              for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows)
                TmaLoad4D(sq+s*A::Slab+r*128,&lp.maps.q,bar(A::LQ),s*64,hq,qt*128+r,batch);
            } else {
            if(round==0) {
              MbarArriveExpectTx(bar(A::LQ),32768);
              for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows)
                TmaLoad4D(sq+s*A::Slab+r*128,&lp.maps.q,bar(A::LQ),s*64,hq,qt*128+r,batch);
            }
            // Aliased G holds dS until the prior dQ has consumed it.
            if(round) MbarWait(bar(A::SgDsUnion?A::DQReady:A::OFree),(round-1)&1u);
            MbarArriveExpectTx(bar(A::LG),32768);
            for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows)
              TmaLoad4D(sg+s*A::Slab+r*128,&lp.maps.dy,bar(A::LG),s*64,hq,qt*128+r,batch);
            if(has_next) {
              const int ns=(round+1)%A::QStages;
              const int reuse_round=round+1-A::QStages;
              if(reuse_round>=0) MbarWait(bar(A::QFree+ns),(reuse_round/A::QStages)&1u);
              MbarArriveExpectTx(bar(A::LQ+ns),32768);
              for(int s=0;s<2;++s) for(int r=0;r<128;r+=kTmaRows)
                TmaLoad4D(sq+ns*32768+s*A::Slab+r*128,&lp.maps.q,bar(A::LQ+ns),s*64,hk*p.group+next_gh,next_qt*128+r,batch);
            }
            }
          }
        } else if(warp==9) {
          // One issuer: score may overlap G loading, but must not clobber
          // the preceding dQ TMEM tile until its drain has completed.
          if(round==0) MbarWait(bar(A::KV),0);
          auto issue_score=[&]() {
            if(round) MbarWait(bar(A::DQDrained),(round-1)&1u);
            MbarWait(bar(A::LQ+qs),qph); TmemFenceAfterSync(); __syncwarp();
            if(lane==0) {
              const uint64_t kd=MakeSmemDesc(SmemAddr(sk)).value,qd=MakeSmemDesc(SmemAddr(sqr)).value;
#pragma unroll
              for(int k=0;k<8;++k) {
                const int off=((k/4)*A::Slab+(k%4)*32)/16;
                MmaSsRaw(tb+256,kd+off,qd+off,sid,k!=0);
              }
              MmaCommitRaw(bar(A::SF));
            }
          };
          auto issue_dp=[&]() {
            MbarWait(bar(A::LG),ph); TmemFenceAfterSync(); __syncwarp();
            if(lane==0) {
              const uint64_t vd=MakeSmemDesc(SmemAddr(sv)).value,gd=MakeSmemDesc(SmemAddr(sg)).value;
#pragma unroll
              for(int k=0;k<8;++k) {
                const int off=((k/4)*A::Slab+(k%4)*32)/16;
                MmaSsRaw(tb+384,vd+off,gd+off,sid,k!=0);
              }
              MmaCommitRaw(bar(A::DPF));
            }
          };
#if XATTN_FUSED_SCORE_FIRST
          issue_score(); issue_dp();
#else
          issue_dp(); issue_score();
#endif
          MbarWait(bar(A::PF),ph); TmemFenceAfterSync(); __syncwarp();
          if(lane==0) {
            const uint64_t gd=MakeSmemDesc(SmemAddr(sg),A::Slab/16,64).value;
#pragma unroll
            for(int k=0;k<8;++k) MmaTsRaw(tb+128,tb+kvr128::PackedCol(256,k),gd+k*128,gid,round!=0||k!=0);
            MmaCommitRaw(bar(A::OFree));
          }
          MbarWait(bar(A::DSF),ph); TmemFenceAfterSync(); __syncwarp();
          if(lane==0) {
            IssueDq(tb+256,sd,sk,fmt);
            MmaCommitRaw(bar(A::DQReady));
            const uint64_t qd=MakeSmemDesc(SmemAddr(sqr),A::Slab/16,64).value;
#pragma unroll
            for(int k=0;k<8;++k) MmaTsRaw(tb,tb+kvr128::PackedCol(384,k),qd+k*128,gid,round!=0||k!=0);
            MmaCommitRaw(bar(A::QFree+qs));
          }
        } else if(warp<8) {
          if(tid<128) { nl[tid]=next_l; dl[tid]=next_d; }
          AsyncPackSync();
          // Keep next round's statistics in registers while this round computes.
          if(tid<128 && has_next) {
            const int64_t ix=(int64_t(batch)*p.query_heads+hk*p.group+next_gh)*p.q_length+next_qt*128+tid;
            const float l=p.lse_in[ix]; next_l=isnan(l)?l:(isfinite(l)?-l*pt::kLog2e:-INFINITY);
            next_d=p.delta[ix];
          }
          float pe[2][32];
          MbarWait(bar(A::SF),ph); TmemFenceAfterSync();
#pragma unroll
          for(int blk=0;blk<2;++blk) {
            const int q0=(warp/4)*64+blk*32; uint32_t packed[16];
            TmemLoad32(lane_base|(tb+256+q0),pe[blk]); TmemWaitLd();
            if(full_tile) kvr128::PStageFullInPlace<E>(pe[blk],nl+q0,p.scale_log2,packed);
            else kvr128::PStageVmInPlace<E>(pe[blk],nl+q0,vm[blk],p.scale_log2,packed);
            dkpipe::TmemStore16(lane_base|(tb+256+q0),packed);
          }
          TmemWaitSt(); TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::PF));
          MbarWait(bar(A::DPF),ph);
          // Legacy two-Q alias must release the prior publication before dS.
          if(A::SoDsUnion && round) MbarWait(bar(A::SdQFree),(round-1)&1u);
          TmemFenceAfterSync();
          uint32_t dsv[2][16];
#pragma unroll
          for(int blk=0;blk<2;++blk) {
            const int q0=(warp/4)*64+blk*32; float dp[32];
            TmemLoad32(lane_base|(tb+384+q0),dp); TmemWaitLd();
            if(full_tile) kvr128::DsStage<E,false>(pe[blk],dp,dl+q0,0xffffffffu,dsv[blk]);
            else kvr128::DsStage<E,true>(pe[blk],dp,dl+q0,vm[blk],dsv[blk]);
            dkpipe::TmemStore16(lane_base|(tb+384+q0),dsv[blk]);
            if(!A::SgDsUnion) TransposeDs(sd,(warp%4)*32+lane,q0,dsv[blk]);
          }
          if(A::SgDsUnion) {
            // Compute both packed blocks while dV reads G; only shared
            // writes need to wait for dV's completion of that read.
            MbarWait(bar(A::OFree),ph); TmemFenceAfterSync();
#pragma unroll
            for(int blk=0;blk<2;++blk)
              TransposeDs(sd,(warp%4)*32+lane,(warp/4)*64+blk*32,dsv[blk]);
          }
          TmemWaitSt(); TmemFenceBeforeSync(); FenceProxyAsyncShared();
          dvpipe::MbarArrive(bar(A::DSF));
          MbarWait(bar(A::DQReady),ph);
          // Separate so needs its own publication-release wait at drain.
          if(!A::SoDsUnion && round) MbarWait(bar(A::SdQFree),(round-1)&1u);
          TmemFenceAfterSync();
          const int row=tid&127;
#pragma unroll
          for(int blk=0;blk<2;++blk) {
            const int c=(warp/4)*64+blk*32;
            float vals[32]; TmemLoad32(lane_base|(tb+256+c),vals); TmemWaitLd();
#if XATTN_FUSED_AOS4
#pragma unroll
            for(int x=0;x<32;x+=4) reinterpret_cast<float4*>(so)[((c+x)/4)*128+row]=
                make_float4(vals[x],vals[x+1],vals[x+2],vals[x+3]);
#else
#pragma unroll
            for(int x=0;x<32;++x) so[row*128+c+x]=vals[x];
#endif
          }
          TmemFenceBeforeSync(); FenceProxyAsyncShared();
          dvpipe::MbarArrive(bar(A::DQDrained));
          dvpipe::MbarArrive(bar(A::DQStaged));
          // Protect stats against the following round's writers.
          AsyncPackSync();
        } else if(lane==0) {
          MbarWait(bar(A::DQStaged),ph);
          const int stripe=kt%SCA_H6_STRIPES;
          int* turn=sc.turns+(stripe*sc.nqt+qt)*p.group+gh;
          int spins=0;
          while(Acquire(turn)!=ord) { if(++spins>=4) __nanosleep(16); }
#ifndef XATTN_FUSED_EARLY_FREE
#define XATTN_FUSED_EARLY_FREE 1
#endif
#if XATTN_FUSED_EARLY_FREE
          PublishStart(sc.dq+((int64_t(stripe)*sc.nqt+qt)*p.group+gh)*16384,so,ord==0);
          // Source reuse is independent of destination visibility.
          asm volatile("cp.async.bulk.wait_group.read 0;" :::"memory");
          dvpipe::MbarArrive(bar(A::SdQFree));
          asm volatile("cp.async.bulk.wait_group 0;" :::"memory");
          Release(turn,ord+1);
#else
          Publish(sc.dq+((int64_t(stripe)*sc.nqt+qt)*p.group+gh)*16384,so,ord==0);
          Release(turn,ord+1);
          dvpipe::MbarArrive(bar(A::SdQFree));
#endif
        }
      }
    }
    // Drain outstanding last dK, TMA (including empty tiles) before resetting barriers.
    if(warp==9) {
      MbarWait(bar(A::KV),0);
      if(round) MbarWait(bar(A::QFree+((round-1)%A::QStages)),((round-1)/A::QStages)&1u);
    }
    TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
    if(warp<8) {
      const int row=(warp%4)*32+lane,j=kb+row; const bool is_k=warp<4;
      const bool prev=kb<p.prev_length;
      const bool store_tma=prev?lp.maps.has_dprev_kv_map:lp.maps.has_dkv_map;
      unsigned char* sout=is_k?sk:sv;
      void* out;
      if(j<p.prev_length) out=KeyGradRow<E,false>(is_k?p.dprev_k:p.dprev_v,(int64_t(batch)*p.prev_length+j)*p.kv_heads+hk,128);
      else out=KeyGradRow<E,false>(is_k?p.dk:p.dv,(int64_t(batch)*p.k_length+j-p.prev_length)*p.kv_heads+hk,128);
#pragma unroll
      for(int c=0;c<128;c+=32) {
        float vals[32];
        if(round) { TmemLoad32(lane_base|(tb+(is_k?0:128)+c),vals); TmemWaitLd(); }
        else {
#pragma unroll
          for(int x=0;x<32;++x) vals[x]=0.f;
        }
        if(store_tma) {
          union { uint4 v[4]; uint32_t w[16]; } packed;
          const float2 mul=make_float2(is_k?p.scale:1.f,is_k?p.scale:1.f);
#pragma unroll
          for(int x=0;x<16;++x) {
            const float2 m=pt::MulX2(make_float2(vals[2*x],vals[2*x+1]),mul);
            packed.w[x]=pt::Pack2Fast<E>::Of(m.x,m.y);
          }
          uint4* chunks=reinterpret_cast<uint4*>(sout+(c/64)*A::Slab+row*128);
#pragma unroll
          for(int x=0;x<4;++x) chunks[((c%64)/8+x)^(row&7)]=packed.v[x];
        } else StoreKeyGrad32<E,false>(out,c,128,vals,is_k?p.scale:1.f);
      }
      if(store_tma) {
        FenceProxyAsyncShared(); AsyncPackSync();
        if(tid==0) {
          const CUtensorMap* km=prev?&lp.maps.dprev_k:&lp.maps.dk;
          const CUtensorMap* vm=prev?&lp.maps.dprev_v:&lp.maps.dv;
          const int keyrow=prev?kb:kb-p.prev_length;
#pragma unroll
          for(int s=0;s<2;++s) {
#pragma unroll
            for(int rr=0;rr<128;rr+=kTmaRows) {
              TmaStoreAtom(km,SmemAddr(sk)+s*A::Slab+rr*128,s*64,hk,keyrow+rr,batch);
              TmaStoreAtom(vm,SmemAddr(sv)+s*A::Slab+rr*128,s*64,hk,keyrow+rr,batch);
            }
          }
          TmaStoreCommit();
          asm volatile("cp.async.bulk.wait_group 0;":::"memory");
        }
      }
    }
    TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
  }
  TmemFenceBeforeSync(); __syncthreads(); TmemFenceAfterSync();
  if(warp==0) TmemDealloc(tb,512);
}
} // namespace fused_cohort
} // namespace xattn::ops::flash_sca_native::umma
