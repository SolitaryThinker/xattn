#ifndef SCA_H11_K2
#define SCA_H11_K2 1
#endif
static_assert(SCA_H11_K2 == 0 || SCA_H11_K2 == 1);
#if SCA_H11_K2
#include "flash_sca/native/fused_cohort_k2.cuh"
#else
#include "flash_sca/native/fused_cohort_async.cuh"
#endif
#ifndef SCA_H6_CORE_CTAS
#define SCA_H6_CORE_CTAS 0
#endif
static_assert(SCA_H6_CORE_CTAS >= 0);
#ifndef XATTN_FUSED_ASYNC
#define XATTN_FUSED_ASYNC 1
#endif

namespace xattn::ops::flash_sca_native::umma {
bool CanLaunchFusedCohort(const UmmaLaunchParams& lp, bool allow_analytic) {
  const Params& p=lp.params;
#if SCA_H36_FP16_DQ && (SCA_H14_PERSIST || !SCA_H11_K2 || !SCA_H36_SEP_DS)
  // H36 currently supports only the nonpersistent K2 core with separated dS buffer.
  return false;
#endif
  // Pure predicate: no CUDA API calls, allocation, or kernel launches.
#if SCA_K2_COUNT_MMA || SCA_K2_ROUND_META
  // Bound every round index and r+1, including the table-free path.
  if (p.group < 1 || p.q_length < 1 || p.q_length > INT_MAX ||
      (p.q_length + 127) / 128 > INT_MAX / p.group) return false;
#endif
  const int64_t nqt = (p.q_length + 127) / 128;
  const int64_t nkt = (p.total_length + 127) / 128;
  const int64_t persist_slots = SCA_H14_PERSIST ? SCA_H14_SLOTS : 1;
  const int64_t min_stripes =
      ((SCA_H14_ADAPTIVE || SCA_H36_RUNTIME_STRIPES) && !SCA_H14_PERSIST) ? 1LL : int64_t(SCA_H6_STRIPES);
  const int64_t dq_bytes = nqt * p.group * 16384LL * (SCA_H36_FP16_DQ ? 2LL : 4LL) * min_stripes * persist_slots;
  const int64_t delta_bytes = (p.delta_source == DeltaSource::kCompute)
      ? (p.batch * p.query_heads * p.q_length * 4LL) : 0LL;
  const int64_t analytic_bytes = (allow_analytic && !p.row_lo && !p.row_hi)
      ? (p.batch * p.q_length * 8LL + 1024LL) : 0LL;
  const int64_t meta_bytes = (p.batch * nkt * nqt + p.batch * nkt * 2 + p.batch * nqt * 2 +
      nqt * p.group * (min_stripes + 2) * persist_slots + 256) * 4LL + 65536LL;
  const int64_t h36_bytes = SCA_H36_FP16_DQ
      ? (p.batch * p.kv_heads * p.total_length * 4LL +
         ((p.batch * p.kv_heads * nkt * 2 * 4LL + 15LL) / 16LL) * 16LL +
         p.batch * nqt * p.query_heads * 128LL +
         ((p.batch * nqt * p.query_heads + 15) / 16) * 16LL + 16LL)
      : 0LL;
  // 512 MiB cap accommodates 131K context across G=3..6 on 288 GiB B300 (with Stripes=1 fallback above).
  const int64_t cap_bytes = 512LL * 1024 * 1024;
  const bool has_explicit_bounds =
      p.row_lo && p.row_hi &&
      (reinterpret_cast<uintptr_t>(p.row_lo) & 15u) == 0u &&
      (reinterpret_cast<uintptr_t>(p.row_hi) & 15u) == 0u;
  const bool has_analytic_bounds = allow_analytic && !p.row_lo && !p.row_hi;
  return p.element==Element::kBFloat16 && p.qk_dim==128 && p.value_dim==128 &&
      p.batch>0 && p.batch<=65535 &&
      (!SCA_H36_FP16_DQ || p.query_heads<=256) &&
      p.group>=1 && p.group<=64 && p.q_length>0 && p.k_length>0 && p.prev_length>=0 &&
      nkt <= (48 * 1024 / int(sizeof(int)) - 256) &&
      (dq_bytes + delta_bytes + analytic_bytes + meta_bytes + h36_bytes <= cap_bytes) &&
      p.q_length%128==0 && p.k_length%128==0 && p.prev_length%128==0 &&
      p.total_length==p.prev_length+p.k_length && !lp.maps.packed_kv &&
      (has_explicit_bounds || has_analytic_bounds) &&
      !p.q_segment && !p.k_segment &&
      !p.key_grads_fp32 && p.lse_in && p.delta && p.dq && p.dk && p.dv &&
      (!p.prev_length || (p.dprev_k && p.dprev_v));
}
cudaError_t LaunchFusedCohort(const UmmaLaunchParams& lp,const FusedCohortScratch& sc,
                             int b,int hk,cudaStream_t stream) {
  if((SCA_H36_FP16_DQ && (!sc.h36_shifts || !sc.h36_partials || !sc.h36_do_nf || !sc.h36_row_kv || !sc.h36_any_special)) || !ValidFusedStripes(sc) || !CanLaunchFusedCohort(lp) || !sc.dq || !sc.pairs || !sc.turns || !sc.counter ||
     sc.nqt!=lp.params.q_length/128 || sc.nkt!=lp.params.total_length/128 ||
     b<0 || b>=lp.params.batch || hk<0 || hk>=lp.params.kv_heads)
    return cudaErrorInvalidValue;
#if !SCA_H11_K2
  if (FusedStripeCount(sc) != SCA_H6_STRIPES) return cudaErrorInvalidValue;
#endif
  int dev=0; cudaError_t e=cudaGetDevice(&dev);
  if(e!=cudaSuccess) return e;
  static thread_local int configured_device=-1, sms=0;
  if(configured_device!=dev) {
    e=cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,dev);
    if(e!=cudaSuccess) return e;
#if SCA_H11_K2
#if (SCA_H14_ADAPTIVE || SCA_H36_RUNTIME_STRIPES) && !SCA_H14_PERSIST
    e=cudaFuncSetAttribute(fused_cohort::K2CoreT<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::K2Plan::Bytes);
    if(e!=cudaSuccess) return e;
    e=cudaFuncSetAttribute(fused_cohort::K2CoreSlowT<1>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::K2Plan::Bytes);
    if(e!=cudaSuccess) return e;
    e=cudaFuncSetAttribute(fused_cohort::K2CoreT<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::K2Plan::Bytes);
    if(e!=cudaSuccess) return e;
    e=cudaFuncSetAttribute(fused_cohort::K2CoreSlowT<2>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::K2Plan::Bytes);
    if(e!=cudaSuccess) return e;
#endif
    e=cudaFuncSetAttribute(fused_cohort::K2CoreT<SCA_H6_STRIPES>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::K2Plan::Bytes);
    if(e!=cudaSuccess) return e;
    e=cudaFuncSetAttribute(fused_cohort::K2CoreSlowT<SCA_H6_STRIPES>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::K2Plan::Bytes);
#elif XATTN_FUSED_ASYNC
    e=cudaFuncSetAttribute(fused_cohort::AsyncCore,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::AsyncPlan::Bytes);
#else
    e=cudaFuncSetAttribute(fused_cohort::Core,cudaFuncAttributeMaxDynamicSharedMemorySize,
                           fused_cohort::Plan::Bytes);
#endif
    if(e!=cudaSuccess) return e;
    configured_device=dev;
  }
  int grid=sc.nkt<sms?sc.nkt:sms;
  if constexpr (SCA_H6_CORE_CTAS > 0)
    grid = grid < SCA_H6_CORE_CTAS ? grid : SCA_H6_CORE_CTAS;
#if SCA_H11_K2
#if (SCA_H14_ADAPTIVE || SCA_H36_RUNTIME_STRIPES) && !SCA_H14_PERSIST
  if (sc.stripes == 1) {
    fused_cohort::K2CoreT<1><<<grid,512,fused_cohort::K2Plan::Bytes,stream>>>(lp,sc,b,hk);
    fused_cohort::K2CoreSlowT<1><<<grid,512,fused_cohort::K2Plan::Bytes,stream>>>(lp,sc,b,hk);
  } else if (sc.stripes == 2) {
    fused_cohort::K2CoreT<2><<<grid,512,fused_cohort::K2Plan::Bytes,stream>>>(lp,sc,b,hk);
    fused_cohort::K2CoreSlowT<2><<<grid,512,fused_cohort::K2Plan::Bytes,stream>>>(lp,sc,b,hk);
  } else
#endif
  {
    fused_cohort::K2CoreT<SCA_H6_STRIPES><<<grid,512,fused_cohort::K2Plan::Bytes,stream>>>(lp,sc,b,hk);
    fused_cohort::K2CoreSlowT<SCA_H6_STRIPES><<<grid,512,fused_cohort::K2Plan::Bytes,stream>>>(lp,sc,b,hk);
  }
#elif XATTN_FUSED_ASYNC
  fused_cohort::AsyncCore<<<grid,352,fused_cohort::AsyncPlan::Bytes,stream>>>(lp,sc,b,hk);
#else
  fused_cohort::Core<<<grid,256,fused_cohort::Plan::Bytes,stream>>>(lp,sc,b,hk);
#endif
  return cudaGetLastError();
}

cudaError_t LaunchFusedCohortPersistent(const UmmaLaunchParams& lp, const FusedCohortScratch& sc,
                                        cudaStream_t stream) {
#if SCA_H11_K2 && SCA_H14_PERSIST
  if (!CanLaunchFusedCohort(lp) || !sc.dq || !sc.pairs || !sc.turns || !sc.counter ||
      !sc.epochs || !sc.stripes_done || !sc.live_epoch_base || !sc.present_masks ||
      !lp.params.dq || sc.nqt != lp.params.q_length / 128 || sc.nkt != lp.params.total_length / 128)
    return cudaErrorInvalidValue;
  int dev = 0;
  cudaError_t e = cudaGetDevice(&dev);
  if (e != cudaSuccess) return e;
  static thread_local int configured_device = -1, sms = 0;
  if (configured_device != dev) {
    e = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (e != cudaSuccess) return e;
    e = cudaFuncSetAttribute(fused_cohort::K2CorePersist,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             fused_cohort::K2Plan::Bytes);
    if (e != cudaSuccess) return e;
    configured_device = dev;
  }
  const int64_t total_tasks = int64_t(lp.params.batch) * lp.params.kv_heads * sc.nkt;
  int grid = static_cast<int>(total_tasks < sms ? total_tasks : sms);
  if constexpr (SCA_H6_CORE_CTAS > 0)
    grid = grid < SCA_H6_CORE_CTAS ? grid : SCA_H6_CORE_CTAS;
  fused_cohort::K2CorePersist<<<grid, 512, fused_cohort::K2Plan::Bytes, stream>>>(lp, sc);
  return cudaGetLastError();
#else
  (void)lp; (void)sc; (void)stream;
  return cudaErrorInvalidValue;
#endif
}
} // namespace xattn::ops::flash_sca_native::umma
