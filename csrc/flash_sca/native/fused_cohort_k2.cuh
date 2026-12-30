#pragma once
#include "flash_sca/native/fused_cohort.h"
// H14: 16-warp non-reconverging setmaxnreg Dedicated-4-Warp-Drain + SS-dK + 2Q+2dO +
// Dual-Publisher (4x16 KiB ping-pong SO wait_group.read 1) + Single-Launch Persistent
// per-(qt,gh) live_epoch recycling with inline 128-thread Drain-owned AoS4 finalization.
#ifndef K2_DUAL_PUBLISHER
#define K2_DUAL_PUBLISHER 1
#endif
static_assert(K2_DUAL_PUBLISHER == 0 || K2_DUAL_PUBLISHER == 1);
#ifndef K2_DUAL_PP16
#define K2_DUAL_PP16 1
#endif
static_assert(K2_DUAL_PP16 == 0 || K2_DUAL_PP16 == 1);
#ifndef K2_DOUBLE_DL
#define K2_DOUBLE_DL 0
#endif
static_assert(K2_DOUBLE_DL == 0 || K2_DOUBLE_DL == 1);
#ifndef K2_BATCH_TMLD
#define K2_BATCH_TMLD 0
#endif
static_assert(K2_BATCH_TMLD == 0 || K2_BATCH_TMLD == 1);
#ifndef SCA_K2_TURN_SKEW
#define SCA_K2_TURN_SKEW 1
#endif
static_assert(SCA_K2_TURN_SKEW == 0 || SCA_K2_TURN_SKEW == 1);
#ifndef SCA_K2_PUB_ELECT
#define SCA_K2_PUB_ELECT 1
#endif
static_assert(SCA_K2_PUB_ELECT == 0 || SCA_K2_PUB_ELECT == 1);
#ifndef K2_LATE_ACQ
#define K2_LATE_ACQ 1
#endif
static_assert(K2_LATE_ACQ == 0 || K2_LATE_ACQ == 1);
// W95: keep the two H36 groups but move four AoS4 planes to group 1.
#ifndef SCA_K2_PUB12
#define SCA_K2_PUB12 1
#endif
static_assert(SCA_K2_PUB12 == 0 || SCA_K2_PUB12 == 1);
static_assert(!SCA_K2_PUB12 || K2_LATE_ACQ, "keep acquisition after first ready");
#ifndef K2_LATE_S
#define K2_LATE_S 0
#endif
static_assert(K2_LATE_S == 0 || K2_LATE_S == 1);
// W52: isolated dedicated dO/dS control; compatible with vectorized H36 scan.
#ifndef SCA_H36_SEP_DS
#define SCA_H36_SEP_DS SCA_H36_FP16_DQ
#endif
static_assert(SCA_H36_SEP_DS == 0 || SCA_H36_SEP_DS == 1);
static_assert(!SCA_H36_SEP_DS || !K2_LATE_S, "H36 SEP_DS requires baseline S scheduling");
// Fast K2 only. Independent switches for descriptor decode and single issue.
#ifndef SCA_K2_PREDECODE
#define SCA_K2_PREDECODE SCA_H36_SEP_DS
#endif
#ifndef SCA_K2_MMA_ELECT
#define SCA_K2_MMA_ELECT SCA_H36_SEP_DS
#endif
static_assert(SCA_K2_PREDECODE == 0 || SCA_K2_PREDECODE == 1);
static_assert(SCA_K2_MMA_ELECT == 0 || SCA_K2_MMA_ELECT == 1);
static_assert(!SCA_K2_PREDECODE || SCA_H36_SEP_DS);
#ifndef K2_SPIN_SLEEP
#define K2_SPIN_SLEEP 16
#endif
#include "flash_sca/native/fused_cohort.cuh"
static_assert(!SCA_H36_SEP_DS || SCA_H36_FP16_DQ, "SEP_DS is isolated to H36");
static_assert(!SCA_H36_FP16_DQ || SCA_H36_SEP_DS,
              "H36 requires SCA_H36_SEP_DS=1 for partial-tile non-finite isolation");
#ifndef K2_CHUNK32
#define K2_CHUNK32 1
#endif
#ifndef K2_PIPE
#define K2_PIPE 0
#endif
static_assert(K2_CHUNK32 == 0 || K2_CHUNK32 == 1);
static_assert(K2_PIPE == 0 || K2_PIPE == 1);
static_assert(!SCA_H36_FP16_DQ || (K2_DUAL_PUBLISHER && K2_DUAL_PP16),
              "H36 requires dual publisher and two SO slices");
static_assert(!K2_DUAL_PUBLISHER || (K2_CHUNK32 == 1 && K2_PIPE == 0),
              "dual publisher requires per-round full completion");
#ifdef K2_PERSIST_NOTURN
static_assert(K2_PERSIST_NOTURN == 0, "ordered stripe-local turns required");
#endif

namespace xattn::ops::flash_sca_native::umma {
namespace fused_cohort {

struct K2Plan : Plan {
  static constexpr int Q = 0, G = 65536, K = 131072, V = 163840, SO = 196608, Ctrl = 229376;
  enum {
    KV = 0, LQ0, LQ1, LG0, LG1, SF, PF, DPF, DSF,
    OFree0, OFree1, QFree0, QFree1,
    DQReady, DQDrained,
    SliceReady00, SliceReady01, SliceReady10, SliceReady11,
    SliceFree0, SliceFree1, FinalReq,
    Count
  };
  static constexpr int DSFree = OFree1;
  static constexpr int DS = G + 32768;
  static constexpr int Bars = Ctrl + 32;
  static constexpr int Stats = Ctrl + 224;
  static constexpr int Bytes = 231424;
};
static_assert(K2Plan::Bars + 8 * K2Plan::Count <= K2Plan::Stats);
static_assert(K2Plan::Stats + (K2_DOUBLE_DL ? 1536 : 1024) + 32 <= K2Plan::Bytes);

__device__ __forceinline__ int K2NextRound(const int* pairs, int group, int qt, int gh, int& ngh) {
  if (gh + 1 < group) { ngh = gh + 1; return qt; }
  ngh = 0;
  for (int nqt = qt - 1; nqt >= 0; --nqt) if (pairs[nqt] >= 0) return nqt;
  return -1;
}

#ifndef SCA_K2_BOUND_QT
#define SCA_K2_BOUND_QT 1
#endif
static_assert(SCA_K2_BOUND_QT == 0 || SCA_K2_BOUND_QT == 1);

// Advance a *live* fast round, including Pack's stats lookahead. BuildKtRanges
// takes the min/max of pairs[qt] >= 0 for this same (batch, kt) before any
// cohort runs. Nothing below qfirst can be live, but gaps inside are legal.
// Null ranges use qfirst=0. The initial search still handles a dead qlast.
__device__ __forceinline__ int K2NextFast(const int* pairs, int group, int qt,
                                          int gh, int& ngh, int qfirst) {
#if SCA_K2_BOUND_QT
  if (gh + 1 < group) { ngh = gh + 1; return qt; }
  ngh = 0;
  for (int next = qt - 1; next >= qfirst; --next) if (pairs[next] >= 0) return next;
  return -1;
#else
  return K2NextRound(pairs, group, qt, gh, ngh);
#endif
}

__device__ __forceinline__ void K2PackSync() { asm volatile("barrier.sync 1, 256;" ::: "memory"); }
__device__ __forceinline__ void K2DrainSync() { asm volatile("barrier.sync 2, 128;" ::: "memory"); }
__device__ __forceinline__ void K2AllSync() { asm volatile("barrier.sync 0, 512;" ::: "memory"); }

template <int BYTES>
__device__ __forceinline__ void PubChunk(float* dst, float* src, bool first) {
  const uint32_t sa = SmemAddr(src);
  if (first) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 :: "l"(dst), "r"(sa), "n"(BYTES) : "memory");
  } else {
    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
                 :: "l"(dst), "r"(sa), "n"(BYTES) : "memory");
  }
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

#if SCA_H36_FP16_DQ
// FP16 AoS4 keeps the FP32 path's logical indexing; each quartet is 8 bytes.
template <int BYTES>
__device__ __forceinline__ void H36PubChunk(__half* dst, const void* src, bool first) {
  const uint32_t sa = SmemAddr(src);
  if (first) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 :: "l"(dst), "r"(sa), "n"(BYTES) : "memory");
  } else {
    asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [%0], [%1], %2;"
                 :: "l"(dst), "r"(sa), "n"(BYTES) : "memory");
  }
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
__device__ __forceinline__ uint32_t H36Pack2(float a, float b, float inv_scale) {
  union { __half2 h; uint32_t u; } bits;
  bits.h = __floats2half2_rn(__fmul_rn(a, inv_scale), __fmul_rn(b, inv_scale));
  return bits.u;
}
#endif

__device__ __forceinline__ float4 LdGlobalCgF4(const float* ptr) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ uint32_t K2NfMask2(uint32_t w) {
  return ((w & 0x7f807f80u) + 0x00800080u) & 0x80008000u;
}
__device__ __forceinline__ uint32_t K2Sanitize2(uint32_t w) {
  const uint32_t nf = K2NfMask2(w);
  if (nf == 0u) return w;
  if (nf & 0x00008000u) w &= 0xffff0000u;
  if (nf & 0x80000000u) w &= 0x0000ffffu;
  return w;
}
__device__ __forceinline__ uint4 K2SanitizeU4(uint4 v) {
  v.x = K2Sanitize2(v.x);
  v.y = K2Sanitize2(v.y);
  v.z = K2Sanitize2(v.z);
  v.w = K2Sanitize2(v.w);
  return v;
}
__device__ __forceinline__ float K2SynthProb(uint32_t p_pos, uint32_t p_nan, int x) {
  if ((p_nan >> x) & 1u) return __int_as_float(0x7fc00000);
  return ((p_pos >> x) & 1u) ? 1.f : 0.f;
}
__device__ __forceinline__ const __nv_bfloat16* K2OrigKeyPtr(const Params& p, int batch, int hk, int key_idx) {
  if (p.prev_length > 0 && key_idx < p.prev_length) {
    const Operand& op = p.prev_k;
    return static_cast<const __nv_bfloat16*>(op.ptr) + int64_t(batch) * op.batch_stride +
           int64_t(key_idx) * op.row_stride + int64_t(hk) * op.head_stride;
  }
  const Operand& op = p.k;
  const int64_t lr = int64_t(key_idx) - p.prev_length;
  return static_cast<const __nv_bfloat16*>(op.ptr) + int64_t(batch) * op.batch_stride +
         lr * op.row_stride + int64_t(hk) * op.head_stride;
}
__device__ __forceinline__ const __nv_bfloat16* K2OrigQPtr(const Params& p, int batch, int hq, int q_idx) {
  const Operand& op = p.q;
  return static_cast<const __nv_bfloat16*>(op.ptr) + int64_t(batch) * op.batch_stride +
         int64_t(q_idx) * op.row_stride + int64_t(hq) * op.head_stride;
}
__device__ __forceinline__ const __nv_bfloat16* K2OrigDyPtr(const Params& p, int batch, int hq, int q_idx) {
  return static_cast<const __nv_bfloat16*>(p.dy) +
         ((int64_t(batch) * p.q_length + q_idx) * p.query_heads + hq) * 128;
}
__device__ __noinline__ static uint4 K2ExtractProbMasks2Tmem(uint32_t tmem_half_base) {
  uint32_t pm0 = 0u, nm0 = 0u, pm1 = 0u, nm1 = 0u;
#pragma unroll 1
  for (int blk = 0; blk < 2; ++blk) {
    uint32_t pm = 0u, nm = 0u;
    const uint32_t base = tmem_half_base + static_cast<uint32_t>(blk * 32);
#pragma unroll 1
    for (int w = 0; w < 16; ++w) {
      const uint32_t packed_w = __float_as_uint(kvr128::TmemLoad1(base + static_cast<uint32_t>(w)));
      const float p0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(packed_w & 0xffffu)));
      const float p1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(packed_w >> 16)));
      if (isnan(p0)) nm |= (1u << (2 * w));
      else if (p0 > 0.f) pm |= (1u << (2 * w));
      if (isnan(p1)) nm |= (1u << (2 * w + 1));
      else if (p1 > 0.f) pm |= (1u << (2 * w + 1));
    }
    if (blk == 0) { pm0 = pm; nm0 = nm; }
    else { pm1 = pm; nm1 = nm; }
  }
  return make_uint4(pm0, nm0, pm1, nm1);
}
__device__ __noinline__ static void K2SanitizeSqCold(uint4* sq_u4, uint32_t* sm_nf_q) {
  const int tid = threadIdx.x;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    const uint4 qv = sq_u4[k * 256 + tid];
    const uint32_t nf = K2NfMask2(qv.x) | K2NfMask2(qv.y) | K2NfMask2(qv.z) | K2NfMask2(qv.w);
    if (nf != 0u) sq_u4[k * 256 + tid] = K2SanitizeU4(qv);
  }
  atomicOr(sm_nf_q, 1u);
}
__device__ __forceinline__ static void K2ScanDrainNfK(
    const Params& p, int batch, int hk, int kb, int row_d, uint32_t* drain_nf_k) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint4* const krow =
      reinterpret_cast<const uint4*>(K2OrigKeyPtr(p, batch, hk, kb + row_d));
  uint32_t nf = 0u;
#pragma unroll 1
  for (int u = 0; u < 16; ++u) {
    const uint4 kv = krow[u];
    nf |= K2NfMask2(kv.x) | K2NfMask2(kv.y) | K2NfMask2(kv.z) | K2NfMask2(kv.w);
  }
  const uint32_t ballot = __ballot_sync(0xffffffffu, nf != 0u);
  if (lane == 0) drain_nf_k[warp - 8] = ballot;
  K2DrainSync();
}
__device__ __forceinline__ static void K2FixupDrainNfK(
    const Params& p, int batch, int hk, int kb, int cqt,
    uint32_t tb, const unsigned char* ds_smem, const uint32_t* drain_nf_k) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int row_d = (warp - 8) * 32 + lane;
  const uint32_t lane_base = uint32_t((warp & 3) * 32) << 16;
  const int q_abs = cqt * 128 + row_d;
  const auto bd = detail::RowBounds(p, batch, q_abs);
  const int klo = max(0, bd.lo - kb);
  const int khi = min(127, bd.hi - kb);
#pragma unroll 1
  for (int col = 0; col < 128; ++col) {
    float acc = kvr128::TmemLoad1(lane_base | (tb + 384u + static_cast<uint32_t>(col)));
    if (klo <= khi) {
      for (int w = 0; w < 4; ++w) {
        uint32_t m = drain_nf_k[w];
        while (m != 0u) {
          const int lk = w * 32 + (__ffs(m) - 1);
          m &= m - 1u;
          if (lk >= klo && lk <= khi) {
            const float kv = __bfloat162float(K2OrigKeyPtr(p, batch, hk, kb + lk)[col]);
            if (!isfinite(kv)) {
              const float ds_val = __bfloat162float(
                  *reinterpret_cast<const __nv_bfloat16*>(ds_smem + Swizzle(lk, row_d)));
              acc = fmaf(ds_val, kv, acc);
            }
          }
        }
      }
    }
    kvr128::TmemStore1(lane_base | (tb + 384u + static_cast<uint32_t>(col)), acc);
  }
  TmemWaitSt();
}
__device__ __noinline__ static void K2FixupRoundNfDo(
    const Params& p, int batch, int hq_r, int qt,
    uint32_t tb, uint32_t bar_ofree0, uint32_t ph,
    uint2 vm, uint2 pm0, uint2 pm1, uint32_t* pack_nf_mask) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t lane_base = uint32_t((warp & 3) * 32) << 16;
  MbarWait(bar_ofree0, ph); TmemFenceAfterSync();
  if (warp < 4) {
    const uint4* const dyrow = reinterpret_cast<const uint4*>(
        K2OrigDyPtr(p, batch, hq_r, qt * 128 + warp * 32 + lane));
    uint32_t nf = 0u;
#pragma unroll 1
    for (int u = 0; u < 16; ++u) {
      const uint4 dv = dyrow[u];
      nf |= K2NfMask2(dv.x) | K2NfMask2(dv.y) | K2NfMask2(dv.z) | K2NfMask2(dv.w);
    }
    const uint32_t ballot = __ballot_sync(0xffffffffu, nf != 0u);
    if (lane == 0) pack_nf_mask[warp] = ballot;
  }
  K2PackSync();
  for (int half_id = 0; half_id < 2; ++half_id) {
    if ((warp >> 2) == half_id) {
      const uint32_t hit0 = vm.x & pack_nf_mask[half_id * 2 + 0];
      const uint32_t hit1 = vm.y & pack_nf_mask[half_id * 2 + 1];
      if (__any_sync(0xffffffffu, (hit0 | hit1) != 0u)) {
        TmemFenceAfterSync();
        const uint64_t hit = (static_cast<uint64_t>(hit1) << 32) | hit0;
#pragma unroll 1
        for (int col = 0; col < 128; ++col) {
          float acc = kvr128::TmemLoad1(lane_base | (tb + 128u + static_cast<uint32_t>(col)));
          uint64_t m = hit;
          while (m != 0ull) {
            const int bit = __ffsll(static_cast<long long>(m)) - 1;
            m &= m - 1ull;
            const int q_local = half_id * 64 + bit;
            const float dyv = __bfloat162float(K2OrigDyPtr(p, batch, hq_r, qt * 128 + q_local)[col]);
            if (!isfinite(dyv)) {
              const float p_bf16 = (bit < 32) ? K2SynthProb(pm0.x, pm0.y, bit)
                                              : K2SynthProb(pm1.x, pm1.y, bit - 32);
              acc = fmaf(p_bf16, dyv, acc);
            }
          }
          kvr128::TmemStore1(lane_base | (tb + 128u + static_cast<uint32_t>(col)), acc);
        }
        TmemWaitSt(); TmemFenceBeforeSync();
      }
    }
    K2PackSync();
  }
}
__device__ __noinline__ static void K2FixupSmNfQ(
    const Params& p, int batch, int hq_r, int qt,
    uint32_t tb, uint32_t bar_qfree_st, uint32_t sph,
    uint2 vm, const unsigned char* ds_smem, uint32_t* pack_nf_mask) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t lane_base = uint32_t((warp & 3) * 32) << 16;
  MbarWait(bar_qfree_st, sph); TmemFenceAfterSync();
  if (warp < 4) {
    const uint4* const qrow = reinterpret_cast<const uint4*>(
        K2OrigQPtr(p, batch, hq_r, qt * 128 + warp * 32 + lane));
    uint32_t nf = 0u;
#pragma unroll 1
    for (int u = 0; u < 16; ++u) {
      const uint4 qv = qrow[u];
      nf |= K2NfMask2(qv.x) | K2NfMask2(qv.y) | K2NfMask2(qv.z) | K2NfMask2(qv.w);
    }
    const uint32_t ballot = __ballot_sync(0xffffffffu, nf != 0u);
    if (lane == 0) pack_nf_mask[warp] = ballot;
  }
  K2PackSync();
  for (int half_id = 0; half_id < 2; ++half_id) {
    if ((warp >> 2) == half_id) {
      const uint32_t hit0 = vm.x & pack_nf_mask[half_id * 2 + 0];
      const uint32_t hit1 = vm.y & pack_nf_mask[half_id * 2 + 1];
      if (__any_sync(0xffffffffu, (hit0 | hit1) != 0u)) {
        TmemFenceAfterSync();
        const int key_local = (warp & 3) * 32 + lane;
        const uint64_t hit = (static_cast<uint64_t>(hit1) << 32) | hit0;
#pragma unroll 1
        for (int col = 0; col < 128; ++col) {
          float acc = kvr128::TmemLoad1(lane_base | (tb + static_cast<uint32_t>(col)));
          uint64_t m = hit;
          while (m != 0ull) {
            const int bit = __ffsll(static_cast<long long>(m)) - 1;
            m &= m - 1ull;
            const int q_local = half_id * 64 + bit;
            const float qv = __bfloat162float(K2OrigQPtr(p, batch, hq_r, qt * 128 + q_local)[col]);
            if (!isfinite(qv)) {
              const float ds_bf16 = __bfloat162float(
                  *reinterpret_cast<const __nv_bfloat16*>(ds_smem + Swizzle(key_local, q_local)));
              acc = fmaf(ds_bf16, qv, acc);
            }
          }
          kvr128::TmemStore1(lane_base | (tb + static_cast<uint32_t>(col)), acc);
        }
        TmemWaitSt(); TmemFenceBeforeSync();
      }
    }
    K2PackSync();
  }
}
__device__ __noinline__ static void K2SanitizeSmem32KBWarp(unsigned char* base) {
  const int lane = threadIdx.x & 31;
  uint4* const p4 = reinterpret_cast<uint4*>(base);
  uint32_t any = 0u;
#pragma unroll 1
  for (int i = lane; i < 2048; i += 32) {
    const uint4 v = p4[i];
    const uint32_t nf = K2NfMask2(v.x) | K2NfMask2(v.y) | K2NfMask2(v.z) | K2NfMask2(v.w);
    if (__builtin_expect(nf != 0u, 0)) {
      any |= nf;
      p4[i] = K2SanitizeU4(v);
    }
  }
  if (__any_sync(0xffffffffu, any != 0u)) FenceProxyAsyncShared();
  __syncwarp();
}
__device__ __noinline__ static void K2RestoreK32KBWarp(unsigned char* sk, const Params& p,
                                                int batch, int hk, int kb) {
  const int lane = threadIdx.x & 31;
  const bool is_prev = (p.prev_length > 0 && kb < p.prev_length);
  const Operand& op = is_prev ? p.prev_k : p.k;
  const int64_t lr0 = is_prev ? int64_t(kb) : (int64_t(kb) - p.prev_length);
  const int64_t rstride = op.row_stride;
  const auto* base_k = static_cast<const __nv_bfloat16*>(op.ptr) +
                       int64_t(batch) * op.batch_stride + int64_t(hk) * op.head_stride +
                       lr0 * rstride;
#pragma unroll 1
  for (int idx = lane; idx < 2048; idx += 32) {
    const int k = idx >> 4;
    const int c8 = idx & 15;
    const int slab = c8 >> 3;
    const int chunk = c8 & 7;
    const uint4 val = reinterpret_cast<const uint4*>(base_k + int64_t(k) * rstride)[c8];
    uint4* const dst_row = reinterpret_cast<uint4*>(sk + slab * Plan::Slab + k * 128);
    dst_row[chunk ^ (k & 7)] = val;
  }
  FenceProxyAsyncShared();
  __syncwarp();
}

// Split-entry fast/slow K2 core:
// - K2CoreT (K2CoreBodyFast): ZERO __noinline__ CALLs anywhere -> exact 26245e7 SASS
//   (no ptxas ABI R2UR/IMAD.MOV.U32 clobbers, <64 KB I-cache, STACK:0 LOCAL:0, 0 FP64).
//   Exits in 3 insns before TmemAlloc when h36_any_special != 0 or |scale_log2| >= 2^16.
// - K2CoreSlowT (K2CoreBodySlow): launched unconditionally right after K2CoreT on the
//   same stream (zero host sync, 100% CUDA-Graph safe). Exits in 3 insns (~2 us) when
//   any_sp == 0; handles 100% of non-finite / overflow / extreme-LSE inputs when any_sp != 0.

template <bool kPersist, int Stripes = SCA_H6_STRIPES>
__device__ __forceinline__ void K2CoreBodyFast(
    const UmmaLaunchParams& lp, const FusedCohortScratch& sc, int batch_arg, int hk_arg) {
  using E = __nv_bfloat16;
  using A = K2Plan;
  // Warp 13 elects the same issuer with a full mask in every round. Its
  // tcgen05.commit to DPF(r+1) covers ALL prior MMAs by that thread,
  // including dQ and dK reading dS(r). Keep DSFree for other protocols.
  constexpr bool dpf_covers_ds = !kPersist && SCA_K2_COUNT_MMA &&
                                 SCA_H36_SEP_DS && SCA_K2_MMA_ELECT;
#ifndef SCA_K2_DP_SLABS
#define SCA_K2_DP_SLABS 1
#endif
  static_assert(SCA_K2_DP_SLABS == 0 || SCA_K2_DP_SLABS == 1);
  constexpr bool dp_slabs = SCA_K2_DP_SLABS && dpf_covers_ds && SCA_K2_PREDECODE;
  static_assert(!dp_slabs || (kTmaRows == 64 && A::Slab == 16384 && A::LG1 == A::LG0 + 1));
  // One plane holds 128 rows of four halves each. The cut is in planes.
  constexpr int first_planes = SCA_K2_PUB12 && SCA_H36_FP16_DQ && !kPersist ? 12 : 16;
  constexpr int first_bytes = first_planes * 128 * sizeof(uint2);
  // Drain first initializes ps[0..15]; the low group can never extend
  // beyond that. Both groups are nonempty and bulk-aligned. The split is
  // identical for every (qt, gh), including the last head at qfirst.
  static_assert(first_planes > 0 && first_planes <= 16);
  static_assert((first_bytes % 16) == 0 && (A::SO % 16) == 0);
  static_assert(A::SO + 32 * 128 * sizeof(uint2) == A::Ctrl);
  const Params& p = lp.params;
  const uint32_t any_sp =
      ((sc.h36_any_special != nullptr) ? __ldg(sc.h36_any_special) : 1u) |
      ((!isfinite(p.scale_log2) || fabsf(p.scale_log2) >= 65536.f) ? 1u : 0u);
  if (__builtin_expect(any_sp != 0u, 0)) return;

  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + A::Ctrl);
  int* claimed = reinterpret_cast<int*>(sm + A::Ctrl + 4);
  int* final_do = reinterpret_cast<int*>(sm + A::Ctrl + 8);
  if (warp == 0) { TmemAlloc(512, slot); TmemRelinquish(); }
  TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
  const uint32_t tb = *slot & 511u;
  const int total_tasks = kPersist ? (p.batch * p.kv_heads * sc.nkt) : sc.nkt;

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    unsigned char *sq = sm + A::Q, *sg = sm + A::G, *sk = sm + A::K, *sv = sm + A::V;
    auto bar = [&](int i) { return SmemAddr(sm + A::Bars + 8 * i); };
    const int fmt = BwdTok<E>::kFormat;
    const uint32_t sid = MakeInstrDesc(fmt, 128, 128, 0, 0);
    const uint32_t gid = MakeInstrDesc(fmt, 128, 128, 0, 1);
    int bars_inited = 0;
    for (;;) {
      if (warp == 12 && lane == 0) {
        const int next_task = atomicAdd(sc.counter, 1u);
        *claimed = next_task;
        if (bars_inited != 0) {
#pragma unroll 1
          for (int i = 0; i < A::Count; ++i) {
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar(i)) : "memory");
          }
          bars_inited = 0;
        }
        if (next_task < total_tasks) {
#pragma unroll 1
          for (int i = 0; i < A::Count; ++i) {
            int cnt = 1;
            if (i == A::PF || i == A::DSF) cnt = 256;
            else if (i == A::DQDrained || i == A::SliceReady00 || i == A::SliceReady01 ||
                     i == A::SliceReady10 || i == A::SliceReady11) cnt = 128;
            MbarInit(bar(i), cnt);
          }
          MbarInitFence();
          bars_inited = 1;
        }
      }
      K2AllSync();
      const int task = *claimed;
      if (task >= total_tasks) break;
      const int cohort = kPersist ? (task / sc.nkt) : 0;
      const int kt = kPersist ? (task % sc.nkt) : task;
      const int batch = kPersist ? (cohort / p.kv_heads) : batch_arg;
      const int hk = kPersist ? (cohort % p.kv_heads) : hk_arg;
      const int kb = kt * 128;
      const int* pairs = sc.pairs + (int64_t(batch) * sc.nkt + kt) * sc.nqt;
      const int qfirst = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2] : 0;
      const int qlast = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2 + 1] : sc.nqt - 1;
      int first_gh = 0;
#if SCA_K2_COUNT_MMA
      // Only warp 13 needs neither the query tile nor the head. Its first
      // issue, successor test and terminal drain depend only on cardinality.
      int first_qt = -1, rounds = 0;
      if (warp == 13) {
#if SCA_K2_ROUND_META
        if (sc.ranges && sc.round_counts()) {
          rounds = sc.round_counts()[int64_t(batch) * sc.nkt + kt];
        } else
#endif
        {
          // No room for the optional table or no ranges. Count once here.
          int live = 0;
          for (int q = qfirst; q <= qlast; ++q) live += pairs[q] >= 0;
          rounds = live * int(p.group);  // nqt * group bounded before launch
        }
      } else if (qfirst <= qlast) {
        first_qt = K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_gh);
      }
      if (warp == 13 ? rounds > 0 : first_qt >= 0) {
#else
      const int first_qt = (qfirst <= qlast) ? K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_gh) : -1;
      if (first_qt >= 0) {
#endif
        if (warp == 12) {
          if (lane == 0) {
            const CUtensorMap *km, *vm; int r0;
            ResolveKeyMap(lp, kb, &km, &vm, &r0);
            MbarArriveExpectTx(bar(A::KV), 65536);
            for (int s = 0; s < 2; ++s) for (int r = 0; r < 128; r += kTmaRows) {
              TmaLoad4D(sk + s * A::Slab + r * 128, km, bar(A::KV), s * 64, hk, r0 + r, batch);
              TmaLoad4D(sv + s * A::Slab + r * 128, vm, bar(A::KV), s * 64, hk, r0 + r, batch);
            }
            int cqt = first_qt, cgh = first_gh;
            for (int r = 0;; ++r) {
              const int st = r & 1, hq = hk * p.group + cgh;
              if (r >= 2) MbarWait(bar(A::QFree0 + st), ((r - 2) / 2) & 1u);
              MbarArriveExpectTx(bar(A::LQ0 + st), 32768);
              for (int s = 0; s < 2; ++s) for (int rr = 0; rr < 128; rr += kTmaRows)
                TmaLoad4D(sq + st * 32768 + s * A::Slab + rr * 128, &lp.maps.q, bar(A::LQ0 + st), s * 64, hq, cqt * 128 + rr, batch);
              const int gst = SCA_H36_SEP_DS ? 0 : st;
#if SCA_H36_SEP_DS
              if (r > 0) MbarWait(bar(A::OFree0), (r - 1) & 1u);
#endif
              if constexpr (dp_slabs) {
                // Same four boxes. Both count 1. DQDrained is separate.
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                  const uint32_t ready = bar(A::LG0 + s);
                  MbarArriveExpectTx(ready, A::Slab);
#pragma unroll
                  for (int rr = 0; rr < 128; rr += kTmaRows)
                    TmaLoad4D(sg + s * A::Slab + rr * 128, &lp.maps.dy, ready,
                              s * 64, hq, cqt * 128 + rr, batch);
                }
              } else {
                MbarArriveExpectTx(bar(A::LG0 + gst), 32768);
                for (int s = 0; s < 2; ++s) for (int rr = 0; rr < 128; rr += kTmaRows)
                  TmaLoad4D(sg + gst * 32768 + s * A::Slab + rr * 128, &lp.maps.dy, bar(A::LG0 + gst), s * 64, hq, cqt * 128 + rr, batch);
              }
              int ngh;
              const int nqt = K2NextFast(pairs, p.group, cqt, cgh, ngh, qfirst);
              if (nqt < 0) break;
              cqt = nqt; cgh = ngh;
            }
          }
        } else if (warp == 13) {
          // Every thread in warp 13 executes these sites, including in the
          // uniform nqt branch. Full-mask election is deterministic (PTX
          // elect.sync); issue the entire group and its commit(s) together.
          auto issuer = [&]() {
#if SCA_K2_MMA_ELECT
            return ElectOne();
#else
            return lane == 0;
#endif
          };
#if SCA_K2_PREDECODE
          // Only Q alternates in SEP_DS. Decode once in 16-byte units,
          // including the dynamic SMEM base. Neither stage nor K-step
          // offsets can carry past the descriptor's 14-bit start field:
          // V is last at 160 KiB, within a <256 KiB shared address space.
          const uint32_t base = uint32_t(MakeSmemDesc(SmemAddr(sm)).value);
          const uint32_t vd = base + A::V / 16, dp_gd = base + A::G / 16;
          const uint32_t kd = base + A::K / 16;
          const uint32_t qs = base + A::Q / 16;
          const uint32_t qk = uint32_t(MakeSmemDesc(SmemAddr(sq), A::Slab / 16, 64).value);
          auto desc = [](uint32_t lo) {
            return (MakeSmemDesc(0).value & 0xffffffff00000000ull) | lo;
          };
          auto issue_s = [&](uint32_t qd) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const int off = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
              MmaSsRaw(tb + 256, desc(kd + off), desc(qd + off), sid, k != 0);
            }
          };
          auto issue_dp = [&](uint32_t phase) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              if constexpr (dp_slabs) {
                if (k == 4) {
                  // Only the elected issuer waits; it also issues dV and OFree.
                  MbarWait(bar(A::LG1), phase);
                  TmemFenceAfterSync();
                }
              }
              const int off = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
              MmaSsRaw(tb + 384, desc(vd + off), desc(dp_gd + off), sid, k != 0);
            }
            MmaCommitRaw(bar(A::DPF));
          };
#else
          const uint64_t kd = MakeSmemDesc(SmemAddr(sk)).value;
          const uint64_t vd = MakeSmemDesc(SmemAddr(sv)).value;
          auto issue_s = [&](int st) {
            const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768)).value;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const int off = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
              MmaSsRaw(tb + 256, kd + off, qd + off, sid, k != 0);
            }
          };
          auto issue_dp = [&](int st) {
            const uint64_t gd = MakeSmemDesc(SmemAddr(sg + (SCA_H36_SEP_DS ? 0 : st * 32768))).value;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const int off = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
              MmaSsRaw(tb + 384, vd + off, gd + off, sid, k != 0);
            }
          };
          const int qs = 0;
#endif
          MbarWait(bar(A::KV), 0);
          MbarWait(bar(A::LQ0), 0); TmemFenceAfterSync(); __syncwarp();
          if (issuer()) { issue_s(qs); MmaCommitRaw(bar(A::SF)); }
          MbarWait(bar(A::LG0), 0); TmemFenceAfterSync(); __syncwarp();
#if SCA_K2_PREDECODE
          if (issuer()) issue_dp(0);
#else
          if (issuer()) { issue_dp(0); MmaCommitRaw(bar(A::DPF)); }
#endif
          [[maybe_unused]] int cqt = first_qt, cgh = first_gh;
          for (int r = 0;; ++r) {
#if SCA_K2_COUNT_MMA
            // Warp 13 uses only the sign of nqt: each admitted qt contributes
            // exactly group rounds. The legacy cursor assignments below are dead.
            const int nqt = r + 1 < rounds ? 0 : -1;
            const int ngh = 0;
#else
            int ngh;
            const int nqt = K2NextFast(pairs, p.group, cqt, cgh, ngh, qfirst);
#endif
            const int st = r & 1, ph = r & 1, st1 = (r + 1) & 1;
            const uint32_t sph1 = ((r + 1) / 2) & 1u;
#if SCA_K2_PREDECODE
            const uint32_t qs_next = qs + st1 * (32768 / 16);
            const uint32_t qk_cur = qk + st * (32768 / 16);
#else
            const int qs_next = st1;
#endif
            MbarWait(bar(A::PF), ph); TmemFenceAfterSync(); __syncwarp();
            if (issuer()) {
              const uint64_t gd = MakeSmemDesc(SmemAddr(sg + (SCA_H36_SEP_DS ? 0 : st * 32768)), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) MmaTsRaw(tb + 128, tb + kvr128::PackedCol(256, k), gd + k * 128, gid, r != 0 || k != 0);
              MmaCommitRaw(bar(A::OFree0 + (SCA_H36_SEP_DS ? 0 : st)));
            }
#if SCA_H36_SEP_DS
            if (nqt >= 0) {
              MbarWait(bar(A::LQ0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
              if (issuer()) { issue_s(qs_next); MmaCommitRaw(bar(A::SF)); }
            }
            MbarWait(bar(A::DSF), ph); TmemFenceAfterSync(); __syncwarp();
            if (issuer()) {
              IssueDq(tb + 384, sm + A::DS, sk, fmt);
              MmaCommitRaw(bar(A::DQReady));
              const uint64_t dsd = MakeSmemDesc(SmemAddr(sm + A::DS)).value;
#if !SCA_K2_PREDECODE
              const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768), A::Slab / 16, 64).value;
#endif
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int aoff = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
#if SCA_K2_PREDECODE
                MmaSsRaw(tb, dsd + aoff, desc(qk_cur + k * 128), gid, r != 0 || k != 0);
#else
                MmaSsRaw(tb, dsd + aoff, qd + k * 128, gid, r != 0 || k != 0);
#endif
              }
              if constexpr (!dpf_covers_ds) MmaCommitRaw(bar(A::DSFree));
              MmaCommitRaw(bar(A::QFree0 + st));
            }
            if (nqt < 0) {
              // No next DPF. QFree follows dK and drains each used Q slot.
              MbarWait(bar(A::OFree0), ph);
              if constexpr (!dpf_covers_ds) MbarWait(bar(A::DSFree), ph);
              MbarWait(bar(A::QFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::QFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::DQDrained), ph);
              break;
            }
            MbarWait(bar(A::DQDrained), ph);
            MbarWait(bar(A::LG0), (r + 1) & 1u); TmemFenceAfterSync(); __syncwarp();
#if SCA_K2_PREDECODE
            if (issuer()) issue_dp((r + 1) & 1u);
#else
            if (issuer()) { issue_dp(0); MmaCommitRaw(bar(A::DPF)); }
#endif
#elif K2_LATE_S
            MbarWait(bar(A::DSF), ph); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) {
              IssueDq(tb + 384, sg + st * 32768, sk, fmt);
              MmaCommitRaw(bar(A::DQReady));
              const uint64_t dsd = MakeSmemDesc(SmemAddr(sg + st * 32768)).value;
              const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int aoff = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
                MmaSsRaw(tb, dsd + aoff, qd + k * 128, gid, r != 0 || k != 0);
              }
              MmaCommitRaw(bar(A::QFree0 + st));
            }
            if (nqt < 0) {
              MbarWait(bar(A::OFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::OFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::QFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::QFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::DQDrained), ph);
              break;
            }
            MbarWait(bar(A::LQ0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) { issue_s(st1); MmaCommitRaw(bar(A::SF)); }
            MbarWait(bar(A::DQDrained), ph);
            MbarWait(bar(A::LG0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) { issue_dp(st1); MmaCommitRaw(bar(A::DPF)); }
#else
            if (nqt >= 0) {
              MbarWait(bar(A::LQ0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
              if (lane == 0) { issue_s(st1); MmaCommitRaw(bar(A::SF)); }
            }
            MbarWait(bar(A::DSF), ph); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) {
              IssueDq(tb + 384, sg + st * 32768, sk, fmt);
              MmaCommitRaw(bar(A::DQReady));
              const uint64_t dsd = MakeSmemDesc(SmemAddr(sg + st * 32768)).value;
              const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int aoff = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
                MmaSsRaw(tb, dsd + aoff, qd + k * 128, gid, r != 0 || k != 0);
              }
              MmaCommitRaw(bar(A::QFree0 + st));
            }
            if (nqt < 0) {
              MbarWait(bar(A::OFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::OFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::QFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::QFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::DQDrained), ph);
              break;
            }
            MbarWait(bar(A::DQDrained), ph);
            MbarWait(bar(A::LG0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) { issue_dp(st1); MmaCommitRaw(bar(A::DPF)); }
#endif
            cqt = nqt; cgh = ngh;
          }
#if K2_DUAL_PUBLISHER
        } else if (warp == 14 || warp == 15) {
          // The CTA ticket and immutable pair scan make first_qt warp-uniform.
          // Both parity issuers advance the same bounded cursor as Drain,
          // including the other parity's rounds, so (r >> 1) selects the
          // same ready phase even across holes in [qfirst, qlast].
          // Elect once per live task in each full publisher warp. Bulk groups
          // are per thread: keep both issues, commits, read waits, full wait
          // and turn release on that same lane, not separate elections.
          // The read waits permit recycling SO only. Even if the next
          // round uses a different publisher warp, the successor of the
          // current ordinal must observe the full wait_group 0 via Release.
          constexpr bool elect_pub = SCA_K2_PUB_ELECT && SCA_H36_FP16_DQ && !kPersist;
          if (elect_pub ? ElectOne() : lane == 0) {
            const int parity = warp - 14;
            int cqt = first_qt, cgh = first_gh;
            const int stripe = kt % Stripes;
            const uint32_t rdy0 = bar(A::SliceReady00 + parity * 2);
            const uint32_t rdy1 = bar(A::SliceReady00 + parity * 2 + 1);
            float* so0 = reinterpret_cast<float*>(sm + A::SO);
            float* so1 = reinterpret_cast<float*>(sm + A::SO + first_bytes);
            for (int r = 0;; ++r) {
              if ((r & 1) == parity) {
                const int pair = pairs[cqt];
                const int ord = (pair >> 1) & 0x1fffffff;
                const bool is_last = (pair & (1 << 30)) != 0;
                const bool first = (ord == 0);
                int slot_id = 0;
                const int64_t ep_slot_stride = int64_t(sc.nqt) * p.group;
                const int64_t turn_slot_stride = int64_t(Stripes) * ep_slot_stride;
                const int64_t dq_slot_stride = turn_slot_stride * 16384;
                if constexpr (kPersist) {
                  const int my_epoch = sc.live_epoch_base[int64_t(batch) * sc.nqt + cqt] * p.kv_heads + hk;
                  slot_id = my_epoch % SCA_H14_SLOTS;
                  int* ep = sc.epochs + slot_id * ep_slot_stride + cqt * p.group + cgh;
                  int esp = 0;
                  while (Acquire(ep) != my_epoch) { if (++esp >= 4) __nanosleep(16); }
                }
                int* turn = sc.turns + slot_id * turn_slot_stride + (stripe * sc.nqt + cqt) * p.group + cgh;
                if constexpr (SCA_K2_TURN_SKEW && !kPersist) {
                  // Odd multiply permutes complete 256-word blocks of initialized
                  // turns. Nearby heads/tiles then poll different sectors. The
                  // dQ destination, ordinal and order of publication are unchanged.
                  // Only for whole blocks per stripe. InitCohort clears all
                  // those words and no other consumer indexes them while live.
                  if ((ep_slot_stride & 255) == 0) {
                    const unsigned word = (stripe * sc.nqt + cqt) * p.group + cgh;
                    turn = sc.turns + ((word & ~255u) | ((97u * word) & 255u));
                  }
                }
#if SCA_H36_FP16_DQ
                __half* dst_base = reinterpret_cast<__half*>(sc.dq) + slot_id * dq_slot_stride
                    + ((int64_t(stripe) * sc.nqt + cqt) * p.group + cgh) * 16384;
#else
                float* dst_base = sc.dq + slot_id * dq_slot_stride
                    + ((int64_t(stripe) * sc.nqt + cqt) * p.group + cgh) * 16384;
#endif
#if !K2_LATE_ACQ
                int spins = 0;
                while (Acquire(turn) != ord) {
                  if constexpr (K2_SPIN_SLEEP > 0) {
                    if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                  }
                }
#endif
#if SCA_H36_FP16_DQ
                MbarWait(rdy0, (r >> 1) & 1u);
#if K2_LATE_ACQ
                {
                  int spins = 0;
                  while (Acquire(turn) != ord) {
                    if constexpr (K2_SPIN_SLEEP > 0) {
                      if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                    }
                  }
                }
#endif
                H36PubChunk<first_bytes>(dst_base, so0, first);
                MbarWait(rdy1, (r >> 1) & 1u);
                H36PubChunk<32768 - first_bytes>(dst_base + first_bytes / 2, so1, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree1));
#elif K2_DUAL_PP16
                MbarWait(rdy0, 0);
#if K2_LATE_ACQ
                {
                  int spins = 0;
                  while (Acquire(turn) != ord) {
                    if constexpr (K2_SPIN_SLEEP > 0) {
                      if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                    }
                  }
                }
#endif
                PubChunk<16384>(dst_base + 0, so0, first);
                MbarWait(rdy1, 0);
                PubChunk<16384>(dst_base + 4096, so1, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));

                MbarWait(rdy0, 1);
                PubChunk<16384>(dst_base + 8192, so0, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree1));

                MbarWait(rdy1, 1);
                PubChunk<16384>(dst_base + 12288, so1, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree1));
#else
                MbarWait(rdy0, 0);
#if K2_LATE_ACQ
                {
                  int spins = 0;
                  while (Acquire(turn) != ord) {
                    if constexpr (K2_SPIN_SLEEP > 0) {
                      if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                    }
                  }
                }
#endif
                PubChunk<32768>(dst_base + 0, so0, first);
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));

                MbarWait(rdy0, 1);
                PubChunk<32768>(dst_base + 8192, so0, first);
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));
#endif
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                if constexpr (kPersist) {
                  if (!is_last) {
                    Release(turn, ord + 1);
                  } else {
                    Release(turn, 0);
                    bool do_fin = true;
                    if constexpr (Stripes > 1) {
                      const int present = sc.present_masks[int64_t(batch) * sc.nqt + cqt];
                      const int num_stripes = __popc(present);
                      if (num_stripes > 1) {
                        unsigned* dp = sc.stripes_done + slot_id * ep_slot_stride + cqt * p.group + cgh;
                        unsigned prev;
                        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                     : "=r"(prev) : "l"(dp) : "memory");
                        if (int(prev) + 1 == num_stripes) {
                          Release(reinterpret_cast<int*>(dp), 0);
                          do_fin = true;
                        } else {
                          do_fin = false;
                        }
                      }
                    }
                    *final_do = do_fin ? 1 : 0;
                    dvpipe::MbarArrive(bar(A::FinalReq));
                  }
                } else {
                  Release(turn, ord + 1);
                }
              }
              int ngh;
              const int nqt = K2NextFast(pairs, p.group, cqt, cgh, ngh, qfirst);
              if (nqt < 0) break;
              cqt = nqt; cgh = ngh;
            }
          }
#endif // K2_DUAL_PUBLISHER
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    }
    TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    return;
  } else if (wg == 2) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");
    auto bar = [&](int i) { return SmemAddr(sm + A::Bars + 8 * i); };
    const uint32_t lane_base = uint32_t((warp & 3) * 32) << 16;
    const int row_d = (warp - 8) * 32 + lane;
    const int tid_d = tid - 256;
    for (;;) {
      K2AllSync();
      const int task = *claimed;
      if (task >= total_tasks) break;
      const int cohort = kPersist ? (task / sc.nkt) : 0;
      const int kt = kPersist ? (task % sc.nkt) : task;
      const int batch = kPersist ? (cohort / p.kv_heads) : batch_arg;
      const int hk = kPersist ? (cohort % p.kv_heads) : hk_arg;
      const int* pairs = sc.pairs + (int64_t(batch) * sc.nkt + kt) * sc.nqt;
      const int qfirst = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2] : 0;
      const int qlast = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2 + 1] : sc.nqt - 1;
      int first_gh = 0;
      const int first_qt = (qfirst <= qlast) ? K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_gh) : -1;
      if (first_qt >= 0) {
        int cqt = first_qt, cgh = first_gh;
        uint32_t final_phase = 0;
#if SCA_H36_FP16_DQ
        const int8_t* const tile_shifts =
            sc.h36_shifts +
            (int64_t(batch) * sc.nqt * p.query_heads + int64_t(hk) * p.group) * 128;
#endif
        for (int r = 0;; ++r) {
          const int pair = pairs[cqt];
          {
#if SCA_H36_FP16_DQ
            const int sh = static_cast<int>(tile_shifts[(int64_t(cqt) * p.query_heads + cgh) * 128 + row_d]);
            const float inv_scale = __uint_as_float(static_cast<uint32_t>(127 + sh) << 23);
#endif
            MbarWait(bar(A::DQReady), r & 1u); TmemFenceAfterSync();
            float v0[32], v1[32], v2[32], v3[32];
            TmemLoad32(lane_base | (tb + 384), v0);
            TmemLoad32(lane_base | (tb + 384 + 32), v1);
            TmemLoad32(lane_base | (tb + 384 + 64), v2);
            TmemLoad32(lane_base | (tb + 384 + 96), v3);
            TmemWaitLd();
            TmemFenceBeforeSync();
            dvpipe::MbarArrive(bar(A::DQDrained));
            const int pub_id = r & 1;
#if SCA_H36_FP16_DQ
            // Pack the same two halves; ps[first_planes..15] from the first
            // survives in registers until the second SliceFree permits stores.
            uint2 ps[32];
            auto push_fp16_slice = [&](int b_idx, const float (&va)[32], const float (&vb)[32]) {
#pragma unroll
              for (int x = 0; x < 32; x += 4) {
                ps[16 * b_idx + x / 4] = make_uint2(
                    H36Pack2(va[x], va[x + 1], inv_scale),
                    H36Pack2(va[x + 2], va[x + 3], inv_scale));
                ps[16 * b_idx + 8 + x / 4] = make_uint2(
                    H36Pack2(vb[x], vb[x + 1], inv_scale),
                    H36Pack2(vb[x + 2], vb[x + 3], inv_scale));
              }
              if (r > 0) MbarWait(bar(A::SliceFree0 + b_idx), (r - 1) & 1u);
              uint2* dst_so = reinterpret_cast<uint2*>(sm + A::SO);
              const int begin = b_idx == 0 ? 0 : first_planes;
              const int end = b_idx == 0 ? first_planes : 32;
#pragma unroll
              for (int k = begin; k < end; ++k) dst_so[k * 128 + row_d] = ps[k];
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2 + b_idx));
            };
            push_fp16_slice(0, v0, v1); push_fp16_slice(1, v2, v3);
#elif K2_DUAL_PP16
            auto push_slice = [&](int s_idx, const float (&v)[32]) {
              const int g = 4 * r + s_idx;
              const int b_idx = s_idx & 1;
              if (g >= 2) MbarWait(bar(A::SliceFree0 + b_idx), ((g - 2) >> 1) & 1u);
              float4* dst_so = reinterpret_cast<float4*>(sm + A::SO + b_idx * 16384);
#pragma unroll
              for (int x = 0; x < 32; x += 4)
                dst_so[(x / 4) * 128 + row_d] = make_float4(v[x], v[x + 1], v[x + 2], v[x + 3]);
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2 + b_idx));
            };
            push_slice(0, v0); push_slice(1, v1); push_slice(2, v2); push_slice(3, v3);
#else
            auto push_half = [&](int h, const float (&va)[32], const float (&vb)[32]) {
              const int hg = 2 * r + h;
              if (hg > 0) MbarWait(bar(A::SliceFree0), (hg - 1) & 1u);
              float4* dst_so = reinterpret_cast<float4*>(sm + A::SO);
#pragma unroll
              for (int x = 0; x < 32; x += 4)
                dst_so[(x / 4) * 128 + row_d] = make_float4(va[x], va[x + 1], va[x + 2], va[x + 3]);
#pragma unroll
              for (int x = 0; x < 32; x += 4)
                dst_so[(8 + x / 4) * 128 + row_d] = make_float4(vb[x], vb[x + 1], vb[x + 2], vb[x + 3]);
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2));
            };
            push_half(0, v0, v1); push_half(1, v2, v3);
#endif
          }
          if constexpr (kPersist) {
            if ((pair & (1 << 30)) != 0) {
              MbarWait(bar(A::FinalReq), final_phase);
              final_phase ^= 1u;
              if (*final_do) {
                const int my_epoch = sc.live_epoch_base[int64_t(batch) * sc.nqt + cqt] * p.kv_heads + hk;
                const int slot_id = my_epoch % SCA_H14_SLOTS;
                const int present = sc.present_masks[int64_t(batch) * sc.nqt + cqt];
                const int64_t ep_slot_stride = int64_t(sc.nqt) * p.group;
                const int64_t stripe_stride = ep_slot_stride * 16384;
                const float* dq_slot = sc.dq + slot_id * (int64_t(Stripes) * stripe_stride);
                const int64_t base4 = (int64_t(cqt) * p.group + cgh) * 4096;
                uint2* rounded = reinterpret_cast<uint2*>(sm + A::SO);
                for (int i = tid_d; i < 4096; i += 128) {
                  const int fg = i / 128, lrow = i % 128;
                  float4 sum = (present & 1)
                      ? LdGlobalCgF4(dq_slot + (base4 + i) * 4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                  for (int s_idx = 1; s_idx < Stripes; ++s_idx) {
                    if (present & (1 << s_idx)) {
                      const float4 v = LdGlobalCgF4(dq_slot + s_idx * stripe_stride + (base4 + i) * 4);
                      sum.x = __fadd_rn(sum.x, v.x); sum.y = __fadd_rn(sum.y, v.y);
                      sum.z = __fadd_rn(sum.z, v.z); sum.w = __fadd_rn(sum.w, v.w);
                    }
                  }
                  const int qrow = cqt * 128 + lrow;
                  bool live = false;
                  if (qrow < p.q_length) {
                    const auto bounds = detail::RowBounds(p, batch, qrow);
                    live = bounds.lo <= bounds.hi;
                  }
                  union { E v[4]; uint2 bits; } out;
                  out.v[0] = __float2bfloat16_rn(live ? __fmul_rn(sum.x, p.scale) : 0.f);
                  out.v[1] = __float2bfloat16_rn(live ? __fmul_rn(sum.y, p.scale) : 0.f);
                  out.v[2] = __float2bfloat16_rn(live ? __fmul_rn(sum.z, p.scale) : 0.f);
                  out.v[3] = __float2bfloat16_rn(live ? __fmul_rn(sum.w, p.scale) : 0.f);
                  rounded[lrow * 32 + (fg ^ (lrow & 15))] = out.bits;
                }
                K2DrainSync();
                for (int i = tid_d; i < 4096; i += 128) {
                  const int lrow = i / 32, fg = i % 32, qrow = cqt * 128 + lrow;
                  if (qrow < p.q_length) {
                    const int64_t dst = ((int64_t(batch) * p.q_length + qrow) * p.query_heads
                                         + hk * p.group + cgh) * 32 + fg;
                    reinterpret_cast<uint2*>(p.dq)[dst] = rounded[lrow * 32 + (fg ^ (lrow & 15))];
                  }
                }
                K2DrainSync();
                if (tid_d == 0) {
                  asm volatile("fence.acq_rel.gpu;" ::: "memory");
                  Release(sc.epochs + slot_id * ep_slot_stride + cqt * p.group + cgh,
                          my_epoch + SCA_H14_SLOTS);
                }
              }
            }
          }
          int ngh;
          const int nqt = K2NextFast(pairs, p.group, cqt, cgh, ngh, qfirst);
          if (nqt < 0) break;
          cqt = nqt; cgh = ngh;
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    }
    TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    return;
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    unsigned char *sg = sm + A::G, *sk = sm + A::K, *sv = sm + A::V;
    float* nl = reinterpret_cast<float*>(sm + A::Stats);
    float* dl_base = nl + 128;
    auto bar = [&](int i) { return SmemAddr(sm + A::Bars + 8 * i); };
    const uint32_t lane_base = uint32_t((warp & 3) * 32) << 16;
    for (;;) {
      K2AllSync();
      const int task = *claimed;
      if (task >= total_tasks) break;
      const int cohort = kPersist ? (task / sc.nkt) : 0;
      const int kt = kPersist ? (task % sc.nkt) : task;
      const int batch = kPersist ? (cohort / p.kv_heads) : batch_arg;
      const int hk = kPersist ? (cohort % p.kv_heads) : hk_arg;
      const int kb = kt * 128;
      const int* pairs = sc.pairs + (int64_t(batch) * sc.nkt + kt) * sc.nqt;
      const int qfirst = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2] : 0;
      const int qlast = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2 + 1] : sc.nqt - 1;
      int first_gh = 0;
      const int first_qt = (qfirst <= qlast) ? K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_gh) : -1;
      if (first_qt >= 0) {
        float raw_l = -INFINITY, raw_d = 0.f;
        if (tid < 128) {
          const int64_t ix = (int64_t(batch) * p.query_heads + hk * p.group + first_gh) * p.q_length + first_qt * 128 + tid;
          raw_l = p.lse_in[ix]; raw_d = p.delta[ix];
        }
        int round = 0;
        for (int qt = qlast; qt >= qfirst; --qt) {
          const int pair = pairs[qt];
          if (pair < 0) continue;
          uint32_t vm[2] = {0xffffffffu, 0xffffffffu};
          const bool full_tile = (pair & 1) != 0;
          if (!full_tile) {
            const int key = kb + (warp % 4) * 32 + lane;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; uint32_t mask = 0;
#pragma unroll
              for (int x = 0; x < 8; ++x) {
                const int64_t qi = int64_t(batch) * p.q_length + qt * 128 + q0 + x * 4;
                const int4 l = *reinterpret_cast<const int4*>(p.row_lo + qi);
                const int4 h = *reinterpret_cast<const int4*>(p.row_hi + qi);
                if (key >= l.x && key <= h.x) mask |= 1u << (x * 4);
                if (key >= l.y && key <= h.y) mask |= 1u << (x * 4 + 1);
                if (key >= l.z && key <= h.z) mask |= 1u << (x * 4 + 2);
                if (key >= l.w && key <= h.w) mask |= 1u << (x * 4 + 3);
              }
              vm[blk] = mask;
            }
          }
          for (int gh = 0; gh < p.group; ++gh, ++round) {
            const uint32_t ph = round & 1u;
#if !SCA_H36_SEP_DS
            const uint32_t sph = (round / 2) & 1u;
#endif
            const int st = round & 1;
            float* dl = dl_base + (K2_DOUBLE_DL ? (st * 128) : 0);
            int ngh;
            const int nqt = K2NextFast(pairs, p.group, qt, gh, ngh, qfirst);
            if (tid < 128) {
              nl[tid] = isfinite(raw_l) ? -raw_l * pt::kLog2e : -INFINITY;
              dl[tid] = raw_d;
            }
            K2PackSync();
            if (tid < 128 && nqt >= 0) {
              const int64_t ix = (int64_t(batch) * p.query_heads + hk * p.group + ngh) * p.q_length + nqt * 128 + tid;
              raw_l = p.lse_in[ix]; raw_d = p.delta[ix];
            }
            float pe[2][32];
            MbarWait(bar(A::SF), ph); TmemFenceAfterSync();
#if K2_BATCH_TMLD
            TmemLoad32(lane_base | (tb + 256 + (warp / 4) * 64), pe[0]);
            TmemLoad32(lane_base | (tb + 256 + (warp / 4) * 64 + 32), pe[1]);
            TmemWaitLd();
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; uint32_t packed[16];
              if (full_tile) kvr128::PStageFullFastPure<E>(pe[blk], nl + q0, p.scale_log2, packed);
              else kvr128::PStageVmFastPure<E>(pe[blk], nl + q0, vm[blk], p.scale_log2, packed);
              dkpipe::TmemStore16(lane_base | (tb + 256 + q0), packed);
            }
#else
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; uint32_t packed[16];
              TmemLoad32(lane_base | (tb + 256 + q0), pe[blk]); TmemWaitLd();
              if (full_tile) kvr128::PStageFullFastPure<E>(pe[blk], nl + q0, p.scale_log2, packed);
              else kvr128::PStageVmFastPure<E>(pe[blk], nl + q0, vm[blk], p.scale_log2, packed);
              dkpipe::TmemStore16(lane_base | (tb + 256 + q0), packed);
            }
#endif
            TmemWaitSt(); TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::PF));
            MbarWait(bar(A::DPF), ph); TmemFenceAfterSync();
            uint32_t dsv[2][16];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; float dp[32];
              TmemLoad32(lane_base | (tb + 384 + q0), dp); TmemWaitLd();
              if (full_tile) kvr128::DsStage<E, false>(pe[blk], dp, dl + q0, 0xffffffffu, dsv[blk]);
              else kvr128::DsStage<E, true>(pe[blk], dp, dl + q0, vm[blk], dsv[blk]);
            }
#if SCA_H36_SEP_DS
            // Every Pack thread acquired this round's DPF before loading dP.
            if constexpr (!dpf_covers_ds) {
              if (round > 0) MbarWait(bar(A::DSFree), (round - 1) & 1u);
            }
#else
            MbarWait(bar(A::OFree0 + st), sph);
#endif
            TmemFenceAfterSync();
#pragma unroll
            for (int blk = 0; blk < 2; ++blk)
              TransposeDs(SCA_H36_SEP_DS ? sm + A::DS : sg + st * 32768, (warp % 4) * 32 + lane, (warp / 4) * 64 + blk * 32, dsv[blk]);
            FenceProxyAsyncShared(); TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::DSF));
            // Always synchronize pack warps before the next round overwrites shared nl[].
            K2PackSync();
          }
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
      const int row = (warp % 4) * 32 + lane, j = kb + row;
      const bool is_k = warp < 4;
      const bool prev = kb < p.prev_length;
      const bool store_tma = prev ? lp.maps.has_dprev_kv_map : lp.maps.has_dkv_map;
      unsigned char* sout = is_k ? sk : sv;
      void* out;
      if (j < p.prev_length)
        out = KeyGradRow<E, false>(is_k ? p.dprev_k : p.dprev_v, (int64_t(batch) * p.prev_length + j) * p.kv_heads + hk, 128);
      else
        out = KeyGradRow<E, false>(is_k ? p.dk : p.dv, (int64_t(batch) * p.k_length + j - p.prev_length) * p.kv_heads + hk, 128);
#pragma unroll
      for (int c = 0; c < 128; c += 32) {
        float vals[32];
        if (first_qt >= 0) { TmemLoad32(lane_base | (tb + (is_k ? 0 : 128) + c), vals); TmemWaitLd(); }
        else { for (int x = 0; x < 32; ++x) vals[x] = 0.f; }
        if (store_tma) {
          union { uint4 v[4]; uint32_t w[16]; } packed;
          const float2 mul = make_float2(is_k ? p.scale : 1.f, is_k ? p.scale : 1.f);
#pragma unroll
          for (int x = 0; x < 16; ++x) {
            const float2 m = pt::MulX2(make_float2(vals[2 * x], vals[2 * x + 1]), mul);
            packed.w[x] = pt::Pack2Fast<E>::Of(m.x, m.y);
          }
          uint4* chunks = reinterpret_cast<uint4*>(sout + (c / 64) * A::Slab + row * 128);
#pragma unroll
          for (int x = 0; x < 4; ++x) chunks[((c % 64) / 8 + x) ^ (row & 7)] = packed.v[x];
        } else {
          StoreKeyGrad32<E, false>(out, c, 128, vals, is_k ? p.scale : 1.f);
        }
      }
      if (store_tma) {
        FenceProxyAsyncShared(); K2PackSync();
        if (tid == 0) {
          const CUtensorMap* km = prev ? &lp.maps.dprev_k : &lp.maps.dk;
          const CUtensorMap* vm = prev ? &lp.maps.dprev_v : &lp.maps.dv;
          const int keyrow = prev ? kb : kb - p.prev_length;
#pragma unroll
          for (int s_idx = 0; s_idx < 2; ++s_idx) for (int rr = 0; rr < 128; rr += kTmaRows) {
            TmaStoreAtom(km, SmemAddr(sk) + s_idx * A::Slab + rr * 128, s_idx * 64, hk, keyrow + rr, batch);
            TmaStoreAtom(vm, SmemAddr(sv) + s_idx * A::Slab + rr * 128, s_idx * 64, hk, keyrow + rr, batch);
          }
          TmaStoreCommit();
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    }
    TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    if (warp == 0) TmemDealloc(tb, 512);
    return;
  }
}

template <bool kPersist, int Stripes = SCA_H6_STRIPES, bool kGate = true>
__device__ __forceinline__ void K2CoreBodySlow(
    const UmmaLaunchParams& lp, const FusedCohortScratch& sc, int batch_arg, int hk_arg) {
  using E = __nv_bfloat16;
  using A = K2Plan;
  const Params& p = lp.params;
  if constexpr (kGate) {
    const uint32_t any_sp =
        ((sc.h36_any_special != nullptr) ? __ldg(sc.h36_any_special) : 1u) |
        ((!isfinite(p.scale_log2) || fabsf(p.scale_log2) >= 65536.f) ? 1u : 0u);
    if (__builtin_expect(any_sp == 0u, 1)) return;
  }

  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + A::Ctrl);
  int* claimed = reinterpret_cast<int*>(sm + A::Ctrl + 4);
  int* final_do = reinterpret_cast<int*>(sm + A::Ctrl + 8);
  uint32_t* sm_nf_q = reinterpret_cast<uint32_t*>(sm + A::Ctrl + 12);
  uint32_t* drain_nf_k = reinterpret_cast<uint32_t*>(sm + A::Ctrl + 16);
  if (warp == 0) { TmemAlloc(512, slot); TmemRelinquish(); }
  TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
  const int total_tasks = kPersist ? (p.batch * p.kv_heads * sc.nkt) : sc.nkt;

  if (wg == 3) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" ::: "memory");
    const uint32_t tb = *slot & 511u;
    unsigned char *sq = sm + A::Q, *sg = sm + A::G, *sk = sm + A::K, *sv = sm + A::V;
    auto bar = [&](int i) { return SmemAddr(sm + A::Bars + 8 * i); };
    const int fmt = BwdTok<E>::kFormat;
    const uint32_t sid = MakeInstrDesc(fmt, 128, 128, 0, 0);
    const uint32_t gid = MakeInstrDesc(fmt, 128, 128, 0, 1);
    int bars_inited = 0;
    for (;;) {
      if (warp == 12 && lane == 0) {
        const int next_task = atomicAdd(sc.counter, 1u);
        *claimed = next_task;
        if (bars_inited != 0) {
#pragma unroll 1
          for (int i = 0; i < A::Count; ++i) {
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar(i)) : "memory");
          }
          bars_inited = 0;
        }
        if (next_task < total_tasks) {
#pragma unroll 1
          for (int i = 0; i < A::Count; ++i) {
            int cnt = 1;
            if (i == A::PF || i == A::DSF) cnt = 256;
            else if (i == A::DQDrained || i == A::SliceReady00 || i == A::SliceReady01 ||
                     i == A::SliceReady10 || i == A::SliceReady11) cnt = 128;
            MbarInit(bar(i), cnt);
          }
          MbarInitFence();
          bars_inited += 1;
        }
      }
      K2AllSync();
      const int task = *claimed;
      if (task >= total_tasks) break;
      const int cohort = kPersist ? (task / sc.nkt) : 0;
      const int kt = kPersist ? (task % sc.nkt) : task;
      const int batch = kPersist ? (cohort / p.kv_heads) : batch_arg;
      const int hk = kPersist ? (cohort % p.kv_heads) : hk_arg;
      const int kb = kt * 128;
      const int* pairs = sc.pairs + (int64_t(batch) * sc.nkt + kt) * sc.nqt;
      const int qfirst = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2] : 0;
      const int qlast = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2 + 1] : sc.nqt - 1;
      int first_gh = 0;
      const int first_qt = (qfirst <= qlast) ? K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_gh) : -1;
      if (first_qt >= 0) {
        if (warp == 12) {
          if (lane == 0) {
            const CUtensorMap *km, *vm; int r0;
            ResolveKeyMap(lp, kb, &km, &vm, &r0);
            MbarArriveExpectTx(bar(A::KV), 65536);
#pragma unroll 1
            for (int s = 0; s < 2; ++s)
#pragma unroll 1
              for (int r = 0; r < 128; r += kTmaRows) {
                TmaLoad4D(sk + s * A::Slab + r * 128, km, bar(A::KV), s * 64, hk, r0 + r, batch);
                TmaLoad4D(sv + s * A::Slab + r * 128, vm, bar(A::KV), s * 64, hk, r0 + r, batch);
              }
            int cqt = first_qt, cgh = first_gh;
            for (int r = 0;; ++r) {
              const int st = r & 1, hq = hk * p.group + cgh;
              if (r >= 2) MbarWait(bar(A::QFree0 + st), ((r - 2) / 2) & 1u);
              MbarArriveExpectTx(bar(A::LQ0 + st), 32768);
#pragma unroll 1
              for (int s = 0; s < 2; ++s)
#pragma unroll 1
                for (int rr = 0; rr < 128; rr += kTmaRows)
                  TmaLoad4D(sq + st * 32768 + s * A::Slab + rr * 128, &lp.maps.q, bar(A::LQ0 + st), s * 64, hq, cqt * 128 + rr, batch);
              const int gst = SCA_H36_SEP_DS ? 0 : st;
#if SCA_H36_SEP_DS
              if (r > 0) MbarWait(bar(A::OFree0), (r - 1) & 1u);
#endif
              MbarArriveExpectTx(bar(A::LG0 + gst), 32768);
#pragma unroll 1
              for (int s = 0; s < 2; ++s)
#pragma unroll 1
                for (int rr = 0; rr < 128; rr += kTmaRows)
                  TmaLoad4D(sg + gst * 32768 + s * A::Slab + rr * 128, &lp.maps.dy, bar(A::LG0 + gst), s * 64, hq, cqt * 128 + rr, batch);
              int ngh;
              const int nqt = K2NextRound(pairs, p.group, cqt, cgh, ngh);
              if (nqt < 0) break;
              cqt = nqt; cgh = ngh;
            }
          }
        } else if (warp == 13) {
          const uint64_t kd = MakeSmemDesc(SmemAddr(sk)).value;
          const uint64_t vd = MakeSmemDesc(SmemAddr(sv)).value;
          auto issue_s = [&](int st) {
            const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768)).value;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const int off = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
              MmaSsRaw(tb + 256, kd + off, qd + off, sid, k != 0);
            }
          };
          auto issue_dp = [&](int st) {
            const uint64_t gd = MakeSmemDesc(SmemAddr(sg + (SCA_H36_SEP_DS ? 0 : st * 32768))).value;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
              const int off = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
              MmaSsRaw(tb + 384, vd + off, gd + off, sid, k != 0);
            }
          };
          MbarWait(bar(A::KV), 0);
          MbarWait(bar(A::LQ0), 0); TmemFenceAfterSync(); __syncwarp();
          if (lane == 0) { issue_s(0); MmaCommitRaw(bar(A::SF)); }
          MbarWait(bar(A::LG0), 0); TmemFenceAfterSync(); __syncwarp();
          if (lane == 0) { issue_dp(0); MmaCommitRaw(bar(A::DPF)); }
          int cqt = first_qt, cgh = first_gh;
#if SCA_H36_SEP_DS
          const uint32_t kt_nf_k_u =
              sc.h36_partials[((int64_t(batch) * p.kv_heads + hk) * sc.nkt + kt) * 2 + 1] & 1u;
#endif
          for (int r = 0;; ++r) {
            int ngh;
            const int nqt = K2NextRound(pairs, p.group, cqt, cgh, ngh);
            const int st = r & 1, ph = r & 1, st1 = (r + 1) & 1;
            const uint32_t sph1 = ((r + 1) / 2) & 1u;
            MbarWait(bar(A::PF), ph); TmemFenceAfterSync(); __syncwarp();
#if SCA_H36_SEP_DS
            {
              const int pair_r = pairs[cqt];
              const int hq_r = hk * p.group + cgh;
              if (!(pair_r & 1) && (sc.h36_do_nf[(int64_t(batch) * sc.nqt + cqt) * p.query_heads + hq_r] != 0u)) {
                MbarWait(bar(A::DPF), ph);
                K2SanitizeSmem32KBWarp(sg);
              }
            }
#endif
            if (lane == 0) {
              const uint64_t gd = MakeSmemDesc(SmemAddr(sg + (SCA_H36_SEP_DS ? 0 : st * 32768)), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) MmaTsRaw(tb + 128, tb + kvr128::PackedCol(256, k), gd + k * 128, gid, r != 0 || k != 0);
              MmaCommitRaw(bar(A::OFree0 + (SCA_H36_SEP_DS ? 0 : st)));
            }
#if SCA_H36_SEP_DS
            if (nqt >= 0) {
              MbarWait(bar(A::LQ0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
              if (lane == 0) { issue_s(st1); MmaCommitRaw(bar(A::SF)); }
            }
            MbarWait(bar(A::DSF), ph); TmemFenceAfterSync(); __syncwarp();
            const uint32_t round_nf_k_u = (kt_nf_k_u != 0u && !(pairs[cqt] & 1)) ? 1u : 0u;
            if (__builtin_expect(round_nf_k_u != 0u, 0)) {
              if (nqt >= 0) MbarWait(bar(A::SF), (r + 1) & 1u);
              K2SanitizeSmem32KBWarp(sk);
            }
            if (lane == 0) {
              IssueDq(tb + 384, sm + A::DS, sk, fmt);
              MmaCommitRaw(bar(A::DQReady));
              const uint64_t dsd = MakeSmemDesc(SmemAddr(sm + A::DS)).value;
              const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int aoff = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
                MmaSsRaw(tb, dsd + aoff, qd + k * 128, gid, r != 0 || k != 0);
              }
              MmaCommitRaw(bar(A::DSFree));
              MmaCommitRaw(bar(A::QFree0 + st));
            }
            if (__builtin_expect(round_nf_k_u != 0u && nqt >= 0, 0)) {
              MbarWait(bar(A::DQReady), ph);
              K2RestoreK32KBWarp(sk, p, batch, hk, kb);
            }
            if (nqt < 0) {
              MbarWait(bar(A::OFree0), ph);
              MbarWait(bar(A::DSFree), ph);
              MbarWait(bar(A::QFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::QFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::DQDrained), ph);
              break;
            }
            MbarWait(bar(A::DQDrained), ph);
            MbarWait(bar(A::LG0), (r + 1) & 1u); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) { issue_dp(0); MmaCommitRaw(bar(A::DPF)); }
#elif K2_LATE_S
            MbarWait(bar(A::DSF), ph); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) {
              IssueDq(tb + 384, sg + st * 32768, sk, fmt);
              MmaCommitRaw(bar(A::DQReady));
              const uint64_t dsd = MakeSmemDesc(SmemAddr(sg + st * 32768)).value;
              const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int aoff = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
                MmaSsRaw(tb, dsd + aoff, qd + k * 128, gid, r != 0 || k != 0);
              }
              MmaCommitRaw(bar(A::QFree0 + st));
            }
            if (nqt < 0) {
              MbarWait(bar(A::OFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::OFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::QFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::QFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::DQDrained), ph);
              break;
            }
            MbarWait(bar(A::LQ0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) { issue_s(st1); MmaCommitRaw(bar(A::SF)); }
            MbarWait(bar(A::DQDrained), ph);
            MbarWait(bar(A::LG0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) { issue_dp(st1); MmaCommitRaw(bar(A::DPF)); }
#else
            if (nqt >= 0) {
              MbarWait(bar(A::LQ0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
              if (lane == 0) { issue_s(st1); MmaCommitRaw(bar(A::SF)); }
            }
            MbarWait(bar(A::DSF), ph); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) {
              IssueDq(tb + 384, sg + st * 32768, sk, fmt);
              MmaCommitRaw(bar(A::DQReady));
              const uint64_t dsd = MakeSmemDesc(SmemAddr(sg + st * 32768)).value;
              const uint64_t qd = MakeSmemDesc(SmemAddr(sq + st * 32768), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const int aoff = ((k / 4) * A::Slab + (k % 4) * 32) / 16;
                MmaSsRaw(tb, dsd + aoff, qd + k * 128, gid, r != 0 || k != 0);
              }
              MmaCommitRaw(bar(A::QFree0 + st));
            }
            if (nqt < 0) {
              MbarWait(bar(A::OFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::OFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::QFree0 + st), (r / 2) & 1u);
              if (r >= 1) MbarWait(bar(A::QFree0 + ((r - 1) & 1)), ((r - 1) / 2) & 1u);
              MbarWait(bar(A::DQDrained), ph);
              break;
            }
            MbarWait(bar(A::DQDrained), ph);
            MbarWait(bar(A::LG0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
            if (lane == 0) { issue_dp(st1); MmaCommitRaw(bar(A::DPF)); }
#endif
            cqt = nqt; cgh = ngh;
          }
#if K2_DUAL_PUBLISHER
        } else if (warp == 14 || warp == 15) {
          if (lane == 0) {
            const int parity = warp - 14;
            int cqt = first_qt, cgh = first_gh;
            const int stripe = kt % Stripes;
            const uint32_t rdy0 = bar(A::SliceReady00 + parity * 2);
            const uint32_t rdy1 = bar(A::SliceReady00 + parity * 2 + 1);
            float* so0 = reinterpret_cast<float*>(sm + A::SO);
            float* so1 = reinterpret_cast<float*>(sm + A::SO + 16384);
            for (int r = 0;; ++r) {
              if ((r & 1) == parity) {
                const int pair = pairs[cqt];
                const int ord = (pair >> 1) & 0x1fffffff;
                const bool is_last = (pair & (1 << 30)) != 0;
                const bool first = (ord == 0);
                int slot_id = 0;
                const int64_t ep_slot_stride = int64_t(sc.nqt) * p.group;
                const int64_t turn_slot_stride = int64_t(Stripes) * ep_slot_stride;
                const int64_t dq_slot_stride = turn_slot_stride * 16384;
                if constexpr (kPersist) {
                  const int my_epoch = sc.live_epoch_base[int64_t(batch) * sc.nqt + cqt] * p.kv_heads + hk;
                  slot_id = my_epoch % SCA_H14_SLOTS;
                  int* ep = sc.epochs + slot_id * ep_slot_stride + cqt * p.group + cgh;
                  int esp = 0;
                  while (Acquire(ep) != my_epoch) { if (++esp >= 4) __nanosleep(16); }
                }
                int* turn = sc.turns + slot_id * turn_slot_stride + (stripe * sc.nqt + cqt) * p.group + cgh;
#if SCA_H36_FP16_DQ
                __half* dst_base = reinterpret_cast<__half*>(sc.dq) + slot_id * dq_slot_stride
                    + ((int64_t(stripe) * sc.nqt + cqt) * p.group + cgh) * 16384;
#else
                float* dst_base = sc.dq + slot_id * dq_slot_stride
                    + ((int64_t(stripe) * sc.nqt + cqt) * p.group + cgh) * 16384;
#endif
#if !K2_LATE_ACQ
                int spins = 0;
                while (Acquire(turn) != ord) {
                  if constexpr (K2_SPIN_SLEEP > 0) {
                    if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                  }
                }
#endif
#if SCA_H36_FP16_DQ
                MbarWait(rdy0, (r >> 1) & 1u);
#if K2_LATE_ACQ
                {
                  int spins = 0;
                  while (Acquire(turn) != ord) {
                    if constexpr (K2_SPIN_SLEEP > 0) {
                      if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                    }
                  }
                }
#endif
                H36PubChunk<16384>(dst_base, so0, first);
                MbarWait(rdy1, (r >> 1) & 1u);
                H36PubChunk<16384>(dst_base + 8192, so1, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree1));
#elif K2_DUAL_PP16
                MbarWait(rdy0, 0);
#if K2_LATE_ACQ
                {
                  int spins = 0;
                  while (Acquire(turn) != ord) {
                    if constexpr (K2_SPIN_SLEEP > 0) {
                      if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                    }
                  }
                }
#endif
                PubChunk<16384>(dst_base + 0, so0, first);
                MbarWait(rdy1, 0);
                PubChunk<16384>(dst_base + 4096, so1, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));

                MbarWait(rdy0, 1);
                PubChunk<16384>(dst_base + 8192, so0, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree1));

                MbarWait(rdy1, 1);
                PubChunk<16384>(dst_base + 12288, so1, first);
                asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree1));
#else
                MbarWait(rdy0, 0);
#if K2_LATE_ACQ
                {
                  int spins = 0;
                  while (Acquire(turn) != ord) {
                    if constexpr (K2_SPIN_SLEEP > 0) {
                      if (++spins >= 4) __nanosleep(K2_SPIN_SLEEP);
                    }
                  }
                }
#endif
                PubChunk<32768>(dst_base + 0, so0, first);
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));

                MbarWait(rdy0, 1);
                PubChunk<32768>(dst_base + 8192, so0, first);
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                dvpipe::MbarArrive(bar(A::SliceFree0));
#endif
                asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
                if constexpr (kPersist) {
                  if (!is_last) {
                    Release(turn, ord + 1);
                  } else {
                    Release(turn, 0);
                    bool do_fin = true;
                    if constexpr (Stripes > 1) {
                      const int present = sc.present_masks[int64_t(batch) * sc.nqt + cqt];
                      const int num_stripes = __popc(present);
                      if (num_stripes > 1) {
                        unsigned* dp = sc.stripes_done + slot_id * ep_slot_stride + cqt * p.group + cgh;
                        unsigned prev;
                        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                     : "=r"(prev) : "l"(dp) : "memory");
                        if (int(prev) + 1 == num_stripes) {
                          Release(reinterpret_cast<int*>(dp), 0);
                          do_fin = true;
                        } else {
                          do_fin = false;
                        }
                      }
                    }
                    *final_do = do_fin ? 1 : 0;
                    dvpipe::MbarArrive(bar(A::FinalReq));
                  }
                } else {
                  Release(turn, ord + 1);
                }
              }
              int ngh;
              const int nqt = K2NextRound(pairs, p.group, cqt, cgh, ngh);
              if (nqt < 0) break;
              cqt = nqt; cgh = ngh;
            }
          }
#endif // K2_DUAL_PUBLISHER
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    }
    TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    return;
  } else if (wg == 2) {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 152;" ::: "memory");
    const uint32_t tb = *slot & 511u;
    auto bar = [&](int i) { return SmemAddr(sm + A::Bars + 8 * i); };
    const uint32_t lane_base = uint32_t((warp & 3) * 32) << 16;
    const int row_d = (warp - 8) * 32 + lane;
    const int tid_d = tid - 256;
    for (;;) {
      K2AllSync();
      const int task = *claimed;
      if (task >= total_tasks) break;
      const int cohort = kPersist ? (task / sc.nkt) : 0;
      const int kt = kPersist ? (task % sc.nkt) : task;
      const int batch = kPersist ? (cohort / p.kv_heads) : batch_arg;
      const int hk = kPersist ? (cohort % p.kv_heads) : hk_arg;
      const int* pairs = sc.pairs + (int64_t(batch) * sc.nkt + kt) * sc.nqt;
      const int qfirst = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2] : 0;
      const int qlast = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2 + 1] : sc.nqt - 1;
      int first_gh = 0;
      const int first_qt = (qfirst <= qlast) ? K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_gh) : -1;
      if (first_qt >= 0) {
        int cqt = first_qt, cgh = first_gh;
        uint32_t final_phase = 0;
#if SCA_H36_FP16_DQ
        const int kb = kt * 128;
        const int8_t* const tile_shifts =
            sc.h36_shifts +
            (int64_t(batch) * sc.nqt * p.query_heads + int64_t(hk) * p.group) * 128;
        const uint32_t kt_nf_k_u =
            sc.h36_partials[((int64_t(batch) * p.kv_heads + hk) * sc.nkt + kt) * 2 + 1] & 1u;
        if (__builtin_expect(kt_nf_k_u != 0u, 0)) {
          K2ScanDrainNfK(p, batch, hk, kb, row_d, drain_nf_k);
        }
#endif
        for (int r = 0;; ++r) {
          const int pair = pairs[cqt];
          {
#if SCA_H36_FP16_DQ
            const int sh = static_cast<int>(tile_shifts[(int64_t(cqt) * p.query_heads + cgh) * 128 + row_d]);
            const float inv_scale = __uint_as_float(static_cast<uint32_t>(127 + sh) << 23);
#endif
            MbarWait(bar(A::DQReady), r & 1u); TmemFenceAfterSync();
#if SCA_H36_FP16_DQ && SCA_H36_SEP_DS
            if (__builtin_expect(!(pair & 1) && kt_nf_k_u != 0u, 0)) {
              K2FixupDrainNfK(p, batch, hk, kb, cqt, tb, sm + A::DS, drain_nf_k);
            }
#endif
            float v0[32], v1[32], v2[32], v3[32];
            TmemLoad32(lane_base | (tb + 384), v0);
            TmemLoad32(lane_base | (tb + 384 + 32), v1);
            TmemLoad32(lane_base | (tb + 384 + 64), v2);
            TmemLoad32(lane_base | (tb + 384 + 96), v3);
            TmemWaitLd();
            TmemFenceBeforeSync();
            dvpipe::MbarArrive(bar(A::DQDrained));
            const int pub_id = r & 1;
#if SCA_H36_FP16_DQ
            auto push_fp16_slice = [&](int b_idx, const float (&va)[32], const float (&vb)[32]) {
              uint2 ps[16];
#pragma unroll
              for (int x = 0; x < 32; x += 4) {
                ps[x / 4] = make_uint2(
                    H36Pack2(va[x], va[x + 1], inv_scale),
                    H36Pack2(va[x + 2], va[x + 3], inv_scale));
                ps[8 + x / 4] = make_uint2(
                    H36Pack2(vb[x], vb[x + 1], inv_scale),
                    H36Pack2(vb[x + 2], vb[x + 3], inv_scale));
              }
              if (r > 0) MbarWait(bar(A::SliceFree0 + b_idx), (r - 1) & 1u);
              uint2* dst_so = reinterpret_cast<uint2*>(sm + A::SO + b_idx * 16384);
#pragma unroll
              for (int k = 0; k < 16; ++k) dst_so[k * 128 + row_d] = ps[k];
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2 + b_idx));
            };
            push_fp16_slice(0, v0, v1); push_fp16_slice(1, v2, v3);
#elif K2_DUAL_PP16
            auto push_slice = [&](int s_idx, const float (&v)[32]) {
              const int g = 4 * r + s_idx;
              const int b_idx = s_idx & 1;
              if (g >= 2) MbarWait(bar(A::SliceFree0 + b_idx), ((g - 2) >> 1) & 1u);
              float4* dst_so = reinterpret_cast<float4*>(sm + A::SO + b_idx * 16384);
#pragma unroll
              for (int x = 0; x < 32; x += 4)
                dst_so[(x / 4) * 128 + row_d] = make_float4(v[x], v[x + 1], v[x + 2], v[x + 3]);
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2 + b_idx));
            };
            push_slice(0, v0); push_slice(1, v1); push_slice(2, v2); push_slice(3, v3);
#else
            auto push_half = [&](int h, const float (&va)[32], const float (&vb)[32]) {
              const int hg = 2 * r + h;
              if (hg > 0) MbarWait(bar(A::SliceFree0), (hg - 1) & 1u);
              float4* dst_so = reinterpret_cast<float4*>(sm + A::SO);
#pragma unroll
              for (int x = 0; x < 32; x += 4)
                dst_so[(x / 4) * 128 + row_d] = make_float4(va[x], va[x + 1], va[x + 2], va[x + 3]);
#pragma unroll
              for (int x = 0; x < 32; x += 4)
                dst_so[(8 + x / 4) * 128 + row_d] = make_float4(vb[x], vb[x + 1], vb[x + 2], vb[x + 3]);
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2));
            };
            push_half(0, v0, v1); push_half(1, v2, v3);
#endif
          }
          if constexpr (kPersist) {
            if ((pair & (1 << 30)) != 0) {
              MbarWait(bar(A::FinalReq), final_phase);
              final_phase ^= 1u;
              if (*final_do) {
                const int my_epoch = sc.live_epoch_base[int64_t(batch) * sc.nqt + cqt] * p.kv_heads + hk;
                const int slot_id = my_epoch % SCA_H14_SLOTS;
                const int present = sc.present_masks[int64_t(batch) * sc.nqt + cqt];
                const int64_t ep_slot_stride = int64_t(sc.nqt) * p.group;
                const int64_t stripe_stride = ep_slot_stride * 16384;
                const float* dq_slot = sc.dq + slot_id * (int64_t(Stripes) * stripe_stride);
                const int64_t base4 = (int64_t(cqt) * p.group + cgh) * 4096;
                uint2* rounded = reinterpret_cast<uint2*>(sm + A::SO);
                for (int i = tid_d; i < 4096; i += 128) {
                  const int fg = i / 128, lrow = i % 128;
                  float4 sum = (present & 1)
                      ? LdGlobalCgF4(dq_slot + (base4 + i) * 4)
                      : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                  for (int s_idx = 1; s_idx < Stripes; ++s_idx) {
                    if (present & (1 << s_idx)) {
                      const float4 v = LdGlobalCgF4(dq_slot + s_idx * stripe_stride + (base4 + i) * 4);
                      sum.x = __fadd_rn(sum.x, v.x); sum.y = __fadd_rn(sum.y, v.y);
                      sum.z = __fadd_rn(sum.z, v.z); sum.w = __fadd_rn(sum.w, v.w);
                    }
                  }
                  const int qrow = cqt * 128 + lrow;
                  bool live = false;
                  if (qrow < p.q_length) {
                    const auto bounds = detail::RowBounds(p, batch, qrow);
                    live = bounds.lo <= bounds.hi;
                  }
                  union { E v[4]; uint2 bits; } out;
                  out.v[0] = __float2bfloat16_rn(live ? __fmul_rn(sum.x, p.scale) : 0.f);
                  out.v[1] = __float2bfloat16_rn(live ? __fmul_rn(sum.y, p.scale) : 0.f);
                  out.v[2] = __float2bfloat16_rn(live ? __fmul_rn(sum.z, p.scale) : 0.f);
                  out.v[3] = __float2bfloat16_rn(live ? __fmul_rn(sum.w, p.scale) : 0.f);
                  rounded[lrow * 32 + (fg ^ (lrow & 15))] = out.bits;
                }
                K2DrainSync();
                for (int i = tid_d; i < 4096; i += 128) {
                  const int lrow = i / 32, fg = i % 32, qrow = cqt * 128 + lrow;
                  if (qrow < p.q_length) {
                    const int64_t dst = ((int64_t(batch) * p.q_length + qrow) * p.query_heads
                                         + hk * p.group + cgh) * 32 + fg;
                    reinterpret_cast<uint2*>(p.dq)[dst] = rounded[lrow * 32 + (fg ^ (lrow & 15))];
                  }
                }
                K2DrainSync();
                if (tid_d == 0) {
                  asm volatile("fence.acq_rel.gpu;" ::: "memory");
                  Release(sc.epochs + slot_id * ep_slot_stride + cqt * p.group + cgh,
                          my_epoch + SCA_H14_SLOTS);
                }
              }
            }
          }
          int ngh;
          const int nqt = K2NextRound(pairs, p.group, cqt, cgh, ngh);
          if (nqt < 0) break;
          cqt = nqt; cgh = ngh;
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    }
    TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    return;
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 160;" ::: "memory");
    const uint32_t tb = *slot & 511u;
    unsigned char *sg = sm + A::G, *sk = sm + A::K, *sv = sm + A::V;
    float* nl = reinterpret_cast<float*>(sm + A::Stats);
    float* dl_base = nl + 128;
    uint32_t* pack_nf_mask = reinterpret_cast<uint32_t*>(sm + A::Stats + (K2_DOUBLE_DL ? 1536 : 1024));
    auto bar = [&](int i) { return SmemAddr(sm + A::Bars + 8 * i); };
    const uint32_t lane_base = uint32_t((warp & 3) * 32) << 16;
    const uint32_t scale_bad = isfinite(p.scale_log2) ? 0u : 1u;
    for (;;) {
      K2AllSync();
      const int task = *claimed;
      if (task >= total_tasks) break;
      const int cohort = kPersist ? (task / sc.nkt) : 0;
      const int kt = kPersist ? (task % sc.nkt) : task;
      const int batch = kPersist ? (cohort / p.kv_heads) : batch_arg;
      const int hk = kPersist ? (cohort % p.kv_heads) : hk_arg;
      const int kb = kt * 128;
      const int* pairs = sc.pairs + (int64_t(batch) * sc.nkt + kt) * sc.nqt;
      const int qfirst = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2] : 0;
      const int qlast = sc.ranges ? sc.ranges[(int64_t(batch) * sc.nkt + kt) * 2 + 1] : sc.nqt - 1;
      int first_gh = 0;
      const int first_qt = (qfirst <= qlast) ? K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_gh) : -1;
      if (first_qt >= 0) {
        float raw_l = -INFINITY, raw_d = 0.f;
        if (tid < 128) {
          const int64_t ix = (int64_t(batch) * p.query_heads + hk * p.group + first_gh) * p.q_length + first_qt * 128 + tid;
          raw_l = p.lse_in[ix]; raw_d = p.delta[ix];
        }
        int round = 0;
        for (int qt = qlast; qt >= qfirst; --qt) {
          const int pair = pairs[qt];
          if (pair < 0) continue;
          uint32_t vm[2] = {0xffffffffu, 0xffffffffu};
          if (!(pair & 1)) {
            const int key = kb + (warp % 4) * 32 + lane;
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; uint32_t mask = 0;
#pragma unroll 1
              for (int x = 0; x < 8; ++x) {
                const int64_t qi = int64_t(batch) * p.q_length + qt * 128 + q0 + x * 4;
                const int4 l = *reinterpret_cast<const int4*>(p.row_lo + qi);
                const int4 h = *reinterpret_cast<const int4*>(p.row_hi + qi);
                if (key >= l.x && key <= h.x) mask |= 1u << (x * 4);
                if (key >= l.y && key <= h.y) mask |= 1u << (x * 4 + 1);
                if (key >= l.z && key <= h.z) mask |= 1u << (x * 4 + 2);
                if (key >= l.w && key <= h.w) mask |= 1u << (x * 4 + 3);
              }
              vm[blk] = mask;
            }
          }
          for (int gh = 0; gh < p.group; ++gh, ++round) {
            const uint32_t ph = round & 1u, sph = (round / 2) & 1u;
            const int st = round & 1;
            float* dl = dl_base + (K2_DOUBLE_DL ? (st * 128) : 0);
            int ngh;
            const int nqt = K2NextRound(pairs, p.group, qt, gh, ngh);
            if (tid < 128) {
              const uint32_t abits = __float_as_uint(raw_l) & 0x7fffffffu;
              const bool lse_sp = abits >= 0x7d000000u;
              nl[tid] = lse_sp ? (isnan(raw_l) ? raw_l : -INFINITY) : __fmul_rn(raw_l, -pt::kLog2e);
              dl[tid] = raw_d;
              const uint32_t any_sp_w = __any_sync(0xffffffffu, lse_sp);
              if (lane == 0) pack_nf_mask[4 + warp] = any_sp_w;
            }
            if (tid == 0) *sm_nf_q = 0u;
            K2PackSync();
            if (tid < 128 && nqt >= 0) {
              const int64_t ix = (int64_t(batch) * p.query_heads + hk * p.group + ngh) * p.q_length + nqt * 128 + tid;
              raw_l = p.lse_in[ix]; raw_d = p.delta[ix];
            }
            float pe[2][32];
            uint4 pm01 = make_uint4(0u, 0u, 0u, 0u);
            MbarWait(bar(A::SF), ph); TmemFenceAfterSync();
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32;
              TmemLoad32(lane_base | (tb + 256 + q0), pe[blk]); TmemWaitLd();
              uint32_t packed[16];
              const uint32_t nf_p = (pair & 1)
                  ? kvr128::PStageFullFast<E>(pe[blk], nl + q0, p.scale_log2, packed)
                  : kvr128::PStageVmFast<E>(pe[blk], nl + q0, vm[blk], p.scale_log2, packed);
              const uint32_t bad = nf_p | pack_nf_mask[4 + (warp / 4) * 2 + blk] | scale_bad;
              if (__builtin_expect(__any_sync(0xffffffffu, bad != 0u), 0)) {
                kvr128::PStageColdTmem(lane_base | (tb + 256 + q0), p, batch, hk * p.group + gh,
                                       qt * 128 + q0, (pair & 1) ? 0xffffffffu : vm[blk]);
                TmemLoad32(lane_base | (tb + 256 + q0), pe[blk]); TmemWaitLd();
                kvr128::PStageColdPackTmem<E>(lane_base | (tb + 256 + q0));
              } else {
                dkpipe::TmemStore16(lane_base | (tb + 256 + q0), packed);
              }
            }
            TmemWaitSt();
#if SCA_H36_SEP_DS
            if (__builtin_expect(!(pair & 1) && (sc.h36_do_nf[(int64_t(batch) * sc.nqt + qt) * p.query_heads + hk * p.group + gh] != 0u), 0)) {
              pm01 = K2ExtractProbMasks2Tmem(lane_base | (tb + 256 + (warp / 4) * 64));
            }
#endif
            TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::PF));
#if SCA_H36_SEP_DS
            if (!(pair & 1)) {
              uint4* const sq_u4 = reinterpret_cast<uint4*>(sm + A::Q + st * 32768);
              uint32_t q_nf = 0u;
#pragma unroll 1
              for (int k = 0; k < 8; ++k) {
                const uint4 qv = sq_u4[k * 256 + tid];
                q_nf |= K2NfMask2(qv.x) | K2NfMask2(qv.y) | K2NfMask2(qv.z) | K2NfMask2(qv.w);
              }
              if (__builtin_expect(q_nf != 0u, 0)) {
                K2SanitizeSqCold(sq_u4, sm_nf_q);
              }
            }
#endif
            MbarWait(bar(A::DPF), ph); TmemFenceAfterSync();
            uint32_t dsv[2][16];
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; float dp[32];
              TmemLoad32(lane_base | (tb + 384 + q0), dp); TmemWaitLd();
              if (pair & 1) kvr128::DsStage<E, false>(pe[blk], dp, dl + q0, 0xffffffffu, dsv[blk]);
              else kvr128::DsStage<E, true>(pe[blk], dp, dl + q0, vm[blk], dsv[blk]);
            }
#if SCA_H36_SEP_DS
            if (round > 0) MbarWait(bar(A::DSFree), (round - 1) & 1u);
#else
            MbarWait(bar(A::OFree0 + st), sph);
#endif
            TmemFenceAfterSync();
#pragma unroll
            for (int blk = 0; blk < 2; ++blk)
              TransposeDs(SCA_H36_SEP_DS ? sm + A::DS : sg + st * 32768, (warp % 4) * 32 + lane, (warp / 4) * 64 + blk * 32, dsv[blk]);
#if SCA_H36_SEP_DS
            if (__builtin_expect(!(pair & 1) && (sc.h36_do_nf[(int64_t(batch) * sc.nqt + qt) * p.query_heads + hk * p.group + gh] != 0u), 0)) {
              K2FixupRoundNfDo(p, batch, hk * p.group + gh, qt, tb, bar(A::OFree0), ph,
                               make_uint2(vm[0], vm[1]), make_uint2(pm01.x, pm01.y),
                               make_uint2(pm01.z, pm01.w), pack_nf_mask);
            }
            FenceProxyAsyncShared();
            if (!(pair & 1)) K2PackSync();
            TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::DSF));
            if (__builtin_expect(!(pair & 1) && (*sm_nf_q != 0u), 0)) {
              K2FixupSmNfQ(p, batch, hk * p.group + gh, qt, tb, bar(A::QFree0 + st), sph,
                           make_uint2(vm[0], vm[1]), sm + A::DS, pack_nf_mask);
            }
#else
            FenceProxyAsyncShared(); TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::DSF));
#endif
            K2PackSync();
          }
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
      const int row = (warp % 4) * 32 + lane, j = kb + row;
      const bool is_k = warp < 4;
      const bool prev = kb < p.prev_length;
      const bool store_tma = prev ? lp.maps.has_dprev_kv_map : lp.maps.has_dkv_map;
      unsigned char* sout = is_k ? sk : sv;
      void* out;
      if (j < p.prev_length)
        out = KeyGradRow<E, false>(is_k ? p.dprev_k : p.dprev_v, (int64_t(batch) * p.prev_length + j) * p.kv_heads + hk, 128);
      else
        out = KeyGradRow<E, false>(is_k ? p.dk : p.dv, (int64_t(batch) * p.k_length + j - p.prev_length) * p.kv_heads + hk, 128);
#pragma unroll 1
      for (int c = 0; c < 128; c += 32) {
        float vals[32];
        if (first_qt >= 0) { TmemLoad32(lane_base | (tb + (is_k ? 0 : 128) + c), vals); TmemWaitLd(); }
        else { for (int x = 0; x < 32; ++x) vals[x] = 0.f; }
        if (store_tma) {
          union { uint4 v[4]; uint32_t w[16]; } packed;
          const float2 mul = make_float2(is_k ? p.scale : 1.f, is_k ? p.scale : 1.f);
#pragma unroll
          for (int x = 0; x < 16; ++x) {
            const float2 m = pt::MulX2(make_float2(vals[2 * x], vals[2 * x + 1]), mul);
            packed.w[x] = pt::Pack2Fast<E>::Of(m.x, m.y);
          }
          uint4* chunks = reinterpret_cast<uint4*>(sout + (c / 64) * A::Slab + row * 128);
#pragma unroll
          for (int x = 0; x < 4; ++x) chunks[((c % 64) / 8 + x) ^ (row & 7)] = packed.v[x];
        } else {
          StoreKeyGrad32<E, false>(out, c, 128, vals, is_k ? p.scale : 1.f);
        }
      }
      if (store_tma) {
        FenceProxyAsyncShared(); K2PackSync();
        if (tid == 0) {
          const CUtensorMap* km = prev ? &lp.maps.dprev_k : &lp.maps.dk;
          const CUtensorMap* vm = prev ? &lp.maps.dprev_v : &lp.maps.dv;
          const int keyrow = prev ? kb : kb - p.prev_length;
#pragma unroll
          for (int s_idx = 0; s_idx < 2; ++s_idx) for (int rr = 0; rr < 128; rr += kTmaRows) {
            TmaStoreAtom(km, SmemAddr(sk) + s_idx * A::Slab + rr * 128, s_idx * 64, hk, keyrow + rr, batch);
            TmaStoreAtom(vm, SmemAddr(sv) + s_idx * A::Slab + rr * 128, s_idx * 64, hk, keyrow + rr, batch);
          }
          TmaStoreCommit();
          asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
        }
      }
      TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    }
    TmemFenceBeforeSync(); K2AllSync(); TmemFenceAfterSync();
    if (warp == 0) TmemDealloc(tb, 512);
    return;
  }
}

template<int Stripes>
__global__ __launch_bounds__(512, 1) void K2CoreT(
    const __grid_constant__ UmmaLaunchParams lp, const __grid_constant__ FusedCohortScratch sc,
    int batch_arg, int hk_arg) {
  static_assert(Stripes == 1 || Stripes == 2 || Stripes == 4);
  K2CoreBodyFast<false, Stripes>(lp, sc, batch_arg, hk_arg);
}

template<int Stripes>
__global__ __launch_bounds__(512, 1) void K2CoreSlowT(
    const __grid_constant__ UmmaLaunchParams lp, const __grid_constant__ FusedCohortScratch sc,
    int batch_arg, int hk_arg) {
  static_assert(Stripes == 1 || Stripes == 2 || Stripes == 4);
  K2CoreBodySlow<false, Stripes, true>(lp, sc, batch_arg, hk_arg);
}

#if SCA_H14_PERSIST
__global__ __launch_bounds__(512, 1) void K2CorePersist(
    const __grid_constant__ UmmaLaunchParams lp, const __grid_constant__ FusedCohortScratch sc) {
  K2CoreBodySlow<true, SCA_H6_STRIPES, false>(lp, sc, 0, 0);
}
#endif

} // namespace fused_cohort
} // namespace xattn::ops::flash_sca_native::umma
