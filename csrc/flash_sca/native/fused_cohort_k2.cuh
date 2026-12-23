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
#ifndef K2_LATE_ACQ
#define K2_LATE_ACQ 1
#endif
static_assert(K2_LATE_ACQ == 0 || K2_LATE_ACQ == 1);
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
              "H36 requires dual publisher and two 16KiB SO slices");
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
static_assert(K2Plan::Stats + (K2_DOUBLE_DL ? 1536 : 1024) + 16 <= K2Plan::Bytes);

__device__ __forceinline__ bool K2NextRound(const int* pairs, int group, int qt, int gh, int& nqt, int& ngh) {
  if (gh + 1 < group) { nqt = qt; ngh = gh + 1; return true; }
  ngh = 0;
  for (nqt = qt - 1; nqt >= 0; --nqt) if (pairs[nqt] >= 0) return true;
  return false;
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
__device__ __forceinline__ void K2ExtractProbMasks(const uint32_t (&packed)[16],
                                                   uint32_t& p_pos, uint32_t& p_nan) {
  uint32_t pm = 0u, nm = 0u;
#pragma unroll
  for (int x = 0; x < 32; ++x) {
    const uint16_t bits = static_cast<uint16_t>(
        (x & 1) ? (packed[x >> 1] >> 16) : (packed[x >> 1] & 0xffffu));
    const float pb = __bfloat162float(__ushort_as_bfloat16(bits));
    if (isnan(pb)) nm |= (1u << x);
    else if (pb > 0.f) pm |= (1u << x);
  }
  p_pos = pm;
  p_nan = nm;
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
__device__ __forceinline__ bool K2SanitizeSmem32KBWarp(unsigned char* base, int lane) {
  uint4* const p4 = reinterpret_cast<uint4*>(base);
  uint32_t any = 0u;
  for (int i = lane; i < 2048; i += 32) {
    const uint4 v = p4[i];
    const uint32_t nf = K2NfMask2(v.x) | K2NfMask2(v.y) | K2NfMask2(v.z) | K2NfMask2(v.w);
    if (__builtin_expect(nf != 0u, 0)) {
      any |= nf;
      p4[i] = K2SanitizeU4(v);
    }
  }
  const bool sanitized = __any_sync(0xffffffffu, any != 0u);
  if (sanitized) FenceProxyAsyncShared();
  __syncwarp();
  return sanitized;
}
__device__ __forceinline__ void K2RestoreK32KBWarp(unsigned char* sk, const Params& p,
                                                   int batch, int hk, int kb, int lane) {
  const bool is_prev = (p.prev_length > 0 && kb < p.prev_length);
  const Operand& op = is_prev ? p.prev_k : p.k;
  const int64_t lr0 = is_prev ? int64_t(kb) : (int64_t(kb) - p.prev_length);
  const auto* base_k = static_cast<const __nv_bfloat16*>(op.ptr) +
                       int64_t(batch) * op.batch_stride + int64_t(hk) * op.head_stride;
  for (int idx = lane; idx < 2048; idx += 32) {
    const int k = idx >> 4;
    const int c8 = idx & 15;
    const int slab = c8 >> 3;
    const int chunk = c8 & 7;
    const uint4 val = reinterpret_cast<const uint4*>(base_k + (lr0 + k) * op.row_stride)[c8];
    uint4* const dst_row = reinterpret_cast<uint4*>(sk + slab * Plan::Slab + k * 128);
    dst_row[chunk ^ (k & 7)] = val;
  }
  FenceProxyAsyncShared();
  __syncwarp();
}

template <bool kPersist, int Stripes = SCA_H6_STRIPES>
__device__ __forceinline__ void K2CoreBody(
    const UmmaLaunchParams& lp, FusedCohortScratch sc, int batch_arg, int hk_arg) {
  using E = __nv_bfloat16;
  using A = K2Plan;
  const Params& p = lp.params;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + A::Ctrl);
  int* claimed = reinterpret_cast<int*>(sm + A::Ctrl + 4);
  int* final_do = reinterpret_cast<int*>(sm + A::Ctrl + 8);
  uint32_t* sm_nf_q = reinterpret_cast<uint32_t*>(sm + A::Ctrl + 12);
  uint32_t* drain_nf_k = reinterpret_cast<uint32_t*>(sm + A::Ctrl + 16);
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
    bool bars_inited = false;
    for (;;) {
      if (warp == 12 && lane == 0) {
        const int next_task = atomicAdd(sc.counter, 1u);
        *claimed = next_task;
        if (bars_inited) {
          for (int i = 0; i < A::Count; ++i) {
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(bar(i)) : "memory");
          }
          bars_inited = false;
        }
        if (next_task < total_tasks) {
          for (int i = 0; i < A::Count; ++i) {
            int cnt = 1;
            if (i == A::PF || i == A::DSF) cnt = 256;
            else if (i == A::DQDrained || i == A::SliceReady00 || i == A::SliceReady01 ||
                     i == A::SliceReady10 || i == A::SliceReady11) cnt = 128;
            MbarInit(bar(i), cnt);
          }
          MbarInitFence();
          bars_inited = true;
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
      int first_qt = -1, first_gh = 0;
      const bool has_any = (qfirst <= qlast) && K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_qt, first_gh);
      if (has_any) {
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
              MbarArriveExpectTx(bar(A::LG0 + gst), 32768);
              for (int s = 0; s < 2; ++s) for (int rr = 0; rr < 128; rr += kTmaRows)
                TmaLoad4D(sg + gst * 32768 + s * A::Slab + rr * 128, &lp.maps.dy, bar(A::LG0 + gst), s * 64, hq, cqt * 128 + rr, batch);
              int nqt, ngh;
              if (!K2NextRound(pairs, p.group, cqt, cgh, nqt, ngh)) break;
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
          const bool kt_nf_k =
              (sc.h36_partials[((int64_t(batch) * p.kv_heads + hk) * sc.nkt + kt) * 2 + 1] & 1u) != 0u;
#endif
          for (int r = 0;; ++r) {
            int nqt, ngh;
            const bool more = K2NextRound(pairs, p.group, cqt, cgh, nqt, ngh);
            const int st = r & 1, ph = r & 1, st1 = (r + 1) & 1;
            const uint32_t sph1 = ((r + 1) / 2) & 1u;
#if SCA_H36_SEP_DS
            const bool full_tile = (pairs[cqt] & 1) != 0;
            const int hq_r = hk * p.group + cgh;
            const bool round_nf_do =
                !full_tile && (sc.h36_do_nf[(int64_t(batch) * sc.nqt + cqt) * p.query_heads + hq_r] != 0u);
#endif
            MbarWait(bar(A::PF), ph); TmemFenceAfterSync(); __syncwarp();
#if SCA_H36_SEP_DS
            if (__builtin_expect(round_nf_do, 0)) {
              MbarWait(bar(A::DPF), ph);
              K2SanitizeSmem32KBWarp(sg, lane);
            }
#endif
            if (lane == 0) {
              const uint64_t gd = MakeSmemDesc(SmemAddr(sg + (SCA_H36_SEP_DS ? 0 : st * 32768)), A::Slab / 16, 64).value;
#pragma unroll
              for (int k = 0; k < 8; ++k) MmaTsRaw(tb + 128, tb + kvr128::PackedCol(256, k), gd + k * 128, gid, r != 0 || k != 0);
              MmaCommitRaw(bar(A::OFree0 + (SCA_H36_SEP_DS ? 0 : st)));
            }
#if SCA_H36_SEP_DS
            if (more) {
              MbarWait(bar(A::LQ0 + st1), sph1); TmemFenceAfterSync(); __syncwarp();
              if (lane == 0) { issue_s(st1); MmaCommitRaw(bar(A::SF)); }
            }
            MbarWait(bar(A::DSF), ph); TmemFenceAfterSync(); __syncwarp();
            const bool round_nf_k = !full_tile && kt_nf_k;
            if (__builtin_expect(round_nf_k, 0)) {
              if (more) MbarWait(bar(A::SF), (r + 1) & 1u);
              K2SanitizeSmem32KBWarp(sk, lane);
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
            if (__builtin_expect(round_nf_k && more, 0)) {
              MbarWait(bar(A::DQReady), ph);
              K2RestoreK32KBWarp(sk, p, batch, hk, kb, lane);
            }
            if (!more) {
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
            if (!more) {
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
            if (more) {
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
            if (!more) {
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
                // Each publisher sees its ready barriers once every two rounds.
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
                // 4x16 KiB ping-pong SO with wait_group.read 1 (D39, J683 0/0/0)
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
                // Control: 2x32 KiB single SO buffer (PR33)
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
              int nqt, ngh;
              if (!K2NextRound(pairs, p.group, cqt, cgh, nqt, ngh)) break;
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
      int first_qt = -1, first_gh = 0;
      const bool has_any = (qfirst <= qlast) && K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_qt, first_gh);
      if (has_any) {
        int cqt = first_qt, cgh = first_gh;
        uint32_t final_phase = 0;
#if SCA_H36_FP16_DQ
        const int kb = kt * 128;
        const int8_t* const tile_shifts =
            sc.h36_shifts +
            (int64_t(batch) * sc.nqt * p.query_heads + int64_t(hk) * p.group) * 128;
        const bool kt_nf_k =
            (sc.h36_partials[((int64_t(batch) * p.kv_heads + hk) * sc.nkt + kt) * 2 + 1] & 1u) != 0u;
        if (__builtin_expect(kt_nf_k, 0)) {
          const uint4* const krow =
              reinterpret_cast<const uint4*>(K2OrigKeyPtr(p, batch, hk, kb + row_d));
          uint32_t nf = 0u;
#pragma unroll
          for (int u = 0; u < 16; ++u) {
            const uint4 kv = krow[u];
            nf |= K2NfMask2(kv.x) | K2NfMask2(kv.y) | K2NfMask2(kv.z) | K2NfMask2(kv.w);
          }
          const uint32_t ballot = __ballot_sync(0xffffffffu, nf != 0u);
          if (lane == 0) drain_nf_k[warp - 8] = ballot;
          K2DrainSync();
        }
#endif
        for (int r = 0;; ++r) {
          const int pair = pairs[cqt];
          const bool is_last = (pair & (1 << 30)) != 0;
          {
#if SCA_H36_FP16_DQ
            // Coalesced per-row shift load before DQReady wait (128B per round, 0 extra regs).
            const int sh = static_cast<int>(tile_shifts[(int64_t(cqt) * p.query_heads + cgh) * 128 + row_d]);
            const float inv_scale = __uint_as_float(static_cast<uint32_t>(127 + sh) << 23);
            const bool full_tile = (pair & 1) != 0;
#endif
            MbarWait(bar(A::DQReady), r & 1u); TmemFenceAfterSync();
            float v0[32], v1[32], v2[32], v3[32];
            TmemLoad32(lane_base | (tb + 384), v0);
            TmemLoad32(lane_base | (tb + 384 + 32), v1);
            TmemLoad32(lane_base | (tb + 384 + 64), v2);
            TmemLoad32(lane_base | (tb + 384 + 96), v3);
            TmemWaitLd();
#if SCA_H36_FP16_DQ && SCA_H36_SEP_DS
            if (__builtin_expect(!full_tile && kt_nf_k, 0)) {
              const int q_abs = cqt * 128 + row_d;
              const auto bd = detail::RowBounds(p, batch, q_abs);
              const int klo = max(0, bd.lo - kb);
              const int khi = min(127, bd.hi - kb);
              if (klo <= khi) {
                for (int w = 0; w < 4; ++w) {
                  uint32_t m = drain_nf_k[w];
                  while (m != 0u) {
                    const int lk = w * 32 + (__ffs(m) - 1);
                    m &= m - 1u;
                    if (lk >= klo && lk <= khi) {
                      const float ds_val = __bfloat162float(
                          *reinterpret_cast<const __nv_bfloat16*>(sm + A::DS + Swizzle(lk, row_d)));
                      const __nv_bfloat16* const krow = K2OrigKeyPtr(p, batch, hk, kb + lk);
                      for (int d = 0; d < 32; ++d) {
                        const float kv0 = __bfloat162float(krow[d]);
                        if (!isfinite(kv0)) v0[d] = fmaf(ds_val, kv0, v0[d]);
                        const float kv1 = __bfloat162float(krow[32 + d]);
                        if (!isfinite(kv1)) v1[d] = fmaf(ds_val, kv1, v1[d]);
                        const float kv2 = __bfloat162float(krow[64 + d]);
                        if (!isfinite(kv2)) v2[d] = fmaf(ds_val, kv2, v2[d]);
                        const float kv3 = __bfloat162float(krow[96 + d]);
                        if (!isfinite(kv3)) v3[d] = fmaf(ds_val, kv3, v3[d]);
                      }
                    }
                  }
                }
              }
            }
#endif
            TmemFenceBeforeSync();
            dvpipe::MbarArrive(bar(A::DQDrained));
            const int pub_id = r & 1;
#if SCA_H36_FP16_DQ
            // Pack slice 0 before SliceFree0 so Publisher starts UBLKRED(SO[0]) immediately,
            // then pack slice 1 in parallel with UBLKRED(SO[0]) before SliceFree1!
            auto push_fp16_slice = [&](int b, const float (&va)[32], const float (&vb)[32]) {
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
              if (r > 0) MbarWait(bar(A::SliceFree0 + b), (r - 1) & 1u);
              uint2* dst_so = reinterpret_cast<uint2*>(sm + A::SO + b * 16384);
#pragma unroll
              for (int k = 0; k < 16; ++k) dst_so[k * 128 + row_d] = ps[k];
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2 + b));
            };
            push_fp16_slice(0, v0, v1); push_fp16_slice(1, v2, v3);
#elif K2_DUAL_PP16
            auto push_slice = [&](int s, const float (&v)[32]) {
              const int g = 4 * r + s;
              const int b = s & 1;
              if (g >= 2) MbarWait(bar(A::SliceFree0 + b), ((g - 2) >> 1) & 1u);
              float4* dst_so = reinterpret_cast<float4*>(sm + A::SO + b * 16384);
#pragma unroll
              for (int x = 0; x < 32; x += 4)
                dst_so[(x / 4) * 128 + row_d] = make_float4(v[x], v[x + 1], v[x + 2], v[x + 3]);
              FenceProxyAsyncShared();
              dvpipe::MbarArrive(bar(A::SliceReady00 + pub_id * 2 + b));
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
            if (is_last) {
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
                  for (int s = 1; s < Stripes; ++s) {
                    if (present & (1 << s)) {
                      const float4 v = LdGlobalCgF4(dq_slot + s * stripe_stride + (base4 + i) * 4);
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
          int nqt, ngh;
          if (!K2NextRound(pairs, p.group, cqt, cgh, nqt, ngh)) break;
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
    uint32_t* pack_nf_mask = reinterpret_cast<uint32_t*>(sm + A::Stats + (K2_DOUBLE_DL ? 1536 : 1024));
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
      int first_qt = -1, first_gh = 0;
      const bool has_any = (qfirst <= qlast) && K2NextRound(pairs, p.group, qlast + 1, p.group - 1, first_qt, first_gh);
      if (has_any) {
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
            const uint32_t ph = round & 1u, sph = (round / 2) & 1u;
            const int st = round & 1;
            float* dl = dl_base + (K2_DOUBLE_DL ? (st * 128) : 0);
            int nqt, ngh;
            const bool has_next = K2NextRound(pairs, p.group, qt, gh, nqt, ngh);
            if (tid < 128) {
              nl[tid] = isnan(raw_l) ? raw_l : (isfinite(raw_l) ? raw_l : INFINITY);
              dl[tid] = raw_d;
            }
            if (tid == 0) *sm_nf_q = 0u;
            K2PackSync();
            if (tid < 128 && has_next) {
              const int64_t ix = (int64_t(batch) * p.query_heads + hk * p.group + ngh) * p.q_length + nqt * 128 + tid;
              raw_l = p.lse_in[ix]; raw_d = p.delta[ix];
            }
            float pe[2][32];
            uint32_t p_pos0 = 0u, p_pos1 = 0u, p_nan0 = 0u, p_nan1 = 0u;
            MbarWait(bar(A::SF), ph); TmemFenceAfterSync();
#if SCA_H36_SEP_DS
            if (!full_tile) {
              uint4* const sq_u4 = reinterpret_cast<uint4*>(sm + A::Q + st * 32768);
              uint32_t q_nf = 0u;
#pragma unroll
              for (int k = 0; k < 8; ++k) {
                const uint4 qv = sq_u4[k * 256 + tid];
                const uint32_t nf = K2NfMask2(qv.x) | K2NfMask2(qv.y) | K2NfMask2(qv.z) | K2NfMask2(qv.w);
                if (__builtin_expect(nf != 0u, 0)) {
                  q_nf |= nf;
                  sq_u4[k * 256 + tid] = K2SanitizeU4(qv);
                }
              }
              if (__builtin_expect(q_nf != 0u, 0)) atomicOr(sm_nf_q, 1u);
            }
#endif
#if K2_BATCH_TMLD
            TmemLoad32(lane_base | (tb + 256 + (warp / 4) * 64), pe[0]);
            TmemLoad32(lane_base | (tb + 256 + (warp / 4) * 64 + 32), pe[1]);
            TmemWaitLd();
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; uint32_t packed[16];
              if (full_tile) kvr128::PStageFullInPlace<E>(pe[blk], nl + q0, p.scale, p.scale_log2, packed);
              else {
                kvr128::PStageVmInPlace<E>(pe[blk], nl + q0, vm[blk], p.scale, p.scale_log2, packed);
                if (blk == 0) K2ExtractProbMasks(packed, p_pos0, p_nan0);
                else K2ExtractProbMasks(packed, p_pos1, p_nan1);
              }
              dkpipe::TmemStore16(lane_base | (tb + 256 + q0), packed);
            }
#else
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
              const int q0 = (warp / 4) * 64 + blk * 32; uint32_t packed[16];
              TmemLoad32(lane_base | (tb + 256 + q0), pe[blk]); TmemWaitLd();
              if (full_tile) kvr128::PStageFullInPlace<E>(pe[blk], nl + q0, p.scale, p.scale_log2, packed);
              else {
                kvr128::PStageVmInPlace<E>(pe[blk], nl + q0, vm[blk], p.scale, p.scale_log2, packed);
                if (blk == 0) K2ExtractProbMasks(packed, p_pos0, p_nan0);
                else K2ExtractProbMasks(packed, p_pos1, p_nan1);
              }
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
            if (round > 0) MbarWait(bar(A::DSFree), (round - 1) & 1u);
#else
            MbarWait(bar(A::OFree0 + st), sph);
#endif
            TmemFenceAfterSync();
#pragma unroll
            for (int blk = 0; blk < 2; ++blk)
              TransposeDs(SCA_H36_SEP_DS ? sm + A::DS : sg + st * 32768, (warp % 4) * 32 + lane, (warp / 4) * 64 + blk * 32, dsv[blk]);
#if SCA_H36_SEP_DS
            {
              const int hq_r = hk * p.group + gh;
              const bool round_nf_do =
                  !full_tile && (sc.h36_do_nf[(int64_t(batch) * sc.nqt + qt) * p.query_heads + hq_r] != 0u);
              if (__builtin_expect(round_nf_do, 0)) {
                MbarWait(bar(A::OFree0), ph); TmemFenceAfterSync();
                if (warp < 4) {
                  const uint4* const dyrow = reinterpret_cast<const uint4*>(
                      K2OrigDyPtr(p, batch, hq_r, qt * 128 + warp * 32 + lane));
                  uint32_t nf = 0u;
#pragma unroll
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
                    const uint32_t hit0 = vm[0] & pack_nf_mask[half_id * 2 + 0];
                    const uint32_t hit1 = vm[1] & pack_nf_mask[half_id * 2 + 1];
                    if (__any_sync(0xffffffffu, (hit0 | hit1) != 0u)) {
                      TmemFenceAfterSync();
                      for (int c = 0; c < 128; c += 32) {
                        float dv_acc[32];
                        TmemLoad32(lane_base | (tb + 128 + c), dv_acc); TmemWaitLd();
                        uint32_t m0 = hit0;
                        while (m0 != 0u) {
                          const int x = __ffs(m0) - 1;
                          m0 &= m0 - 1u;
                          const int q_local = half_id * 64 + x;
                          const float p_bf16 = K2SynthProb(p_pos0, p_nan0, x);
                          const __nv_bfloat16* const dyrow = K2OrigDyPtr(p, batch, hq_r, qt * 128 + q_local);
                          for (int d = 0; d < 32; ++d) {
                            const float dyv = __bfloat162float(dyrow[c + d]);
                            if (!isfinite(dyv)) dv_acc[d] = fmaf(p_bf16, dyv, dv_acc[d]);
                          }
                        }
                        uint32_t m1 = hit1;
                        while (m1 != 0u) {
                          const int x = __ffs(m1) - 1;
                          m1 &= m1 - 1u;
                          const int q_local = half_id * 64 + 32 + x;
                          const float p_bf16 = K2SynthProb(p_pos1, p_nan1, x);
                          const __nv_bfloat16* const dyrow = K2OrigDyPtr(p, batch, hq_r, qt * 128 + q_local);
                          for (int d = 0; d < 32; ++d) {
                            const float dyv = __bfloat162float(dyrow[c + d]);
                            if (!isfinite(dyv)) dv_acc[d] = fmaf(p_bf16, dyv, dv_acc[d]);
                          }
                        }
                        uint32_t tmp[32];
#pragma unroll
                        for (int d = 0; d < 32; ++d) tmp[d] = __float_as_uint(dv_acc[d]);
                        TmemStore32(lane_base | (tb + 128 + c), tmp);
                      }
                      TmemWaitSt(); TmemFenceBeforeSync();
                    }
                  }
                  K2PackSync();
                }
              }
            }
            FenceProxyAsyncShared();
            if (!full_tile) K2PackSync();
            TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::DSF));
            if (__builtin_expect(!full_tile && (*sm_nf_q != 0u), 0)) {
              const int hq_r = hk * p.group + gh;
              MbarWait(bar(A::QFree0 + st), sph); TmemFenceAfterSync();
              if (warp < 4) {
                const uint4* const qrow = reinterpret_cast<const uint4*>(
                    K2OrigQPtr(p, batch, hq_r, qt * 128 + warp * 32 + lane));
                uint32_t nf = 0u;
#pragma unroll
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
                  const uint32_t hit0 = vm[0] & pack_nf_mask[half_id * 2 + 0];
                  const uint32_t hit1 = vm[1] & pack_nf_mask[half_id * 2 + 1];
                  if (__any_sync(0xffffffffu, (hit0 | hit1) != 0u)) {
                    TmemFenceAfterSync();
                    const int key_local = (warp & 3) * 32 + lane;
                    for (int c = 0; c < 128; c += 32) {
                      float dk_acc[32];
                      TmemLoad32(lane_base | (tb + c), dk_acc); TmemWaitLd();
                      uint32_t m0 = hit0;
                      while (m0 != 0u) {
                        const int x = __ffs(m0) - 1;
                        m0 &= m0 - 1u;
                        const int q_local = half_id * 64 + x;
                        const float ds_bf16 = __bfloat162float(
                            *reinterpret_cast<const __nv_bfloat16*>(sm + A::DS + Swizzle(key_local, q_local)));
                        const __nv_bfloat16* const qrow = K2OrigQPtr(p, batch, hq_r, qt * 128 + q_local);
                        for (int d = 0; d < 32; ++d) {
                          const float qv = __bfloat162float(qrow[c + d]);
                          if (!isfinite(qv)) dk_acc[d] = fmaf(ds_bf16, qv, dk_acc[d]);
                        }
                      }
                      uint32_t m1 = hit1;
                      while (m1 != 0u) {
                        const int x = __ffs(m1) - 1;
                        m1 &= m1 - 1u;
                        const int q_local = half_id * 64 + 32 + x;
                        const float ds_bf16 = __bfloat162float(
                            *reinterpret_cast<const __nv_bfloat16*>(sm + A::DS + Swizzle(key_local, q_local)));
                        const __nv_bfloat16* const qrow = K2OrigQPtr(p, batch, hq_r, qt * 128 + q_local);
                        for (int d = 0; d < 32; ++d) {
                          const float qv = __bfloat162float(qrow[c + d]);
                          if (!isfinite(qv)) dk_acc[d] = fmaf(ds_bf16, qv, dk_acc[d]);
                        }
                      }
                      uint32_t tmp[32];
#pragma unroll
                      for (int d = 0; d < 32; ++d) tmp[d] = __float_as_uint(dk_acc[d]);
                      TmemStore32(lane_base | (tb + c), tmp);
                    }
                    TmemWaitSt(); TmemFenceBeforeSync();
                  }
                }
                K2PackSync();
              }
            }
#else
            FenceProxyAsyncShared(); TmemFenceBeforeSync(); dvpipe::MbarArrive(bar(A::DSF));
#endif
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
        if (has_any) { TmemLoad32(lane_base | (tb + (is_k ? 0 : 128) + c), vals); TmemWaitLd(); }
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
          for (int s = 0; s < 2; ++s) for (int rr = 0; rr < 128; rr += kTmaRows) {
            TmaStoreAtom(km, SmemAddr(sk) + s * A::Slab + rr * 128, s * 64, hk, keyrow + rr, batch);
            TmaStoreAtom(vm, SmemAddr(sv) + s * A::Slab + rr * 128, s * 64, hk, keyrow + rr, batch);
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
    const __grid_constant__ UmmaLaunchParams lp, FusedCohortScratch sc, int batch_arg, int hk_arg) {
  static_assert(Stripes == 1 || Stripes == 2 || Stripes == 4);
  K2CoreBody<false, Stripes>(lp, sc, batch_arg, hk_arg);
}

#if SCA_H14_PERSIST
__global__ __launch_bounds__(512, 1) void K2CorePersist(
    const __grid_constant__ UmmaLaunchParams lp, FusedCohortScratch sc) {
  K2CoreBody<true>(lp, sc, 0, 0);
}
#endif

} // namespace fused_cohort
} // namespace xattn::ops::flash_sca_native::umma
