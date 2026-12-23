// H11: split-P persistent forward as cta_group::2 CTA pairs over two q-heads of one GQA group.
//
// A cluster of 2 CTAs (one CTA pair) owns the same 128 query rows of two adjacent q-heads
// (hq0 = kvh * G + 2 * i, hq0 + 1; G even) and the same key range, so the masks are identical.
// The leader (rank 0) issues M = 256 UMMAs; each CTA keeps its own rows' TMEM (O 128 | S 64 |
// P 32 | Q dims 0..63 32, the split-P layout of PipeForwardPersistentKernel, so 2 CTAs/SM fit):
//   S  = Q K^T : A = own Q (k-steps 0..3 from TMEM, 4..7 SMEM), B = K, N = 64 keys: CTA r stages
//                keys 32 r .. 32 r + 31 (both 64-dim slabs, 8 KB per stage).
//   O += P V   : A = own P (TMEM), B = V, N = 128 dims: CTA r stages dims 64 r .. 64 r + 63 of
//                the 64 keys (one slab, 8 KB per stage).
// So each CTA loads half of K and half of V per 64-key step (the pair shares them) and the SMEM
// operand port reads per CTA and step drop from 640 to 384 cycles' worth against 512 MMA cycles.
// Measured (CI J237 vs the 1-CTA split-P body): bbq_mean_fwd 1.027x by time / 1.023x per clock,
// bbq_tail_b1_fwd 1.029x / 1.033x; full_32k_fwd 1.047x by time but 0.984x per clock: on full_32k
// the gain is a higher sustained SM clock (fewer SMEM/TMA bytes, lower power), not fewer cycles.
// With the softmax removed (timing probe) the pair runs 1.07 / 3.30 ms (bbq_mean / full): the
// softmax chain, not the operand port, is the critical path now.
//
// Synchronization: barriers the MMA waits on live in the leader (TMA .cta_group::2 completes
// bytes there; softmax warps of both CTAs arrive there, one elected lane per warp); MMA commits
// multicast to the same barrier offset in both CTAs, so every other wait is CTA-local. The
// leader's producer claims work tiles and writes them into both CTAs' tile rings.
// Determinism: each (b, qt, hq) output tile has one writer; the k-order of every MMA is fixed.
#pragma once

#include <atomic>
#include <cstdlib>

#include "flash_sca/native/umma_fwd_pipe.cuh"

namespace xattn::ops::flash_sca_native {
namespace umma {
namespace fwdpipe {
namespace pair2 {

// ---------------------------------------------------------------- 2-SM primitives
__device__ __forceinline__ uint32_t ClusterRank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
__device__ __forceinline__ void ClusterSync() {
  asm volatile(
      "barrier.cluster.arrive.release.aligned;\n\t"
      "barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ uint32_t Mapa(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void ArriveCluster(uint32_t cluster_addr) {
  // Explicit cluster-scoped relaxed arrival for TMEM / barrier-only cross-CTA handoffs:
  // satisfies PTX cluster-scope composition with tcgen05 fences without .release.cluster's
  // global-load drain stall (measured 2.05x slower when .release.cluster was used everywhere).
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];" ::"r"(cluster_addr)
               : "memory");
}
// Release form, for the tile ring: the peer reads what st.shared::cluster wrote before it.
__device__ __forceinline__ void ArriveClusterRelease(uint32_t cluster_addr) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(cluster_addr)
               : "memory");
}
__device__ __forceinline__ void StCluster(uint32_t cluster_addr, uint32_t v) {
  asm volatile("st.shared::cluster.u32 [%0], %1;" ::"r"(cluster_addr), "r"(v) : "memory");
}
// Parity wait with cluster-scope acquire: for barriers completed by the peer CTA, multicast
// commits or remote arrivals.
__device__ __forceinline__ void WaitC(uint32_t mbar, uint32_t phase) {
  asm volatile(
      "{\n\t"
      ".reg .pred P;\n\t"
      "LAB_WAITC_%=:\n\t"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1;\n\t"
      "@!P bra.uni LAB_WAITC_%=;\n\t"
      "}\n" ::"r"(mbar),
      "r"(phase)
      : "memory");
}
__device__ __forceinline__ void TmaLoad4D2(void* dst, const CUtensorMap* map, uint32_t mbar_cluster,
                                           int c0, int c1, int c2, int c3) {
  asm volatile(
      "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
      " [%0], [%1, {%3, %4, %5, %6}], [%2];" ::"r"(SmemAddr(dst)),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(mbar_cluster), "r"(c0), "r"(c1), "r"(c2), "r"(c3)
      : "memory");
}
__device__ __forceinline__ void MmaSs2(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc,
                                       uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc));
}
__device__ __forceinline__ void MmaTs2(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc,
                                       uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\t"
      "tcgen05.mma.cta_group::2.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(d),
      "r"(a), "l"(b), "r"(idesc), "r"(acc));
}
// Multicast commit: one arrive on the barrier at this offset in both CTAs of the pair.
__device__ __forceinline__ void Commit2(uint32_t mbar) {
  asm volatile(
      "tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64"
      " [%0], %1;" ::"r"(mbar),
      "h"(static_cast<uint16_t>(3))
      : "memory");
}
__device__ __forceinline__ void CopyQ2(uint32_t taddr, uint64_t sdesc) {
  asm volatile("tcgen05.cp.cta_group::2.128x256b [%0], %1;" ::"r"(taddr), "l"(sdesc));
}
__device__ __forceinline__ void TmemAlloc2(uint32_t cols, uint32_t* dst_smem) {
  asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(
                   SmemAddr(dst_smem)),
               "r"(cols)
               : "memory");
}
__device__ __forceinline__ void TmemRelinquish2() {
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void TmemDealloc2(uint32_t taddr, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;" ::"r"(taddr), "r"(cols)
               : "memory");
}

// ---------------------------------------------------------------- plan
struct Pair2Plan {
  static constexpr int kSmWarps = 4;
  static constexpr int kKS = 4;  // K half-stages (8 KB each)
  static constexpr int kVS = 4;  // V half-stages (8 KB each); 4 x 8 KB also stage the O tile
  static constexpr int kKeys = 64;
  static constexpr int kSmThreads = 32 * kSmWarps;
  static constexpr int kProducerWarp = kSmWarps;
  static constexpr int kMmaWarp = kSmWarps + 1;
  static constexpr int kThreads = 32 * (kSmWarps + 2);
  static constexpr int kCtasPerSm = 2;
  static constexpr int kAllocCols = 256;
  static constexpr int kOCol = 0;
  static constexpr int kSCol = 128;
  static constexpr int kPCol = kSCol + kKeys;     // packed P(j), 32 columns
  static constexpr int kQhCol = kPCol + kKeys / 2;  // Q dims 0..63, 32 columns
  static constexpr int kQhSteps = 4;
  static constexpr int kQSlabBytes = kPipeRows * 128;  // 16 KB
  static constexpr int kQBytes = 2 * kQSlabBytes;
  static constexpr int kKHalfRows = kKeys / 2;
  static constexpr int kKSlabBytes = kKHalfRows * 128;  // 4 KB: 32 keys x 64 dims
  static constexpr int kKStageBytes = 2 * kKSlabBytes;  // 8 KB
  static constexpr int kVStageBytes = kKeys * 128;      // 8 KB: 64 keys x 64 dims
  static constexpr int kQOff = 0;
  static constexpr int kKOff = kQOff + kQBytes;
  static constexpr int kVOff = kKOff + kKS * kKStageBytes;
  static constexpr int kBarQ = 0;
  static constexpr int kBarQEmpty = 1;
  static constexpr int kBarOStoreDone = 2;
  static constexpr int kBarTile = 3;  // 4 slots
  static constexpr int kBarKFull = 7;
  static constexpr int kBarKEmpty = kBarKFull + kKS;
  static constexpr int kBarVFull = kBarKEmpty + kKS;
  static constexpr int kBarVEmpty = kBarVFull + kVS;
  static constexpr int kBarS = kBarVEmpty + kVS;
  static constexpr int kBarP = kBarS + 1;
  static constexpr int kBarPv = kBarP + 1;
  static constexpr int kBarSC = kBarPv + 1;
  static constexpr int kBarNf = kBarSC + 1;            // kVS slots (matches V stage ring)
  static constexpr int kBarVScanReq = kBarNf + kVS;
  static constexpr int kBarVScanDone = kBarVScanReq + 1;
  static constexpr int kBarCount = kBarVScanDone + 1;
  static constexpr int kBarOff = kVOff + kVS * kVStageBytes;
  static constexpr int kSlotOff = kBarOff + ((kBarCount * 8 + 15) / 16) * 16;
  static constexpr int kTileRingOff = kSlotOff + 16;
  static constexpr int kNfOff = kTileRingOff + 4 * static_cast<int>(sizeof(PersistTileInfo));
  static constexpr int kPeerNfOff = kNfOff + kVS * 8;
  static constexpr int kScanStOff = kPeerNfOff + 8;
  static constexpr int kSmemBytes = kScanStOff + 8;
  static_assert(kQhCol + 8 * kQhSteps <= kAllocCols, "TMEM budget");
  static_assert(kCtasPerSm * (kSmemBytes + 1024) <= 233472, "2-CTA/SM SMEM budget");
  static_assert(kPipeRows * 128 * 2 <= kVS * kVStageBytes, "O stage fits in sv");
  static_assert(sizeof(PersistTileInfo) % 4 == 0, "tile info copied as words");
};

// The work tile of id work_id over (b, qt, kvh, head pair): DecodePersistWork's order with the
// group halved; .hq is the pair's first head (CTA r takes hq + r).
__device__ __forceinline__ PersistTileInfo DecodePair2Work(const UmmaLaunchParams& lp,
                                                           int work_id) {
  UmmaLaunchParams half = lp;  // only params.query_heads / group differ
  half.params.query_heads = lp.params.query_heads / 2;
  half.params.group = lp.params.group / 2;
  PersistTileInfo ti = DecodePersistWork(half, work_id);
  const int gh = ti.hq - ti.kvh * static_cast<int>(half.params.group);
  ti.hq = ti.kvh * static_cast<int>(lp.params.group) + 2 * gh;
  return ti;
}

__device__ __forceinline__ PersistTileInfo BuildPair2SingleTile(const UmmaLaunchParams& lp,
                                                                int b, int qt, int hq, int kvh) {
  const Params& p = lp.params;
  const int nqt = static_cast<int>((p.q_length + kPipeRows - 1) / kPipeRows);
  const int64_t q_row0 = static_cast<int64_t>(qt) * kPipeRows;
  const int64_t q_last = min(q_row0 + kPipeRows - 1, p.q_length - 1);
  const int64_t shift = p.total_length - p.q_length;
  const int t1 = static_cast<int>(min(q_last + shift, p.total_length - 1) / 64);
  int min_lo, max_lo, min_hi;
  int max_hi = static_cast<int>(min(q_last + shift, p.total_length - 1));
  if (lp.maps.tile128_bounds_ready && p.tile_bounds != nullptr) {
    const int64_t bqt = int64_t(b) * nqt + qt;
    const int4 tb = reinterpret_cast<const int4*>(p.tile_bounds + bqt * 4)[0];
    min_lo = tb.x;
    max_hi = tb.y;
    max_lo = tb.z;
    min_hi = tb.w;
  } else {
    const int64_t pos0 = q_row0 + shift;
    const int64_t lo0 = max(int64_t{0}, (pos0 / p.chunk - 1) * p.chunk);
    const int64_t pos1 = q_last + shift;
    const int64_t lo1 = max(int64_t{0}, (pos1 / p.chunk - 1) * p.chunk);
    const bool full_rows = (q_row0 + kPipeRows <= p.q_length);
    min_lo = static_cast<int>(lo0);
    max_lo = full_rows ? static_cast<int>(lo1) : INT_MAX;
    min_hi = full_rows ? static_cast<int>(min(pos0 - (p.strict ? 1 : 0), p.total_length - 1)) : -1;
  }
  const int t0 = min_lo / 64;
  const int n = (min_lo <= max_hi && t0 <= t1) ? (t1 - t0 + 1) : 0;
  return PersistTileInfo{b, qt, hq, kvh, t0, t1, n, max_lo, min_hi, 1, max_lo, min_hi};
}

// Decode a cta_group::2 work item into per-CTA tile descriptors (ti0 for rank 0, ti1 for rank 1).
// Even GQA groups keep the exact DecodePair2Work schedule (bit-identical to 2-head pairs).
// Odd GQA groups >= 3 (e.g. G=3 for 12/4, 18/6, 24/8) pair the first (G/2) query-head pairs on
// each query tile and M-pair adjacent query tiles (2*m, 2*m+1) for the orphan query head (G-1)
// within the same (b, kvh, m) cluster group for full L2 K/V reuse.
__device__ __forceinline__ void DecodePair2WorkBoth(const UmmaLaunchParams& lp, int work_id,
                                                    PersistTileInfo& ti0, PersistTileInfo& ti1) {
  const Params& p = lp.params;
  const int G = static_cast<int>(p.group);
  if ((G & 1) == 0) {
    ti0 = DecodePair2Work(lp, work_id);
    ti1 = ti0;
    ti1.hq = ti0.hq + 1;
    return;
  }

  const int B = static_cast<int>(p.batch);
  const int Hkv = static_cast<int>(p.kv_heads);
  const int nqt = static_cast<int>((p.q_length + kPipeRows - 1) / kPipeRows);
  const int P = G >> 1;  // head pairs per KV head
  const int full_m = nqt >> 1;
  const int main_tiles = B * Hkv * full_m * G;

  int b = 0, kvh = 0, qt0 = 0, qt1 = 0, sub = 0;
  bool is_mpair = false;
  if (work_id < main_tiles) {
    // Descending m-pair order (flat chunks of 48 pairs first, short ramp chunks of 4 pairs last).
    constexpr int kChunkM = 48;
    constexpr int kRampChunkM = 4;
    const int ramp_m = min(full_m, 32);
    const int flat_m = full_m - ramp_m;
    const int flat_tiles = flat_m * B * Hkv * G;
    int m = 0;
    if (work_id < flat_tiles) {
      const int ctas_per_chunk = kChunkM * B * Hkv * G;
      const int cidx = work_id / ctas_per_chunk;
      const int rem = work_id % ctas_per_chunk;
      const int m_start = cidx * kChunkM;
      const int m_cnt = min(kChunkM, flat_m - m_start);
      const int b_stride = m_cnt * Hkv * G;
      b = rem / b_stride;
      const int rem_b = rem % b_stride;
      kvh = rem_b / (m_cnt * G);
      const int rem_k = rem_b % (m_cnt * G);
      const int m_off = rem_k / G;
      sub = rem_k % G;
      m = full_m - 1 - (m_start + m_off);
    } else {
      const int r_wid = work_id - flat_tiles;
      const int ctas_per_chunk = kRampChunkM * B * Hkv * G;
      const int cidx = r_wid / ctas_per_chunk;
      const int rem = r_wid % ctas_per_chunk;
      const int m_start = cidx * kRampChunkM;
      const int m_cnt = min(kRampChunkM, ramp_m - m_start);
      const int b_stride = m_cnt * Hkv * G;
      b = rem / b_stride;
      const int rem_b = rem % b_stride;
      kvh = rem_b / (m_cnt * G);
      const int rem_k = rem_b % (m_cnt * G);
      const int m_off = rem_k / G;
      sub = rem_k % G;
      m = ramp_m - 1 - (m_start + m_off);
    }
    qt0 = 2 * m;
    qt1 = 2 * m + 1;
    if (sub < P) {
      is_mpair = false;
    } else if (sub < 2 * P) {
      is_mpair = false;
      qt0 = qt1;
      sub -= P;
    } else {
      is_mpair = true;
    }
  } else {
    // Odd nqt trailing query tile qt_last = nqt - 1.
    const int t_wid = work_id - main_tiles;
    const int stride = P + 1;
    const int bk = t_wid / stride;
    sub = t_wid % stride;
    b = bk / Hkv;
    kvh = bk % Hkv;
    qt0 = nqt - 1;
    qt1 = nqt;  // dummy out-of-range tile for CTA 1 when is_mpair
    is_mpair = (sub == P);
  }

  if (!is_mpair) {
    const int hq0 = kvh * G + 2 * sub;
    ti0 = BuildPair2SingleTile(lp, b, qt0, hq0, kvh);
    ti1 = ti0;
    ti1.hq = hq0 + 1;
    return;
  }

  const int hq_odd = kvh * G + (G - 1);
  ti0 = BuildPair2SingleTile(lp, b, qt0, hq_odd, kvh);
  if (qt1 < nqt) {
    ti1 = BuildPair2SingleTile(lp, b, qt1, hq_odd, kvh);
    const bool live0 = ti0.n > 0;
    const bool live1 = ti1.n > 0;
    if (live0 && live1) {
      const int ut0 = min(ti0.t0, ti1.t0);
      const int ut1 = max(ti0.t1, ti1.t1);
      ti0.t0 = ti1.t0 = ut0;
      ti0.t1 = ti1.t1 = ut1;
      ti0.n = ti1.n = ut1 - ut0 + 1;
    } else if (live0) {
      ti1.t0 = ti0.t0;
      ti1.t1 = ti0.t1;
      ti1.n = ti0.n;
    } else if (live1) {
      ti0.t0 = ti1.t0;
      ti0.t1 = ti1.t1;
      ti0.n = ti1.n;
    } else {
      ti0.n = ti1.n = 0;
    }
    const int pmlo = max(ti0.max_lo, ti1.max_lo);
    const int pmhi = min(ti0.min_hi, ti1.min_hi);
    ti0.pair_max_lo = ti1.pair_max_lo = pmlo;
    ti0.pair_min_hi = ti1.pair_min_hi = pmhi;
  } else {
    // Dummy CTA 1: shares CTA 0's K/V schedule for cta_group::2 MMA, skips O/LSE writes.
    ti1 = ti0;
    ti1.qt = qt1;
    ti1.max_lo = INT_MAX;
    ti1.min_hi = -1;
    ti0.pair_max_lo = ti1.pair_max_lo = INT_MAX;
    ti0.pair_min_hi = ti1.pair_min_hi = -1;
  }
}

__device__ __forceinline__ const CUtensorMap* KHalfMap(const UmmaLaunchParams& lp, int64_t j0,
                                                       int* row0) {
  const Params& p = lp.params;
  if (lp.maps.packed_kv || p.prev_length == 0 || j0 >= p.prev_length) {
    *row0 = static_cast<int>((lp.maps.packed_kv || p.prev_length == 0) ? j0 : j0 - p.prev_length);
    return &lp.maps.k_half;
  }
  *row0 = static_cast<int>(j0);
  return &lp.maps.prev_k_half;
}

// Load 64 FP32 scores and reduce across the 64 columns owned by each lane.
// Keep the load and its completion wait in the same inline assembly block.
__device__ __forceinline__ void Ld64Max(uint32_t addr, float (&v)[64], float& raw_max) {
#if XATTN_UMMA_DEVICE_ASM
  asm volatile(
      "tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%64, [%65];\n\t"
      "tcgen05.wait::ld.sync.aligned;"
      : "=f"(v[0]),  "=f"(v[1]),  "=f"(v[2]),  "=f"(v[3]),
        "=f"(v[4]),  "=f"(v[5]),  "=f"(v[6]),  "=f"(v[7]),
        "=f"(v[8]),  "=f"(v[9]),  "=f"(v[10]), "=f"(v[11]),
        "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]),
        "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]),
        "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
        "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]),
        "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31]),
        "=f"(v[32]), "=f"(v[33]), "=f"(v[34]), "=f"(v[35]),
        "=f"(v[36]), "=f"(v[37]), "=f"(v[38]), "=f"(v[39]),
        "=f"(v[40]), "=f"(v[41]), "=f"(v[42]), "=f"(v[43]),
        "=f"(v[44]), "=f"(v[45]), "=f"(v[46]), "=f"(v[47]),
        "=f"(v[48]), "=f"(v[49]), "=f"(v[50]), "=f"(v[51]),
        "=f"(v[52]), "=f"(v[53]), "=f"(v[54]), "=f"(v[55]),
        "=f"(v[56]), "=f"(v[57]), "=f"(v[58]), "=f"(v[59]),
        "=f"(v[60]), "=f"(v[61]), "=f"(v[62]), "=f"(v[63]),
        "=f"(raw_max)
      : "r"(addr)
      : "memory");
#else
  (void)addr;
#pragma unroll
  for (int x = 0; x < 64; ++x) v[x] = 0.f;
  raw_max = 0.f;
#endif
}

// Load two adjacent 32-column halves and return their independent maxima.
// Both loads precede one completion wait. Compute the high address before
// either load so the input address is consumed before any output is written.
__device__ __forceinline__ void Ld32Max(uint32_t addr, float (&v)[64], float& raw_max0,
                                        float& raw_max1) {
#if XATTN_UMMA_DEVICE_ASM
  asm volatile(
      "{\n\t"
      ".reg .b32 taddr_hi;\n\t"
      "add.u32 taddr_hi, %66, 32;\n\t"
      "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
      "%64, [%66];\n\t"
      "tcgen05.ld.red.sync.aligned.32x32b.x32.max.f32 "
      "{%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
      "%65, [taddr_hi];\n\t"
      "tcgen05.wait::ld.sync.aligned;\n\t"
      "}"
      : "=f"(v[0]),  "=f"(v[1]),  "=f"(v[2]),  "=f"(v[3]),
        "=f"(v[4]),  "=f"(v[5]),  "=f"(v[6]),  "=f"(v[7]),
        "=f"(v[8]),  "=f"(v[9]),  "=f"(v[10]), "=f"(v[11]),
        "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15]),
        "=f"(v[16]), "=f"(v[17]), "=f"(v[18]), "=f"(v[19]),
        "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]),
        "=f"(v[24]), "=f"(v[25]), "=f"(v[26]), "=f"(v[27]),
        "=f"(v[28]), "=f"(v[29]), "=f"(v[30]), "=f"(v[31]),
        "=f"(v[32]), "=f"(v[33]), "=f"(v[34]), "=f"(v[35]),
        "=f"(v[36]), "=f"(v[37]), "=f"(v[38]), "=f"(v[39]),
        "=f"(v[40]), "=f"(v[41]), "=f"(v[42]), "=f"(v[43]),
        "=f"(v[44]), "=f"(v[45]), "=f"(v[46]), "=f"(v[47]),
        "=f"(v[48]), "=f"(v[49]), "=f"(v[50]), "=f"(v[51]),
        "=f"(v[52]), "=f"(v[53]), "=f"(v[54]), "=f"(v[55]),
        "=f"(v[56]), "=f"(v[57]), "=f"(v[58]), "=f"(v[59]),
        "=f"(v[60]), "=f"(v[61]), "=f"(v[62]), "=f"(v[63]),
        "=f"(raw_max0), "=f"(raw_max1)
      : "r"(addr)
      : "memory");
#else
  (void)addr;
#pragma unroll
  for (int x = 0; x < 64; ++x) v[x] = 0.f;
  raw_max0 = 0.f;
  raw_max1 = 0.f;
#endif
}

// Flags any non-finite V element OR huge finite V that could overflow FP32 PV accumulation
// or output rounding (BF16: |V| >= 2^90 [0x6c80]; FP16: |V| >= 32768 [0x7800]).
// When zero, PipeForwardPair2Kernel can run the pure 26245e7 fast path with ZERO cold CALLs.
template <class E>
__device__ __forceinline__ uint32_t VSpecialMask2(uint32_t w);
template <>
__device__ __forceinline__ uint32_t VSpecialMask2<__nv_bfloat16>(uint32_t w) {
  return ((w & 0x7fff7fffu) + 0x13801380u) & 0x80008000u;
}
template <>
__device__ __forceinline__ uint32_t VSpecialMask2<__half>(uint32_t w) {
  return ((w & 0x7fff7fffu) + 0x08000800u) & 0x80008000u;
}

// Fast on-stream pre-scan of V (and prev_v when present) into a pre-zeroed single word `v_has_nf`.
// When V is finite & bounded (all standard training/inference steps), PipeForwardPair2Kernel runs
// the exact 26245e7 fast body with zero cold CALLs; PipeForwardPair2SlowKernel exits in ~2.5 us.
template <class E>
__global__ void __launch_bounds__(256)
    ScanVHasNonFiniteKernel(const Params p, unsigned int* __restrict__ v_has_nf) {
  uint32_t nf = 0u;
  auto scan_operand = [&](const Operand& op, int64_t len) {
    if (len <= 0 || op.ptr == nullptr) return;
    const int64_t dv = p.value_dim;
    const int64_t hkv = p.kv_heads;
    const int64_t B = p.batch;
    const bool contig =
        (hkv <= 1 || op.head_stride == dv) &&
        (len <= 1 || op.row_stride == hkv * dv) &&
        (B <= 1 || op.batch_stride == len * hkv * dv);
    const int64_t total_elems = B * len * hkv * dv;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(op.ptr) & 15u) == 0u);
    if (contig && aligned16 && (total_elems & 7) == 0) {
      const uint4* __restrict__ ptr = static_cast<const uint4*>(op.ptr);
      const int64_t n4 = total_elems >> 3;
      const int64_t stride = int64_t(gridDim.x) * blockDim.x;
      int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
      for (; i + 3 * stride < n4; i += 4 * stride) {
        const uint4 a = __ldg(ptr + i);
        const uint4 b = __ldg(ptr + i + stride);
        const uint4 c = __ldg(ptr + i + 2 * stride);
        const uint4 d = __ldg(ptr + i + 3 * stride);
        nf |= VSpecialMask2<E>(a.x) | VSpecialMask2<E>(a.y) | VSpecialMask2<E>(a.z) | VSpecialMask2<E>(a.w) |
              VSpecialMask2<E>(b.x) | VSpecialMask2<E>(b.y) | VSpecialMask2<E>(b.z) | VSpecialMask2<E>(b.w) |
              VSpecialMask2<E>(c.x) | VSpecialMask2<E>(c.y) | VSpecialMask2<E>(c.z) | VSpecialMask2<E>(c.w) |
              VSpecialMask2<E>(d.x) | VSpecialMask2<E>(d.y) | VSpecialMask2<E>(d.z) | VSpecialMask2<E>(d.w);
      }
      for (; i < n4; i += stride) {
        const uint4 a = __ldg(ptr + i);
        nf |= VSpecialMask2<E>(a.x) | VSpecialMask2<E>(a.y) | VSpecialMask2<E>(a.z) | VSpecialMask2<E>(a.w);
      }
    } else {
      const auto* __restrict__ ptr = static_cast<const uint16_t*>(op.ptr);
      const int64_t n_rows = B * len * hkv;
      for (int64_t row_idx = blockIdx.x; row_idx < n_rows; row_idx += gridDim.x) {
        const int64_t b_i = row_idx / (len * hkv);
        const int64_t rem = row_idx % (len * hkv);
        const int64_t r_i = rem / hkv;
        const int64_t h_i = rem % hkv;
        const uint16_t* row_p =
            ptr + b_i * op.batch_stride + r_i * op.row_stride + h_i * op.head_stride;
        for (int64_t d = threadIdx.x; d < dv; d += blockDim.x) {
          nf |= VSpecialMask2<E>(static_cast<uint32_t>(row_p[d]));
        }
      }
    }
  };
  if (p.prev_length > 0) scan_operand(p.prev_v, p.prev_length);
  if (p.k_length > 0) scan_operand(p.v, p.k_length);
  if (__any_sync(0xffffffffu, nf != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(v_has_nf, 1u);
  }
}

__device__ __noinline__ static void Pair2ClearNegZeroTmem(uint32_t tmem_base, bool clear) {
#pragma unroll 1
  for (int x = 0; x < 64; ++x) {
    const uint32_t bits = __float_as_uint(Ld1(tmem_base + static_cast<uint32_t>(x)));
    const uint32_t fixed = (clear && bits == 0x80000000u) ? 0u : bits;
    St1(tmem_base + static_cast<uint32_t>(x), __uint_as_float(fixed));
  }
  TmemWaitSt();
}

template <class E>
__device__ __noinline__ static void Pair2MmaRank0ScanV(
    unsigned char* sv_stage, int st, int lane, uint32_t peer_scan_st, uint32_t peer_scan_req,
    uint32_t peer_sm_nf, uint32_t peer_nf_bar0, uint32_t bar_scan_done, uint32_t scan_ph,
    const uint64_t* peer_nf_mask, uint64_t* sm_nf_mask, uint32_t bar_nf_st) {
  if (lane == 0) {
    StCluster(peer_scan_st, static_cast<uint32_t>(st));
    ArriveClusterRelease(peer_scan_req);
  }
  __syncwarp();
  const ulonglong2 nfm0 = WarpScanSanitizeVOut<E, Pair2Plan::kKeys, 1>(sv_stage, lane);
  WaitC(bar_scan_done, scan_ph);
  if (lane == 0) {
    const uint64_t nfm_combined = nfm0.x | *peer_nf_mask;
    sm_nf_mask[st] = nfm_combined;
    StCluster(peer_sm_nf + 8u * static_cast<uint32_t>(st),
              static_cast<uint32_t>(nfm_combined & 0xffffffffull));
    StCluster(peer_sm_nf + 8u * static_cast<uint32_t>(st) + 4u,
              static_cast<uint32_t>(nfm_combined >> 32));
  }
  __syncwarp();
  Arrive(bar_nf_st);
  if (lane == 0) {
    ArriveClusterRelease(peer_nf_bar0 + 8u * static_cast<uint32_t>(st));
  }
  __syncwarp();
}

template <class E, int kOCols>
__device__ __noinline__ static void Pair2FixupNonFiniteV(
    const Params& p, int b, int kvh, int kb, uint32_t lane_base, uint32_t tbase,
    uint32_t p_col, uint32_t o_col, uint64_t hit) {
  const uint32_t hit_lo_u = __reduce_or_sync(0xffffffffu, static_cast<uint32_t>(hit));
  const uint32_t hit_hi_u = __reduce_or_sync(0xffffffffu, static_cast<uint32_t>(hit >> 32));
  uint64_t m_all = (static_cast<uint64_t>(hit_hi_u) << 32) | hit_lo_u;
  while (m_all != 0ull) {
    const int k = __ffsll(static_cast<long long>(m_all)) - 1;
    m_all &= m_all - 1ull;
    const uint32_t pw = __float_as_uint(Ld1(lane_base | (tbase + p_col + static_cast<uint32_t>(k >> 1))));
    const bool mine = ((hit >> k) & 1ull) != 0ull;
    const float pval = mine
        ? UnpackBits16<E>(static_cast<uint16_t>((k & 1) ? (pw >> 16) : (pw & 0xffffu)))
        : 0.f;
    const E* const vrow = mine ? OrigVRowPtr<E>(p, b, kvh, kb + k) : nullptr;
#pragma unroll 1
    for (int col = 0; col < kOCols; ++col) {
      float acc = Ld1(lane_base | (tbase + o_col + static_cast<uint32_t>(col)));
      if (vrow != nullptr && col < p.value_dim) {
        const float vv = ElemToFloat<E>(vrow[col]);
        if (!isfinite(vv)) acc = fmaf(pval, vv, acc);
      }
      St1(lane_base | (tbase + o_col + static_cast<uint32_t>(col)), acc);
    }
  }
  TmemWaitSt();
  TmemFenceBeforeSync();
}

// Cold slow-path entry kernel launched right after PipeForwardPair2Kernel on the same stream
// (zero host sync, 100% CUDA-Graph safe). Exits in ~2.5 us before MbarInit/ClusterSync/TmemAlloc2
// when V is finite & bounded and |scale_log2| < 2^16; handles 100% of non-finite V, huge V
// overflow recovery, and extreme scale_log2 when use_slow is true.
template <class E, int kLdRedMode>
__global__ void __launch_bounds__(32 * 6, 2)
    PipeForwardPair2SlowKernel(const __grid_constant__ UmmaLaunchParams lp, const float rescale_thr,
                               const int total_tiles) {
  static_assert(kLdRedMode >= 0 && kLdRedMode <= 2, "Invalid Pair2 load-reduction mode");
  using Pl = Pair2Plan;
  constexpr int kCols = 64;
  constexpr int kOCols = 128;
  const Params& p = lp.params;
  const bool use_slow =
      ((lp.maps.v_has_nf != nullptr) ? (__ldg(lp.maps.v_has_nf) != 0u) : true) ||
      ((lp.maps.fwd_overflow_flag != nullptr) ? (__ldg(lp.maps.fwd_overflow_flag) != 0u) : false) ||
      !isfinite(p.scale_log2) || fabsf(p.scale_log2) >= 65536.f;
  if (__builtin_expect(!use_slow, 1)) return;

  extern __shared__ __align__(1024) unsigned char smem[];
  unsigned char* const sq = smem + Pl::kQOff;
  unsigned char* const sk = smem + Pl::kKOff;
  unsigned char* const sv = smem + Pl::kVOff;
  const uint32_t bar0 = SmemAddr(smem + Pl::kBarOff);
  uint32_t* const tmem_slot = reinterpret_cast<uint32_t*>(smem + Pl::kSlotOff);
  PersistTileInfo* const tile_ring = reinterpret_cast<PersistTileInfo*>(smem + Pl::kTileRingOff);
  uint64_t* const sm_nf_mask = reinterpret_cast<uint64_t*>(smem + Pl::kNfOff);
  uint64_t* const peer_nf_mask = reinterpret_cast<uint64_t*>(smem + Pl::kPeerNfOff);
  int32_t* const scan_st_slot = reinterpret_cast<int32_t*>(smem + Pl::kScanStOff);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t rank = ClusterRank() & 1u;
  auto bar = [&](int idx) -> uint32_t { return bar0 + 8u * static_cast<uint32_t>(idx); };
  auto lbar = [&](int idx) -> uint32_t { return Mapa(bar(idx), 0u); };

  if (warp == Pl::kMmaWarp && lane == 0) {
    if ((SmemAddr(smem) & 1023u) != 0u) __trap();
    for (int x = 0; x < Pl::kBarCount; ++x) {
      int cnt = 1;
      if (x == Pl::kBarP || x == Pl::kBarSC) {
        cnt = 2 * Pl::kSmWarps;
      } else if (x == Pl::kBarOStoreDone) {
        cnt = Pl::kSmThreads;
      } else if (x >= Pl::kBarVFull && x < Pl::kBarVFull + Pl::kVS) {
        cnt = (rank == 0) ? 2 : 1;
      } else if (x >= Pl::kBarNf && x < Pl::kBarNf + Pl::kVS) {
        cnt = (rank == 0) ? 32 : 33;
      }
      MbarInit(bar(x), cnt);
    }
    MbarInitFence();
  }
  __syncthreads();
  ClusterSync();
  if (warp == Pl::kMmaWarp) {
    TmemAlloc2(Pl::kAllocCols, tmem_slot);
    TmemRelinquish2();
  }
  TmemFenceBeforeSync();
  __syncthreads();
  ClusterSync();
  TmemFenceAfterSync();
  const uint32_t tbase = *tmem_slot & 0x1FFu;

  if (warp == Pl::kProducerWarp) {
    if (lane == 0) {
      RingPos<Pl::kKS> k_pos;
      RingPos<Pl::kVS> v_pos;
      int k_step = 0;
      int v_step = 0;
      int tiles_run = 0;
      unsigned int* const cnt_ptr =
          (lp.maps.fwd_slow_counter != nullptr) ? lp.maps.fwd_slow_counter : lp.maps.fwd_counter;
      for (int tile_t = 0;; ++tile_t) {
        const int slot = tile_t & 3;
        PersistTileInfo ti;
        if (rank == 0) {
          PersistTileInfo ti1;
          const int wid = static_cast<int>(atomicAdd(cnt_ptr, 1u));
          if (wid >= total_tiles) {
            ti = PersistTileInfo{};
            ti.valid = 0;
            ti1 = ti;
          } else {
            DecodePair2WorkBoth(lp, wid, ti, ti1);
          }
          tile_ring[slot] = ti;
          const uint32_t* const w = reinterpret_cast<const uint32_t*>(&ti1);
          const uint32_t peer_ring = Mapa(SmemAddr(&tile_ring[slot]), 1u);
#pragma unroll
          for (int x = 0; x < static_cast<int>(sizeof(PersistTileInfo) / 4); ++x) {
            StCluster(peer_ring + 4u * x, w[x]);
          }
          Arrive(bar(Pl::kBarTile + slot));
          ArriveClusterRelease(Mapa(bar(Pl::kBarTile + slot), 1u));
        } else {
          WaitC(bar(Pl::kBarTile + slot), static_cast<uint32_t>((tile_t >> 2) & 1));
          ti = tile_ring[slot];
        }
        if (ti.valid == 0) break;
        ++tiles_run;
        const int hq = ti.hq;

        if (ti.n <= 0 && tile_t > 0) {
          WaitC(bar(Pl::kBarOStoreDone), static_cast<uint32_t>((tile_t - 1) & 1));
        }
        if (tile_t > 0) WaitC(bar(Pl::kBarQEmpty), static_cast<uint32_t>((tile_t - 1) & 1));
        if (rank == 0) MbarArriveExpectTx(bar(Pl::kBarQ), 2 * Pl::kQBytes);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int r = 0; r < kPipeRows; r += kTmaRows) {
            TmaLoad4D2(sq + s * Pl::kQSlabBytes + r * 128, &lp.maps.q, lbar(Pl::kBarQ), s * 64, hq,
                       ti.qt * kPipeRows + r, ti.b);
          }
        }

        auto load_k = [&](int j) {
          if (k_step >= Pl::kKS) WaitC(bar(Pl::kBarKEmpty + k_pos.st), k_pos.ph ^ 1u);
          int row0;
          const CUtensorMap* const kmap =
              KHalfMap(lp, static_cast<int64_t>(ti.t1 - j) * Pl::kKeys, &row0);
          unsigned char* const dst = sk + k_pos.st * Pl::kKStageBytes;
          if (rank == 0) {
            MbarArriveExpectTx(bar(Pl::kBarKFull + k_pos.st), 2 * Pl::kKStageBytes);
          }
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            TmaLoad4D2(dst + s * Pl::kKSlabBytes, kmap, lbar(Pl::kBarKFull + k_pos.st), s * 64,
                       ti.kvh, row0 + Pl::kKHalfRows * static_cast<int>(rank), ti.b);
          }
          k_pos.Next();
          ++k_step;
        };
        auto load_v = [&](int j) {
          if (v_step >= Pl::kVS) WaitC(bar(Pl::kBarVEmpty + v_pos.st), v_pos.ph ^ 1u);
          const CUtensorMap* kmap;
          const CUtensorMap* vmap;
          int row0;
          ResolveKeyMap(lp, static_cast<int64_t>(ti.t1 - j) * Pl::kKeys, &kmap, &vmap, &row0);
          unsigned char* const dst = sv + v_pos.st * Pl::kVStageBytes;
          if (rank == 0) {
            MbarArriveExpectTx(bar(Pl::kBarVFull + v_pos.st), 2 * Pl::kVStageBytes);
          } else if (tile_t > 0 && j == 0) {
            ArriveClusterRelease(lbar(Pl::kBarVFull + v_pos.st));
          } else {
            ArriveCluster(lbar(Pl::kBarVFull + v_pos.st));
          }
          TmaLoad4D2(dst, vmap, lbar(Pl::kBarVFull + v_pos.st), 64 * static_cast<int>(rank), ti.kvh,
                     row0, ti.b);
          v_pos.Next();
          ++v_step;
        };

        int jk = 0;
        for (; jk < ti.n && jk < Pl::kKS - 1; ++jk) load_k(jk);
        if (ti.n > 0 && tile_t > 0) {
          WaitC(bar(Pl::kBarOStoreDone), static_cast<uint32_t>((tile_t - 1) & 1));
        }
        for (int j = 0; j < ti.n; ++j) {
          if (jk < ti.n) {
            load_k(jk);
            ++jk;
          }
          load_v(j);
        }
      }
      if (tiles_run > 0) {
        WaitC(bar(Pl::kBarQEmpty), static_cast<uint32_t>((tiles_run - 1) & 1));
      }
      const int k_rem = k_step < Pl::kKS ? k_step : Pl::kKS;
      for (int rem = 0; rem < k_rem; ++rem) {
        const int s_idx = k_step - k_rem + rem;
        WaitC(bar(Pl::kBarKEmpty + (s_idx % Pl::kKS)),
              static_cast<uint32_t>((s_idx / Pl::kKS) & 1));
      }
      const int v_rem = v_step < Pl::kVS ? v_step : Pl::kVS;
      for (int rem = 0; rem < v_rem; ++rem) {
        const int s_idx = v_step - v_rem + rem;
        WaitC(bar(Pl::kBarVEmpty + (s_idx % Pl::kVS)),
              static_cast<uint32_t>((s_idx / Pl::kVS) & 1));
      }
    }
    __syncwarp();
  } else if (warp == Pl::kMmaWarp) {
    if (rank == 0) {
      const int fmt = ElemTraits<E>::kFormat;
      const uint32_t s_idesc = MakeInstrDesc(fmt, 2 * kPipeRows, Pl::kKeys, 0, 0);
      const uint32_t pv_idesc = MakeInstrDesc(fmt, 2 * kPipeRows, kOCols, 0, 1);
      const uint64_t q_desc = MakeSmemDesc(SmemAddr(sq)).value;
      const uint64_t k_desc0 = MakeSmemDesc(SmemAddr(sk)).value;
      const uint64_t v_desc0 =
          MakeSmemDesc(SmemAddr(sv), static_cast<uint32_t>(Pl::kKeys * 8), 64u).value;
      RingPos<Pl::kKS> s_k;
      RingPos<Pl::kVS> p_v;
      uint32_t p_ph = 0;
      uint32_t scan_ph = 0;
      int s_step = 0;
      const uint32_t peer_scan_st = Mapa(SmemAddr(scan_st_slot), 1u);
      const uint32_t peer_scan_req = Mapa(bar(Pl::kBarVScanReq), 1u);
      const uint32_t peer_sm_nf = Mapa(SmemAddr(sm_nf_mask), 1u);
      const uint32_t peer_nf_bar0 = Mapa(bar(Pl::kBarNf), 1u);

      auto issue_s = [&](bool is_last_s) {
        const int st = s_k.st;
        WaitC(bar(Pl::kBarKFull + st), s_k.ph);
        if (s_step >= 1) WaitC(bar(Pl::kBarSC), static_cast<uint32_t>((s_step - 1) & 1));
        TmemFenceAfterSync();
        __syncwarp();
        const uint64_t kd = k_desc0 + static_cast<uint64_t>(st * (Pl::kKStageBytes >> 4));
        if (ElectOne()) {
#pragma unroll
          for (int kk = 0; kk < 8; ++kk) {
            const int slab = kk >> 2, within = kk & 3;
            const uint64_t bd =
                kd + static_cast<uint64_t>((slab * Pl::kKSlabBytes + within * 32) >> 4);
            if (kk < Pl::kQhSteps) {
              MmaTs2(tbase + Pl::kSCol, tbase + Pl::kQhCol + 8u * static_cast<uint32_t>(kk), bd,
                     s_idesc, kk == 0 ? 0u : 1u);
            } else {
              const uint64_t ad =
                  q_desc + static_cast<uint64_t>((slab * Pl::kQSlabBytes + within * 32) >> 4);
              MmaSs2(tbase + Pl::kSCol, ad, bd, s_idesc, 1u);
            }
          }
          Commit2(bar(Pl::kBarKEmpty + st));
          Commit2(bar(Pl::kBarS));
          if (is_last_s) Commit2(bar(Pl::kBarQEmpty));
        }
        __syncwarp();
        s_k.Next();
        ++s_step;
      };
      auto issue_pv = [&](int j_tile, bool pair_full) {
        const int st = p_v.st;
        if (!pair_full) {
          WaitC(bar(Pl::kBarVFull + st), p_v.ph);
          Pair2MmaRank0ScanV<E>(sv + st * Pl::kVStageBytes, st, lane, peer_scan_st, peer_scan_req,
                                peer_sm_nf, peer_nf_bar0, bar(Pl::kBarVScanDone), scan_ph,
                                peer_nf_mask, sm_nf_mask, bar(Pl::kBarNf + st));
          scan_ph ^= 1u;
          WaitC(bar(Pl::kBarP), p_ph);
        } else {
          WaitC(bar(Pl::kBarP), p_ph);
          WaitC(bar(Pl::kBarVFull + st), p_v.ph);
        }
        TmemFenceAfterSync();
        __syncwarp();
        const uint64_t vd = v_desc0 + static_cast<uint64_t>(st * (Pl::kVStageBytes >> 4));
        if (ElectOne()) {
#pragma unroll
          for (int kk = 0; kk < Pl::kKeys / 16; ++kk) {
            MmaTs2(tbase + Pl::kOCol, PCol<4, kCols>(tbase + Pl::kPCol, kk),
                   vd + static_cast<uint64_t>((kk * 16 * 128) >> 4), pv_idesc,
                   (j_tile == 0 && kk == 0) ? 0u : 1u);
          }
          Commit2(bar(Pl::kBarVEmpty + st));
          Commit2(bar(Pl::kBarPv));
        }
        __syncwarp();
        p_v.Next();
        p_ph ^= 1u;
      };

      for (int tile_t = 0;; ++tile_t) {
        const int slot = tile_t & 3;
        WaitC(bar(Pl::kBarTile + slot), static_cast<uint32_t>((tile_t >> 2) & 1));
        const PersistTileInfo ti = tile_ring[slot];
        if (ti.valid == 0) break;
        const int n = ti.n;
        WaitC(bar(Pl::kBarQ), static_cast<uint32_t>(tile_t & 1));
        if (n <= 0) {
          if (lane == 0) {
            Arrive(bar(Pl::kBarQEmpty));
            ArriveCluster(Mapa(bar(Pl::kBarQEmpty), 1u));
            Arrive(bar(Pl::kBarPv));
            ArriveCluster(Mapa(bar(Pl::kBarPv), 1u));
          }
          __syncwarp();
          continue;
        }
        TmemFenceAfterSync();
        __syncwarp();
        if (ElectOne()) {
#pragma unroll
          for (int i = 0; i < Pl::kQhSteps; ++i) {
            CopyQ2(tbase + Pl::kQhCol + 8u * static_cast<uint32_t>(i),
                   q_desc + static_cast<uint64_t>((i * 32) >> 4));
          }
        }
        __syncwarp();
        issue_s(n == 1);
        for (int j = 0; j < n; ++j) {
          if (j + 1 < n) issue_s(j + 1 == n - 1);
          const int kb = (ti.t1 - j) * Pl::kKeys;
          const bool pair_full = (kb >= ti.pair_max_lo && kb + Pl::kKeys - 1 <= ti.pair_min_hi);
          issue_pv(j, pair_full);
        }
      }
      if (lane == 0) {
        StCluster(peer_scan_st, static_cast<uint32_t>(-1));
        ArriveClusterRelease(peer_scan_req);
      }
      __syncwarp();
    } else {
      uint32_t scan_ph = 0u;
      const uint32_t lead_peer_nf = Mapa(SmemAddr(peer_nf_mask), 0u);
      const uint32_t lead_done_bar = lbar(Pl::kBarVScanDone);
      for (;;) {
        WaitC(bar(Pl::kBarVScanReq), scan_ph);
        scan_ph ^= 1u;
        int st = 0;
        if (lane == 0) st = *scan_st_slot;
        st = __shfl_sync(0xffffffffu, st, 0);
        if (st < 0) break;
        const ulonglong2 nfm1 =
            WarpScanSanitizeVOut<E, Pl::kKeys, 1>(sv + st * Pl::kVStageBytes, lane);
        Arrive(bar(Pl::kBarNf + st));
        if (lane == 0) {
          StCluster(lead_peer_nf, static_cast<uint32_t>(nfm1.x & 0xffffffffull));
          StCluster(lead_peer_nf + 4u, static_cast<uint32_t>(nfm1.x >> 32));
          ArriveClusterRelease(lead_done_bar);
        }
        __syncwarp();
      }
    }
  } else {
    const int g = warp;
    const int row = 32 * g + lane;
    const uint32_t lane_base = static_cast<uint32_t>(32 * g) << 16;
    const float sl2 = p.scale_log2;
    const float2 sl2x2 = make_float2(sl2, sl2);
    const bool vec_v = (p.value_dim == kOCols);
    const uint32_t scol = tbase + Pl::kSCol;
    const uint32_t lead_sc = lbar(Pl::kBarSC);
    const uint32_t lead_p = lbar(Pl::kBarP);
    auto warp_arrive = [&](uint32_t cluster_bar) {
      TmemFenceBeforeSync();
      __syncwarp();
      if (lane == 0) ArriveCluster(cluster_bar);
    };

    uint32_t s_ph = 0;
    uint32_t pv_ph = 0;
    uint32_t nf_ph_mask = 0u;
    RingPos<Pl::kVS> nf_v;
    bool have_prev = false;
    bool prev_partial = false;
    auto warp_arrive_p = [&]() {
      TmemFenceBeforeSync();
      __syncwarp();
      if (lane == 0) {
        if (rank == 1u && prev_partial) {
          ArriveClusterRelease(lead_p);
        } else {
          ArriveCluster(lead_p);
        }
      }
      prev_partial = false;
    };

    for (int tile_t = 0;; ++tile_t) {
      const int slot = tile_t & 3;
      WaitC(bar(Pl::kBarTile + slot), static_cast<uint32_t>((tile_t >> 2) & 1));
      const PersistTileInfo ti = tile_ring[slot];
      if (ti.valid == 0) break;
      const int hq = ti.hq;

      const int64_t i = static_cast<int64_t>(ti.qt) * kPipeRows + row;
      const bool row_in_range = i < p.q_length;
      const detail::Bounds bd = detail::RowBounds(p, ti.b, i);
      const bool live = row_in_range && bd.lo <= bd.hi;

      float m_used = -INFINITY;
      float lsum = 0.f;
      auto wait_prev_pv = [&]() {
        if (have_prev) {
          WaitC(bar(Pl::kBarPv), pv_ph);
          pv_ph ^= 1u;
          have_prev = false;
          TmemFenceAfterSync();
        }
      };

      for (int j = 0; j < ti.n; ++j) {
        const int v_st = nf_v.st;
        nf_v.Next();
        const int kb = (ti.t1 - j) * Pl::kKeys;
        const bool pair_full = (kb >= ti.pair_max_lo && kb + Pl::kKeys - 1 <= ti.pair_min_hi);
        WaitC(bar(Pl::kBarS), s_ph);
        s_ph ^= 1u;
        TmemFenceAfterSync();

        bool use_full = (kb >= ti.max_lo && kb + Pl::kKeys - 1 <= ti.min_hi);
        int lo_c = 0, hi_c = 63;
        if (!use_full) {
          lo_c = live ? bd.lo - kb : 1;
          hi_c = live ? bd.hi - kb : 0;
          if (__all_sync(0xffffffffu, !live || lo_c > 63 || hi_c < 0)) {
            uint32_t pk[32];
#pragma unroll
            for (int k = 0; k < 32; ++k) pk[k] = 0u;
            warp_arrive(lead_sc);
            wait_prev_pv();
            TmemStore32(lane_base | (tbase + Pl::kPCol), pk);
            TmemWaitSt();
            warp_arrive_p();
            if (!pair_full) {
              WaitC(bar(Pl::kBarNf + v_st), (nf_ph_mask >> v_st) & 1u);
              nf_ph_mask ^= (1u << v_st);
              prev_partial = true;
            }
            have_prev = true;
            continue;
          }
          use_full = __all_sync(0xffffffffu, live && lo_c <= 0 && hi_c >= 63);
        }

        float s[kCols];
        if constexpr (kLdRedMode == 0) {
          Ld64(lane_base | scol, s);
          warp_arrive(lead_sc);
        }

        uint32_t vis[2] = {0xffffffffu, 0xffffffffu};
        float tmax = -INFINITY;
        if (use_full) {
          if constexpr (kLdRedMode == 0) {
            float e0 = fmaxf(fmaxf(s[0], s[1]), s[2]);
            float e1 = fmaxf(fmaxf(s[3], s[4]), s[5]);
            float e2 = fmaxf(fmaxf(s[6], s[7]), s[8]);
            float e3 = fmaxf(fmaxf(s[9], s[10]), s[11]);
#pragma unroll
            for (int c = 12; c < 60; c += 12) {
              e0 = fmaxf(e0, fmaxf(fmaxf(s[c + 0], s[c + 1]), s[c + 2]));
              e1 = fmaxf(e1, fmaxf(fmaxf(s[c + 3], s[c + 4]), s[c + 5]));
              e2 = fmaxf(e2, fmaxf(fmaxf(s[c + 6], s[c + 7]), s[c + 8]));
              e3 = fmaxf(e3, fmaxf(fmaxf(s[c + 9], s[c + 10]), s[c + 11]));
            }
            e0 = fmaxf(e0, fmaxf(s[60], s[61]));
            e1 = fmaxf(e1, fmaxf(s[62], s[63]));
            tmax = fmaxf(fmaxf(e0, e1), fmaxf(e2, e3)) * sl2;
          } else if constexpr (kLdRedMode == 1) {
            float raw_max;
            Ld64Max(lane_base | scol, s, raw_max);
            warp_arrive(lead_sc);
            tmax = raw_max * sl2;
          } else {
            float raw_max0;
            float raw_max1;
            Ld32Max(lane_base | scol, s, raw_max0, raw_max1);
            warp_arrive(lead_sc);
            tmax = fmaxf(raw_max0, raw_max1) * sl2;
          }
        } else {
          if constexpr (kLdRedMode != 0) {
            Ld64(lane_base | scol, s);
            warp_arrive(lead_sc);
          }
#pragma unroll
          for (int w = 0; w < 2; ++w) {
            const int lo = min(max(lo_c - 32 * w, 0), 32);
            const int hi = min(max(hi_c - 32 * w, -1), 31);
            vis[w] = lo > hi ? 0u : ((0xffffffffu >> (31 - hi)) & (0xffffffffu << lo));
          }
#pragma unroll
          for (int c = 0; c < kCols; c += 2) {
            const float2 x = Fmul2(make_float2(s[c], s[c + 1]), sl2x2);
            s[c] = (vis[c / 32] & (1u << (c % 32))) ? x.x : -INFINITY;
            s[c + 1] = (vis[c / 32] & (1u << ((c + 1) % 32))) ? x.y : -INFINITY;
            tmax = fmaxf(tmax, fmaxf(s[c], s[c + 1]));
          }
        }

        const bool vis_tile = tmax > -INFINITY;
        const bool first = vis_tile && m_used == -INFINITY;
        const bool need = vis_tile && !first && tmax > m_used + rescale_thr;
        const bool any_need = __any_sync(0xffffffffu, need);
        float alpha = 1.f;
        if (any_need) {
          const float a = Ex2(m_used - tmax);
          alpha = need ? a : 1.f;
        }
        m_used = (first || need) ? tmax : m_used;
        const float mneg = vis_tile ? -m_used : 0.f;
        const float2 mx2 = make_float2(mneg, mneg);

        uint32_t pk[32];
        float2 acc0 = make_float2(0.f, 0.f), acc1 = make_float2(0.f, 0.f);
        if (use_full) {
#pragma unroll
          for (int c = 0; c < kCols; c += 4) {
            const float2 y01 = Ffma2(make_float2(s[c + 0], s[c + 1]), sl2x2, mx2);
            const float2 y23 = Ffma2(make_float2(s[c + 2], s[c + 3]), sl2x2, mx2);
            const float2 e01 = make_float2(Ex2(y01.x), Ex2(y01.y));
            const float2 e23 = make_float2(Ex2(y23.x), Ex2(y23.y));
            acc0 = Fadd2(acc0, e01);
            acc1 = Fadd2(acc1, e23);
            pk[c / 2] = PackOf<E>::Pack2(e01.x, e01.y);
            pk[c / 2 + 1] = PackOf<E>::Pack2(e23.x, e23.y);
          }
        } else {
#pragma unroll
          for (int c = 0; c < kCols; c += 4) {
            const float2 y01 = Fadd2(make_float2(s[c + 0], s[c + 1]), mx2);
            const float2 y23 = Fadd2(make_float2(s[c + 2], s[c + 3]), mx2);
            const float2 e01 = make_float2(Ex2(y01.x), Ex2(y01.y));
            const float2 e23 = make_float2(Ex2(y23.x), Ex2(y23.y));
            acc0 = Fadd2(acc0, e01);
            acc1 = Fadd2(acc1, e23);
            pk[c / 2] = PackOf<E>::Pack2(e01.x, e01.y);
            pk[c / 2 + 1] = PackOf<E>::Pack2(e23.x, e23.y);
          }
        }
        lsum = lsum * alpha + ((acc0.x + acc0.y) + (acc1.x + acc1.y));
        wait_prev_pv();
        TmemStore32(lane_base | (tbase + Pl::kPCol), pk);

        if (any_need) {
          const float a = need ? alpha : 1.f;
          const bool clear = need && alpha == 0.f;
          const bool any_clear = __any_sync(0xffffffffu, clear);
          const float2 a2 = make_float2(a, a);
#pragma unroll 1
          for (int c = 0; c < kOCols; c += 64) {
            float o[64];
            Ld64(lane_base | (tbase + Pl::kOCol + c), o);
            uint32_t w0[32], w1[32];
#pragma unroll
            for (int x = 0; x < 16; ++x) {
              const float2 p0 = Fmul2(make_float2(o[2 * x], o[2 * x + 1]), a2);
              const float2 p1 = Fmul2(make_float2(o[32 + 2 * x], o[32 + 2 * x + 1]), a2);
              w0[2 * x] = __float_as_uint(p0.x);
              w0[2 * x + 1] = __float_as_uint(p0.y);
              w1[2 * x] = __float_as_uint(p1.x);
              w1[2 * x + 1] = __float_as_uint(p1.y);
            }
            TmemStore32(lane_base | (tbase + Pl::kOCol + c), w0);
            TmemStore32(lane_base | (tbase + Pl::kOCol + c + 32), w1);
            if (__builtin_expect(any_clear, 0)) {
              TmemWaitSt();
              Pair2ClearNegZeroTmem(lane_base | (tbase + Pl::kOCol + c), clear);
            }
          }
        }
        TmemWaitSt();
        warp_arrive_p();
        have_prev = true;
        if (!pair_full) {
          WaitC(bar(Pl::kBarNf + v_st), (nf_ph_mask >> v_st) & 1u);
          nf_ph_mask ^= (1u << v_st);
          uint32_t nf_lo = 0u, nf_hi = 0u;
          if (lane == 0) {
            const uint64_t v = sm_nf_mask[v_st];
            nf_lo = static_cast<uint32_t>(v & 0xffffffffull);
            nf_hi = static_cast<uint32_t>(v >> 32);
          }
          nf_lo = __shfl_sync(0xffffffffu, nf_lo, 0);
          nf_hi = __shfl_sync(0xffffffffu, nf_hi, 0);
          const uint64_t nfm =
              (static_cast<uint64_t>(nf_hi) << 32) | static_cast<uint64_t>(nf_lo);
          if (__builtin_expect(nfm != 0ull, 0)) {
            const uint64_t row_vis =
                (static_cast<uint64_t>(vis[1]) << 32) | static_cast<uint64_t>(vis[0]);
            const uint64_t hit = row_vis & nfm;
            if (__any_sync(0xffffffffu, hit != 0ull)) {
              wait_prev_pv();
              Pair2FixupNonFiniteV<E, kOCols>(p, ti.b, ti.kvh, kb, lane_base, tbase,
                                              Pl::kPCol, Pl::kOCol, hit);
            }
          }
          prev_partial = true;
        }
      }

      const bool nan_row = live && (isnan(lsum) || isnan(m_used));
      const float inv = nan_row ? __int_as_float(0x7fc00000) : (lsum > 0.f ? 1.f / lsum : 0.f);
      const int warp_full_lo = WarpMax(live ? bd.lo : 0x7fffffff);
      const int warp_full_hi = WarpMin(live ? bd.hi : -1);
      const bool tile_in_range = static_cast<int64_t>(ti.qt) * kPipeRows < p.q_length;
      if (ti.n == 0) have_prev = true;
      wait_prev_pv();
      E* const stage = reinterpret_cast<E*>(sv);
      constexpr int kSlabElems = kPipeRows * 64;
#pragma unroll 1
      for (int s = 0; s < 2; ++s) {
        float o[64];
        Ld64(lane_base | (tbase + Pl::kOCol + s * 64), o);
        bool need_fix = false;
        if (row_in_range) {
          E* const slabrow = stage + s * kSlabElems + row * 64;
          uint4* const chunks = reinterpret_cast<uint4*>(slabrow);
          const int swz = row & 7;
          if (!live) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int k = 0; k < 8; ++k) chunks[k ^ swz] = z;
          } else {
            const uint32_t max_e_bits = UmmaElemMaxFiniteBits<E>();
            const float2 inv2 = make_float2(inv, inv);
            uint32_t max_abits = 0u;
            if (vec_v) {
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                union {
                  uint4 u4[4];
                  uint32_t w[16];
                } pkk;
                const int base_x = half * 32;
#pragma unroll
                for (int x = 0; x < 16; ++x) {
                  const float2 m2 = Fmul2(make_float2(o[base_x + 2 * x], o[base_x + 2 * x + 1]), inv2);
                  max_abits = max(max_abits, __float_as_uint(m2.x) & 0x7fffffffu);
                  max_abits = max(max_abits, __float_as_uint(m2.y) & 0x7fffffffu);
                  pkk.w[x] = PackOf<E>::Pack2(m2.x, m2.y);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) chunks[(half * 4 + k) ^ swz] = pkk.u4[k];
              }
            } else {
#pragma unroll
              for (int x = 0; x < 64; ++x) {
                const int ccx = s * 64 + x;
                if (ccx >= p.value_dim) break;
                const float val = o[x] * inv;
                max_abits = max(max_abits, __float_as_uint(val) & 0x7fffffffu);
                slabrow[(((x >> 3) ^ swz) << 3) | (x & 7)] = PackOf<E>::From(val);
              }
            }
            need_fix = !nan_row && lsum > 0.f && isfinite(lsum) && (max_abits > max_e_bits);
          }
        }
        if (__builtin_expect(__any_sync(0xffffffffu, need_fix), 0)) {
          E* const slabrow = stage + s * kSlabElems + row * 64;
          UmmaFixOverflowedSmemSlab<E, Pl::kKeys, true>(
              need_fix, slabrow, row & 7, lane_base | (tbase + Pl::kOCol + s * 64), inv,
              p, ti.b, hq, ti.kvh, i, s * 64, bd.lo, bd.hi, ti.max_lo, ti.min_hi,
              warp_full_lo, warp_full_hi, rescale_thr);
        }
        FenceProxyAsyncShared();
        NamedSync(kSmBarrierId, Pl::kSmThreads);
        if (row == 0 && tile_in_range) {
          const uint32_t sbase = SmemAddr(stage);
#pragma unroll
          for (int r = 0; r < kPipeRows; r += kTmaRows) {
            TmaStoreAtom(&lp.maps.y, sbase + static_cast<uint32_t>((s * kPipeRows + r) * 128),
                         s * 64, hq, ti.qt * kPipeRows + r, ti.b);
          }
          TmaStoreCommit();
        }
      }
      if (row_in_range && p.lse != nullptr) {
        p.lse[(int64_t(ti.b) * p.query_heads + hq) * p.q_length + i] =
            nan_row ? __int_as_float(0x7fc00000)
                    : ((live && lsum > 0.f) ? (0.6931471805599453f * m_used + __logf(lsum))
                                            : -INFINITY);
      }
      if (row == 0 && tile_in_range) {
        TmaStoreWaitRead();
      }
      NamedSync(kSmBarrierId, Pl::kSmThreads);
      Arrive(bar(Pl::kBarOStoreDone));
    }
  }
  TmemFenceBeforeSync();
  __syncthreads();
  ClusterSync();
  TmemFenceAfterSync();
  if (warp == Pl::kMmaWarp) TmemDealloc2(tbase, Pl::kAllocCols);
  __syncthreads();
  ClusterSync();
}

template <class E, int kLdRedMode>
__global__ void __launch_bounds__(32 * 6, 2)
    PipeForwardPair2Kernel(const __grid_constant__ UmmaLaunchParams lp, const float rescale_thr,
                           const int total_tiles) {
  static_assert(kLdRedMode >= 0 && kLdRedMode <= 2, "Invalid Pair2 load-reduction mode");
  using Pl = Pair2Plan;
  constexpr int kCols = 64;
  constexpr int kOCols = 128;
  const Params& p = lp.params;
  const bool use_slow =
      ((lp.maps.v_has_nf != nullptr) ? (__ldg(lp.maps.v_has_nf) != 0u) : true) ||
      !isfinite(p.scale_log2) || fabsf(p.scale_log2) >= 65536.f;
  if (__builtin_expect(use_slow, 0)) return;

  extern __shared__ __align__(1024) unsigned char smem[];

  unsigned char* const sq = smem + Pl::kQOff;
  unsigned char* const sk = smem + Pl::kKOff;
  unsigned char* const sv = smem + Pl::kVOff;
  const uint32_t bar0 = SmemAddr(smem + Pl::kBarOff);
  uint32_t* const tmem_slot = reinterpret_cast<uint32_t*>(smem + Pl::kSlotOff);
  PersistTileInfo* const tile_ring = reinterpret_cast<PersistTileInfo*>(smem + Pl::kTileRingOff);

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint32_t rank = ClusterRank() & 1u;
  auto bar = [&](int idx) -> uint32_t { return bar0 + 8u * static_cast<uint32_t>(idx); };
  // The leader's copy of a barrier, as a shared::cluster address.
  auto lbar = [&](int idx) -> uint32_t { return Mapa(bar(idx), 0u); };

  if (warp == Pl::kMmaWarp && lane == 0) {
    if ((SmemAddr(smem) & 1023u) != 0u) __trap();
    for (int x = 0; x < Pl::kBarCount; ++x) {
      int cnt = 1;
      if (x == Pl::kBarP || x == Pl::kBarSC) {
        cnt = 2 * Pl::kSmWarps;
      } else if (x == Pl::kBarOStoreDone) {
        cnt = Pl::kSmThreads;
      } else if (x >= Pl::kBarVFull && x < Pl::kBarVFull + Pl::kVS) {
        cnt = (rank == 0) ? 2 : 1;
      }
      MbarInit(bar(x), cnt);
    }
    MbarInitFence();
  }
  __syncthreads();
  ClusterSync();
  if (warp == Pl::kMmaWarp) {
    TmemAlloc2(Pl::kAllocCols, tmem_slot);
    TmemRelinquish2();
  }
  TmemFenceBeforeSync();
  __syncthreads();
  ClusterSync();
  TmemFenceAfterSync();
  const uint32_t tbase = *tmem_slot & 0x1FFu;

  // ------------------------------------------------------------ Pure Finite-V Fast Path (ZERO cold CALLs)
  if (warp == Pl::kProducerWarp) {
    if (lane == 0) {
      RingPos<Pl::kKS> k_pos;
      RingPos<Pl::kVS> v_pos;
      int k_step = 0;
      int v_step = 0;
      int tiles_run = 0;
      unsigned int* const cnt_ptr = lp.maps.fwd_counter;
      for (int tile_t = 0;; ++tile_t) {
        const int slot = tile_t & 3;
        PersistTileInfo ti;
        if (rank == 0) {
          PersistTileInfo ti1;
          const int wid = static_cast<int>(atomicAdd(cnt_ptr, 1u));
          if (wid >= total_tiles) {
            ti = PersistTileInfo{};
            ti.valid = 0;
            ti1 = ti;
          } else {
            DecodePair2WorkBoth(lp, wid, ti, ti1);
          }
          tile_ring[slot] = ti;
          const uint32_t* const w = reinterpret_cast<const uint32_t*>(&ti1);
          const uint32_t peer_ring = Mapa(SmemAddr(&tile_ring[slot]), 1u);
#pragma unroll
          for (int x = 0; x < static_cast<int>(sizeof(PersistTileInfo) / 4); ++x) {
            StCluster(peer_ring + 4u * x, w[x]);
          }
          Arrive(bar(Pl::kBarTile + slot));
          ArriveClusterRelease(Mapa(bar(Pl::kBarTile + slot), 1u));
        } else {
          WaitC(bar(Pl::kBarTile + slot), static_cast<uint32_t>((tile_t >> 2) & 1));
          ti = tile_ring[slot];
        }
        if (ti.valid == 0) break;
        ++tiles_run;
        const int hq = ti.hq;

        if (ti.n <= 0 && tile_t > 0) {
          WaitC(bar(Pl::kBarOStoreDone), static_cast<uint32_t>((tile_t - 1) & 1));
        }
        if (tile_t > 0) WaitC(bar(Pl::kBarQEmpty), static_cast<uint32_t>((tile_t - 1) & 1));
        if (rank == 0) MbarArriveExpectTx(bar(Pl::kBarQ), 2 * Pl::kQBytes);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
#pragma unroll
          for (int r = 0; r < kPipeRows; r += kTmaRows) {
            TmaLoad4D2(sq + s * Pl::kQSlabBytes + r * 128, &lp.maps.q, lbar(Pl::kBarQ), s * 64, hq,
                       ti.qt * kPipeRows + r, ti.b);
          }
        }

        auto load_k = [&](int j) {
          if (k_step >= Pl::kKS) WaitC(bar(Pl::kBarKEmpty + k_pos.st), k_pos.ph ^ 1u);
          int row0;
          const CUtensorMap* const kmap =
              KHalfMap(lp, static_cast<int64_t>(ti.t1 - j) * Pl::kKeys, &row0);
          unsigned char* const dst = sk + k_pos.st * Pl::kKStageBytes;
          if (rank == 0) {
            MbarArriveExpectTx(bar(Pl::kBarKFull + k_pos.st), 2 * Pl::kKStageBytes);
          }
#pragma unroll
          for (int s = 0; s < 2; ++s) {
            TmaLoad4D2(dst + s * Pl::kKSlabBytes, kmap, lbar(Pl::kBarKFull + k_pos.st), s * 64,
                       ti.kvh, row0 + Pl::kKHalfRows * static_cast<int>(rank), ti.b);
          }
          k_pos.Next();
          ++k_step;
        };
        auto load_v = [&](int j) {
          if (v_step >= Pl::kVS) WaitC(bar(Pl::kBarVEmpty + v_pos.st), v_pos.ph ^ 1u);
          const CUtensorMap* kmap;
          const CUtensorMap* vmap;
          int row0;
          ResolveKeyMap(lp, static_cast<int64_t>(ti.t1 - j) * Pl::kKeys, &kmap, &vmap, &row0);
          unsigned char* const dst = sv + v_pos.st * Pl::kVStageBytes;
          if (rank == 0) {
            MbarArriveExpectTx(bar(Pl::kBarVFull + v_pos.st), 2 * Pl::kVStageBytes);
          } else if (tile_t > 0 && j == 0) {
            ArriveClusterRelease(lbar(Pl::kBarVFull + v_pos.st));
          } else {
            ArriveCluster(lbar(Pl::kBarVFull + v_pos.st));
          }
          TmaLoad4D2(dst, vmap, lbar(Pl::kBarVFull + v_pos.st), 64 * static_cast<int>(rank), ti.kvh,
                     row0, ti.b);
          v_pos.Next();
          ++v_step;
        };

        int jk = 0;
        for (; jk < ti.n && jk < Pl::kKS - 1; ++jk) load_k(jk);
        if (ti.n > 0 && tile_t > 0) {
          WaitC(bar(Pl::kBarOStoreDone), static_cast<uint32_t>((tile_t - 1) & 1));
        }
        for (int j = 0; j < ti.n; ++j) {
          if (jk < ti.n) {
            load_k(jk);
            ++jk;
          }
          load_v(j);
        }
      }
      if (tiles_run > 0) {
        WaitC(bar(Pl::kBarQEmpty), static_cast<uint32_t>((tiles_run - 1) & 1));
      }
      const int k_rem = k_step < Pl::kKS ? k_step : Pl::kKS;
      for (int rem = 0; rem < k_rem; ++rem) {
        const int s_idx = k_step - k_rem + rem;
        WaitC(bar(Pl::kBarKEmpty + (s_idx % Pl::kKS)),
              static_cast<uint32_t>((s_idx / Pl::kKS) & 1));
      }
      const int v_rem = v_step < Pl::kVS ? v_step : Pl::kVS;
      for (int rem = 0; rem < v_rem; ++rem) {
        const int s_idx = v_step - v_rem + rem;
        WaitC(bar(Pl::kBarVEmpty + (s_idx % Pl::kVS)),
              static_cast<uint32_t>((s_idx / Pl::kVS) & 1));
      }
    }
    __syncwarp();
  } else if (warp == Pl::kMmaWarp) {
    if (rank == 0) {
      const int fmt = ElemTraits<E>::kFormat;
      const uint32_t s_idesc = MakeInstrDesc(fmt, 2 * kPipeRows, Pl::kKeys, 0, 0);
      const uint32_t pv_idesc = MakeInstrDesc(fmt, 2 * kPipeRows, kOCols, 0, 1);
      const uint64_t q_desc = MakeSmemDesc(SmemAddr(sq)).value;
      const uint64_t k_desc0 = MakeSmemDesc(SmemAddr(sk)).value;
      const uint64_t v_desc0 =
          MakeSmemDesc(SmemAddr(sv), static_cast<uint32_t>(Pl::kKeys * 8), 64u).value;
      RingPos<Pl::kKS> s_k;
      RingPos<Pl::kVS> p_v;
      uint32_t p_ph = 0;
      int s_step = 0;

      auto issue_s = [&](bool is_last_s) {
        const int st = s_k.st;
        WaitC(bar(Pl::kBarKFull + st), s_k.ph);
        if (s_step >= 1) WaitC(bar(Pl::kBarSC), static_cast<uint32_t>((s_step - 1) & 1));
        TmemFenceAfterSync();
        __syncwarp();
        const uint64_t kd = k_desc0 + static_cast<uint64_t>(st * (Pl::kKStageBytes >> 4));
        if (ElectOne()) {
#pragma unroll
          for (int kk = 0; kk < 8; ++kk) {
            const int slab = kk >> 2, within = kk & 3;
            const uint64_t bd =
                kd + static_cast<uint64_t>((slab * Pl::kKSlabBytes + within * 32) >> 4);
            if (kk < Pl::kQhSteps) {
              MmaTs2(tbase + Pl::kSCol, tbase + Pl::kQhCol + 8u * static_cast<uint32_t>(kk), bd,
                     s_idesc, kk == 0 ? 0u : 1u);
            } else {
              const uint64_t ad =
                  q_desc + static_cast<uint64_t>((slab * Pl::kQSlabBytes + within * 32) >> 4);
              MmaSs2(tbase + Pl::kSCol, ad, bd, s_idesc, 1u);
            }
          }
          Commit2(bar(Pl::kBarKEmpty + st));
          Commit2(bar(Pl::kBarS));
          if (is_last_s) Commit2(bar(Pl::kBarQEmpty));
        }
        __syncwarp();
        s_k.Next();
        ++s_step;
      };
      auto issue_pv = [&](int j_tile) {
        const int st = p_v.st;
        WaitC(bar(Pl::kBarP), p_ph);
        WaitC(bar(Pl::kBarVFull + st), p_v.ph);
        TmemFenceAfterSync();
        __syncwarp();
        const uint64_t vd = v_desc0 + static_cast<uint64_t>(st * (Pl::kVStageBytes >> 4));
        if (ElectOne()) {
#pragma unroll
          for (int kk = 0; kk < Pl::kKeys / 16; ++kk) {
            MmaTs2(tbase + Pl::kOCol, PCol<4, kCols>(tbase + Pl::kPCol, kk),
                   vd + static_cast<uint64_t>((kk * 16 * 128) >> 4), pv_idesc,
                   (j_tile == 0 && kk == 0) ? 0u : 1u);
          }
          Commit2(bar(Pl::kBarVEmpty + st));
          Commit2(bar(Pl::kBarPv));
        }
        __syncwarp();
        p_v.Next();
        p_ph ^= 1u;
      };

      for (int tile_t = 0;; ++tile_t) {
        const int slot = tile_t & 3;
        WaitC(bar(Pl::kBarTile + slot), static_cast<uint32_t>((tile_t >> 2) & 1));
        if (tile_ring[slot].valid == 0) break;
        const int n = tile_ring[slot].n;
        WaitC(bar(Pl::kBarQ), static_cast<uint32_t>(tile_t & 1));
        if (n <= 0) {
          if (lane == 0) {
            Arrive(bar(Pl::kBarQEmpty));
            ArriveCluster(Mapa(bar(Pl::kBarQEmpty), 1u));
            Arrive(bar(Pl::kBarPv));
            ArriveCluster(Mapa(bar(Pl::kBarPv), 1u));
          }
          __syncwarp();
          continue;
        }
        TmemFenceAfterSync();
        __syncwarp();
        if (ElectOne()) {
#pragma unroll
          for (int i = 0; i < Pl::kQhSteps; ++i) {
            CopyQ2(tbase + Pl::kQhCol + 8u * static_cast<uint32_t>(i),
                   q_desc + static_cast<uint64_t>((i * 32) >> 4));
          }
        }
        __syncwarp();
        issue_s(n == 1);
        for (int j = 0; j < n; ++j) {
          if (j + 1 < n) issue_s(j + 1 == n - 1);
          issue_pv(j);
        }
      }
    }
  } else {
    const int g = warp;
    const int row = 32 * g + lane;
    const uint32_t lane_base = static_cast<uint32_t>(32 * g) << 16;
    const float sl2 = p.scale_log2;
    const float2 sl2x2 = make_float2(sl2, sl2);
    const bool vec_v = (p.value_dim == kOCols);
    const uint32_t scol = tbase + Pl::kSCol;
    const uint32_t lead_sc = lbar(Pl::kBarSC);
    const uint32_t lead_p = lbar(Pl::kBarP);
    auto warp_arrive = [&](uint32_t cluster_bar) {
      TmemFenceBeforeSync();
      __syncwarp();
      if (lane == 0) ArriveCluster(cluster_bar);
    };

    uint32_t s_ph = 0;
    uint32_t pv_ph = 0;
    bool have_prev = false;

    for (int tile_t = 0;; ++tile_t) {
      const int slot = tile_t & 3;
      WaitC(bar(Pl::kBarTile + slot), static_cast<uint32_t>((tile_t >> 2) & 1));
      const PersistTileInfo ti = tile_ring[slot];
      if (ti.valid == 0) break;
      const int hq = ti.hq;

      const int64_t i = static_cast<int64_t>(ti.qt) * kPipeRows + row;
      const bool row_in_range = i < p.q_length;
      const detail::Bounds bd = detail::RowBounds(p, ti.b, i);
      const bool live = row_in_range && bd.lo <= bd.hi;

      float m_used = -INFINITY;
      float lsum = 0.f;
      auto wait_prev_pv = [&]() {
        if (have_prev) {
          WaitC(bar(Pl::kBarPv), pv_ph);
          pv_ph ^= 1u;
          have_prev = false;
          TmemFenceAfterSync();
        }
      };

      for (int j = 0; j < ti.n; ++j) {
        const int kb = (ti.t1 - j) * Pl::kKeys;
        WaitC(bar(Pl::kBarS), s_ph);
        s_ph ^= 1u;
        TmemFenceAfterSync();

        bool use_full = (kb >= ti.max_lo && kb + Pl::kKeys - 1 <= ti.min_hi);
        int lo_c = 0, hi_c = 63;
        if (!use_full) {
          lo_c = live ? bd.lo - kb : 1;
          hi_c = live ? bd.hi - kb : 0;
          if (__all_sync(0xffffffffu, !live || lo_c > 63 || hi_c < 0)) {
            uint32_t pk[32];
#pragma unroll
            for (int k = 0; k < 32; ++k) pk[k] = 0u;
            warp_arrive(lead_sc);
            wait_prev_pv();
            TmemStore32(lane_base | (tbase + Pl::kPCol), pk);
            TmemWaitSt();
            warp_arrive(lead_p);
            have_prev = true;
            continue;
          }
          use_full = __all_sync(0xffffffffu, live && lo_c <= 0 && hi_c >= 63);
        }

        float s[kCols];
        if constexpr (kLdRedMode == 0) {
          Ld64(lane_base | scol, s);
          warp_arrive(lead_sc);
        }

        float tmax = -INFINITY;
        if (use_full) {
          if constexpr (kLdRedMode == 0) {
            float e0 = fmaxf(fmaxf(s[0], s[1]), s[2]);
            float e1 = fmaxf(fmaxf(s[3], s[4]), s[5]);
            float e2 = fmaxf(fmaxf(s[6], s[7]), s[8]);
            float e3 = fmaxf(fmaxf(s[9], s[10]), s[11]);
#pragma unroll
            for (int c = 12; c < 60; c += 12) {
              e0 = fmaxf(e0, fmaxf(fmaxf(s[c + 0], s[c + 1]), s[c + 2]));
              e1 = fmaxf(e1, fmaxf(fmaxf(s[c + 3], s[c + 4]), s[c + 5]));
              e2 = fmaxf(e2, fmaxf(fmaxf(s[c + 6], s[c + 7]), s[c + 8]));
              e3 = fmaxf(e3, fmaxf(fmaxf(s[c + 9], s[c + 10]), s[c + 11]));
            }
            e0 = fmaxf(e0, fmaxf(s[60], s[61]));
            e1 = fmaxf(e1, fmaxf(s[62], s[63]));
            tmax = fmaxf(fmaxf(e0, e1), fmaxf(e2, e3)) * sl2;
          } else if constexpr (kLdRedMode == 1) {
            float raw_max;
            Ld64Max(lane_base | scol, s, raw_max);
            warp_arrive(lead_sc);
            tmax = raw_max * sl2;
          } else {
            float raw_max0;
            float raw_max1;
            Ld32Max(lane_base | scol, s, raw_max0, raw_max1);
            warp_arrive(lead_sc);
            tmax = fmaxf(raw_max0, raw_max1) * sl2;
          }
        } else {
          if constexpr (kLdRedMode != 0) {
            Ld64(lane_base | scol, s);
            warp_arrive(lead_sc);
          }
          uint32_t vis[2];
#pragma unroll
          for (int w = 0; w < 2; ++w) {
            const int lo = min(max(lo_c - 32 * w, 0), 32);
            const int hi = min(max(hi_c - 32 * w, -1), 31);
            vis[w] = lo > hi ? 0u : ((0xffffffffu >> (31 - hi)) & (0xffffffffu << lo));
          }
#pragma unroll
          for (int c = 0; c < kCols; c += 2) {
            const float2 x = Fmul2(make_float2(s[c], s[c + 1]), sl2x2);
            s[c] = (vis[c / 32] & (1u << (c % 32))) ? x.x : -INFINITY;
            s[c + 1] = (vis[c / 32] & (1u << ((c + 1) % 32))) ? x.y : -INFINITY;
            tmax = fmaxf(tmax, fmaxf(s[c], s[c + 1]));
          }
        }

        const bool vis_tile = tmax > -INFINITY;
        const bool first = vis_tile && m_used == -INFINITY;
        const bool need = vis_tile && !first && tmax > m_used + rescale_thr;
        const bool any_need = __any_sync(0xffffffffu, need);
        float alpha = 1.f;
        if (any_need) {
          const float a = Ex2(m_used - tmax);
          alpha = need ? a : 1.f;
        }
        m_used = (first || need) ? tmax : m_used;
        const float mneg = vis_tile ? -m_used : 0.f;
        const float2 mx2 = make_float2(mneg, mneg);

        uint32_t pk[32];
        float2 acc0 = make_float2(0.f, 0.f), acc1 = make_float2(0.f, 0.f);
        if (use_full) {
#pragma unroll
          for (int c = 0; c < kCols; c += 4) {
            const float2 y01 = Ffma2(make_float2(s[c + 0], s[c + 1]), sl2x2, mx2);
            const float2 y23 = Ffma2(make_float2(s[c + 2], s[c + 3]), sl2x2, mx2);
            const float2 e01 = make_float2(Ex2(y01.x), Ex2(y01.y));
            const float2 e23 = make_float2(Ex2(y23.x), Ex2(y23.y));
            acc0 = Fadd2(acc0, e01);
            acc1 = Fadd2(acc1, e23);
            pk[c / 2] = PackOf<E>::Pack2(e01.x, e01.y);
            pk[c / 2 + 1] = PackOf<E>::Pack2(e23.x, e23.y);
          }
        } else {
#pragma unroll
          for (int c = 0; c < kCols; c += 4) {
            const float2 y01 = Fadd2(make_float2(s[c + 0], s[c + 1]), mx2);
            const float2 y23 = Fadd2(make_float2(s[c + 2], s[c + 3]), mx2);
            const float2 e01 = make_float2(Ex2(y01.x), Ex2(y01.y));
            const float2 e23 = make_float2(Ex2(y23.x), Ex2(y23.y));
            acc0 = Fadd2(acc0, e01);
            acc1 = Fadd2(acc1, e23);
            pk[c / 2] = PackOf<E>::Pack2(e01.x, e01.y);
            pk[c / 2 + 1] = PackOf<E>::Pack2(e23.x, e23.y);
          }
        }
        lsum = lsum * alpha + ((acc0.x + acc0.y) + (acc1.x + acc1.y));
        wait_prev_pv();
        TmemStore32(lane_base | (tbase + Pl::kPCol), pk);

        if (any_need) {
          const float a = need ? alpha : 1.f;
          const bool clear = need && alpha == 0.f;
          const bool any_clear = __any_sync(0xffffffffu, clear);
          const float2 a2 = make_float2(a, a);
#pragma unroll 1
          for (int c = 0; c < kOCols; c += 64) {
            float o[64];
            Ld64(lane_base | (tbase + Pl::kOCol + c), o);
            uint32_t w0[32], w1[32];
#pragma unroll
            for (int x = 0; x < 16; ++x) {
              const float2 p0 = Fmul2(make_float2(o[2 * x], o[2 * x + 1]), a2);
              const float2 p1 = Fmul2(make_float2(o[32 + 2 * x], o[32 + 2 * x + 1]), a2);
              w0[2 * x] = __float_as_uint(p0.x);
              w0[2 * x + 1] = __float_as_uint(p0.y);
              w1[2 * x] = __float_as_uint(p1.x);
              w1[2 * x + 1] = __float_as_uint(p1.y);
            }
            if (__builtin_expect(any_clear, 0)) {
              if (clear) {
#pragma unroll
                for (int x = 0; x < 32; ++x) {
                  if (w0[x] == 0x80000000u) w0[x] = 0u;
                  if (w1[x] == 0x80000000u) w1[x] = 0u;
                }
              }
            }
            TmemStore32(lane_base | (tbase + Pl::kOCol + c), w0);
            TmemStore32(lane_base | (tbase + Pl::kOCol + c + 32), w1);
          }
        }
        TmemWaitSt();
        warp_arrive(lead_p);
        have_prev = true;
      }

      // ------------------------------------------------------------ epilogue (stages into sv; pure 26245e7 fast path)
      const bool nan_row = live && (isnan(lsum) || isnan(m_used));
      const float inv = nan_row ? __int_as_float(0x7fc00000) : (lsum > 0.f ? 1.f / lsum : 0.f);
      const bool tile_in_range = static_cast<int64_t>(ti.qt) * kPipeRows < p.q_length;
      if (ti.n == 0) have_prev = true;
      wait_prev_pv();
      E* const stage = reinterpret_cast<E*>(sv);
      constexpr int kSlabElems = kPipeRows * 64;
#pragma unroll 1
      for (int s = 0; s < 2; ++s) {
        float o[64];
        Ld64(lane_base | (tbase + Pl::kOCol + s * 64), o);
        bool need_fix = false;
        if (row_in_range) {
          E* const slabrow = stage + s * kSlabElems + row * 64;
          uint4* const chunks = reinterpret_cast<uint4*>(slabrow);
          const int swz = row & 7;
          if (!live) {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int k = 0; k < 8; ++k) chunks[k ^ swz] = z;
          } else {
            const uint32_t max_e_bits = UmmaElemMaxFiniteBits<E>();
            const float2 inv2 = make_float2(inv, inv);
            uint32_t max_abits = 0u;
            if (vec_v) {
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                union {
                  uint4 u4[4];
                  uint32_t w[16];
                } pkk;
                const int base_x = half * 32;
#pragma unroll
                for (int x = 0; x < 16; ++x) {
                  const float2 m2 = Fmul2(make_float2(o[base_x + 2 * x], o[base_x + 2 * x + 1]), inv2);
                  max_abits = max(max_abits, __float_as_uint(m2.x) & 0x7fffffffu);
                  max_abits = max(max_abits, __float_as_uint(m2.y) & 0x7fffffffu);
                  pkk.w[x] = PackOf<E>::Pack2(m2.x, m2.y);
                }
#pragma unroll
                for (int k = 0; k < 4; ++k) chunks[(half * 4 + k) ^ swz] = pkk.u4[k];
              }
            } else {
#pragma unroll
              for (int x = 0; x < 64; ++x) {
                const int ccx = s * 64 + x;
                if (ccx >= p.value_dim) break;
                const float val = o[x] * inv;
                max_abits = max(max_abits, __float_as_uint(val) & 0x7fffffffu);
                slabrow[(((x >> 3) ^ swz) << 3) | (x & 7)] = PackOf<E>::From(val);
              }
            }
            need_fix = !nan_row && lsum > 0.f && isfinite(lsum) && (max_abits > max_e_bits);
          }
        }
        if (__builtin_expect(__any_sync(0xffffffffu, need_fix), 0)) {
          if (lane == 0 && lp.maps.fwd_overflow_flag != nullptr) {
            atomicOr(lp.maps.fwd_overflow_flag, 1u);
          }
        }
        FenceProxyAsyncShared();
        NamedSync(kSmBarrierId, Pl::kSmThreads);
        if (row == 0 && tile_in_range) {
          const uint32_t sbase = SmemAddr(stage);
#pragma unroll
          for (int r = 0; r < kPipeRows; r += kTmaRows) {
            TmaStoreAtom(&lp.maps.y, sbase + static_cast<uint32_t>((s * kPipeRows + r) * 128),
                         s * 64, hq, ti.qt * kPipeRows + r, ti.b);
          }
          TmaStoreCommit();
        }
      }
      if (row_in_range && p.lse != nullptr) {
        p.lse[(int64_t(ti.b) * p.query_heads + hq) * p.q_length + i] =
            nan_row ? __int_as_float(0x7fc00000)
                    : ((live && lsum > 0.f) ? (0.6931471805599453f * m_used + __logf(lsum))
                                            : -INFINITY);
      }
      if (row == 0 && tile_in_range) {
        TmaStoreWaitRead();
      }
      NamedSync(kSmBarrierId, Pl::kSmThreads);
      Arrive(bar(Pl::kBarOStoreDone));
    }
  }

  // ------------------------------------------------------------------ exit
  TmemFenceBeforeSync();
  __syncthreads();
  ClusterSync();
  TmemFenceAfterSync();
  if (warp == Pl::kMmaWarp) TmemDealloc2(tbase, Pl::kAllocCols);
  __syncthreads();
  ClusterSync();
}

// Read once on the first eligible Pair2 launch. Both element types share
// this selection. Invalid nonempty values select the reference implementation.
inline int CachedLdRedMode() {
  static const int mode = []() -> int {
    const char* const value = std::getenv("XATTN_SCA_FWD_LD_RED");
    if (value == nullptr || value[0] == '\0') return 1;
    if (value[1] != '\0' || value[0] < '0' || value[0] > '2') return 0;
    return value[0] - '0';
  }();
  return mode;
}

}  // namespace pair2

// Each element type and reduction mode owns an independent device cache.
template <class E, int kLdRedMode>
int LaunchPair2PersistentMode(const UmmaLaunchParams& lp, cudaStream_t stream) {
  static_assert(kLdRedMode >= 0 && kLdRedMode <= 2, "Invalid Pair2 load-reduction mode");

  using Pl = pair2::Pair2Plan;
  const Params& hp = lp.params;
  const auto kernel = &pair2::PipeForwardPair2Kernel<E, kLdRedMode>;
  const auto slow_kernel = &pair2::PipeForwardPair2SlowKernel<E, kLdRedMode>;
  const int smem_bytes = Pl::kSmemBytes;

  int device = 0;
  if (cudaGetDevice(&device) != cudaSuccess) {
    (void)cudaGetLastError();
    return 2;
  }

  static std::atomic<int> cached_clusters[64]{};
  std::atomic<int>* const cache =
      device >= 0 && device < 64 ? &cached_clusters[device] : nullptr;
  int max_clusters = cache != nullptr ? cache->load(std::memory_order_acquire) : 0;

  if (max_clusters == 0) {
    if (cudaFuncSetAttribute(reinterpret_cast<const void*>(kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem_bytes) != cudaSuccess ||
        cudaFuncSetAttribute(reinterpret_cast<const void*>(slow_kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem_bytes) != cudaSuccess) {
      (void)cudaGetLastError();
      return 2;
    }

    int num_sms = 0;
    if (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
      (void)cudaGetLastError();
      return 2;
    }

    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute attr[1]{};
    attr[0].id = cudaLaunchAttributeClusterDimension;
    attr[0].val.clusterDim.x = 2;
    attr[0].val.clusterDim.y = 1;
    attr[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(static_cast<unsigned>(2 * num_sms), 1, 1);
    cfg.blockDim = dim3(Pl::kThreads, 1, 1);
    cfg.dynamicSmemBytes = static_cast<size_t>(smem_bytes);
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    if (cudaOccupancyMaxActiveClusters(&max_clusters, reinterpret_cast<const void*>(kernel),
                                       &cfg) != cudaSuccess ||
        max_clusters <= 0) {
      (void)cudaGetLastError();
      return 2;
    }

    // Preserve HEAD's persistent grid sizing. The occupancy query establishes
    // cluster launch feasibility. The grid has no inter-cluster waits.
    max_clusters = num_sms;

    if (cache != nullptr) {
      cache->store(max_clusters, std::memory_order_release);
    }
  }

  const int64_t nqt = (hp.q_length + kPipeRows - 1) / kPipeRows;
  const int64_t total64 = ((hp.group & 1) == 0)
      ? (hp.batch * nqt * (hp.query_heads / 2))
      : (hp.batch * hp.kv_heads * ((nqt / 2) * hp.group + (nqt & 1) * (hp.group / 2 + 1)));
  if (total64 <= 0 || total64 > INT_MAX) return 2;
  const int total_tiles = static_cast<int>(total64);
  const int clusters = total_tiles < max_clusters ? total_tiles : max_clusters;

  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attr[1]{};
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.gridDim = dim3(static_cast<unsigned>(2 * clusters), 1, 1);
  cfg.blockDim = dim3(Pl::kThreads, 1, 1);
  cfg.dynamicSmemBytes = static_cast<size_t>(smem_bytes);
  cfg.stream = stream;
  cfg.attrs = attr;
  cfg.numAttrs = 1;

  struct ScopedFwdCounter {
    unsigned int* ptr = nullptr;
    cudaStream_t stream = nullptr;
    bool owned = false;
    ~ScopedFwdCounter() {
      if (owned && ptr != nullptr) (void)cudaFreeAsync(ptr, stream);
    }
  };
  ScopedFwdCounter owned_counter;
  UmmaLaunchParams lp_use = lp;
  if (lp_use.maps.fwd_counter == nullptr || lp_use.maps.v_has_nf == nullptr ||
      lp_use.maps.fwd_slow_counter == nullptr || lp_use.maps.fwd_overflow_flag == nullptr) {
    if (cudaMallocAsync(reinterpret_cast<void**>(&owned_counter.ptr), 4 * sizeof(unsigned int),
                        stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return 2;
    }
    owned_counter.stream = stream;
    owned_counter.owned = true;
    if (cudaMemsetAsync(owned_counter.ptr, 0, 4 * sizeof(unsigned int), stream) != cudaSuccess) {
      (void)cudaGetLastError();
      return 2;
    }
    if (lp_use.maps.fwd_counter == nullptr) lp_use.maps.fwd_counter = owned_counter.ptr;
    if (lp_use.maps.v_has_nf == nullptr) lp_use.maps.v_has_nf = owned_counter.ptr + 1;
    if (lp_use.maps.fwd_slow_counter == nullptr) lp_use.maps.fwd_slow_counter = owned_counter.ptr + 2;
    if (lp_use.maps.fwd_overflow_flag == nullptr) lp_use.maps.fwd_overflow_flag = owned_counter.ptr + 3;
  }

  (void)cudaGetLastError();
  {
    const int64_t total_v_elems =
        hp.batch * (hp.k_length + hp.prev_length) * hp.kv_heads * hp.value_dim;
    const int64_t need_blocks = (total_v_elems + 8191) / 8192;
    const int scan_blocks = static_cast<int>(
        need_blocks < 1 ? 1 : (need_blocks > static_cast<int64_t>(4 * max_clusters)
                                   ? static_cast<int64_t>(4 * max_clusters)
                                   : need_blocks));
    pair2::ScanVHasNonFiniteKernel<E><<<static_cast<unsigned>(scan_blocks), 256, 0, stream>>>(
        hp, lp_use.maps.v_has_nf);
    const cudaError_t scan_err = cudaGetLastError();
    if (scan_err != cudaSuccess) {
      PostAttemptErrorSlot() = scan_err;
      ThrowPostAttemptError("the pair (128,128) V pre-scan (ScanVHasNonFiniteKernel)");
    }
  }
  const cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, lp_use, kRescaleThreshold, total_tiles);
  if (err != cudaSuccess) {
    PostAttemptErrorSlot() = err;
    ThrowPostAttemptError("the pair (128,128) body (PipeForwardPair2Kernel)");
  }
  const cudaError_t err_slow =
      cudaLaunchKernelEx(&cfg, slow_kernel, lp_use, kRescaleThreshold, total_tiles);
  if (err_slow != cudaSuccess) {
    PostAttemptErrorSlot() = err_slow;
    ThrowPostAttemptError("the pair (128,128) slow body (PipeForwardPair2SlowKernel)");
  }
  PipeLaunchCount().fetch_add(1, std::memory_order_relaxed);
  Pair2LaunchCount().fetch_add(1, std::memory_order_relaxed);
  return 1;
}

// 0: not this body (GQA group < 2, or not compiled in), 1: launched, 2: refused.
template <class E>
int LaunchPair2Persistent(const UmmaLaunchParams& lp, cudaStream_t stream) {
  const Params& hp = lp.params;
  if (hp.group < 2) return 0;

  switch (pair2::CachedLdRedMode()) {
    case 1:
      return LaunchPair2PersistentMode<E, 1>(lp, stream);
    case 2:
      return LaunchPair2PersistentMode<E, 2>(lp, stream);
    case 0:
    default:
      return LaunchPair2PersistentMode<E, 0>(lp, stream);
  }
}

}  // namespace fwdpipe
}  // namespace umma
}  // namespace xattn::ops::flash_sca_native

#define XATTN_FWD_PAIR2_INSTANTIATE(E)                                                        \
  template int xattn::ops::flash_sca_native::umma::fwdpipe::LaunchPair2Persistent<E>(        \
      const xattn::ops::flash_sca_native::umma::UmmaLaunchParams&, cudaStream_t);
