#pragma once
#ifndef XATTN_FUSED_AOS4
#define XATTN_FUSED_AOS4 1
#endif
static_assert(XATTN_FUSED_AOS4 == 0 || XATTN_FUSED_AOS4 == 1);

#include "flash_sca/native/umma_params.h"
// H39 rev 1: Per-(b,hk,qt,gh) query-tile power-of-two scaling eliminates cross-head, cross-batch,
// and aligned-128-row dynamic-range loss while remaining 100% device-only & CUDA-Graph safe.
#ifndef SCA_H36_FP16_DQ
#define SCA_H36_FP16_DQ 1
#endif
static_assert(SCA_H36_FP16_DQ == 0 || SCA_H36_FP16_DQ == 1);
static_assert(!SCA_H36_FP16_DQ || XATTN_FUSED_AOS4,
              "SCA_H36_FP16_DQ requires XATTN_FUSED_AOS4=1");
#ifndef SCA_H39_KV_PARTS
#define SCA_H39_KV_PARTS 64
#endif
static_assert(SCA_H39_KV_PARTS > 0 && SCA_H39_KV_PARTS <= 64);

#ifndef SCA_H6_STRIPES
#define SCA_H6_STRIPES 2
#endif
static_assert(SCA_H6_STRIPES == 1 || SCA_H6_STRIPES == 2 || SCA_H6_STRIPES == 4);
#ifndef SCA_H6_SKIP_CLEAR
#define SCA_H6_SKIP_CLEAR 1
#endif
static_assert(SCA_H6_SKIP_CLEAR == 0 || SCA_H6_SKIP_CLEAR == 1);
#ifndef SCA_H14_PERSIST
#define SCA_H14_PERSIST 0
#endif
static_assert(SCA_H14_PERSIST == 0 || SCA_H14_PERSIST == 1);
#ifndef SCA_H14_SLOTS
#define SCA_H14_SLOTS 2
#endif
static_assert(SCA_H14_SLOTS >= 1 && SCA_H14_SLOTS <= 4);
#ifndef SCA_H14_ADAPTIVE
#define SCA_H14_ADAPTIVE (!SCA_H36_FP16_DQ)
#endif
static_assert(SCA_H14_ADAPTIVE == 0 || SCA_H14_ADAPTIVE == 1);
#ifndef SCA_H36_RUNTIME_STRIPES
#define SCA_H36_RUNTIME_STRIPES 1
#endif
static_assert(SCA_H36_RUNTIME_STRIPES == 0 || SCA_H36_RUNTIME_STRIPES == 1);
// Missing Delta can share the streamed dO scan for whole 16-head chunks.
// Otherwise overlap the separate reduction with metadata and ScanKv.
#ifndef SCA_H36_STREAM_DO
#define SCA_H36_STREAM_DO 1
#endif
#ifndef SCA_H36_FUSE_DELTA
#define SCA_H36_FUSE_DELTA 1
#endif
static_assert(SCA_H36_FUSE_DELTA == 0 || SCA_H36_FUSE_DELTA == 1);

// Optional H18 round table and the fast warp-13 consumer. With only
// COUNT_MMA enabled, warp 13 counts the live signs once at task startup.
#ifndef SCA_K2_ROUND_META
#define SCA_K2_ROUND_META (SCA_H36_FP16_DQ && !SCA_H14_PERSIST)
#endif
#ifndef SCA_K2_COUNT_MMA
#define SCA_K2_COUNT_MMA SCA_K2_ROUND_META
#endif
static_assert(SCA_K2_ROUND_META == 0 || SCA_K2_ROUND_META == 1);
static_assert(SCA_K2_COUNT_MMA == 0 || SCA_K2_COUNT_MMA == 1);

namespace xattn::ops::flash_sca_native::umma {

// H36ScanTileAndChoose partitions KV heads before forming dO chunks. A tail
// inside *any* group forces an extra pass over dO on the tile critical path.
inline constexpr int kH36KvChunk = 8;
inline bool H36WholeDoChunks(int64_t kv_heads, int64_t group) {
  return (kv_heads < kH36KvChunk || (kH36KvChunk * group) % 16 == 0) &&
         ((kv_heads % kH36KvChunk) * group) % 16 == 0;
}

// All storage is caller-owned and must remain alive through stream completion.
struct FusedCohortScratch {
  float* dq;             // [stripes,nqt,group,128,128]; FP32 normally,
                         // H36: storage handle for scaled FP16 (reinterpret before indexing)
  int32_t* pairs;         // [batch, nkt, nqt]; -1 or (is_last<<30)|(ord<<1)|FullTile
  int32_t* turns;         // [SCA_H6_STRIPES, nqt, group]
  unsigned* counter;     // one scheduling counter
  int nqt, nkt;
  int32_t* ranges = nullptr; // [batch,nkt,2], inclusive first/last query tile;
                            // SKIP_CLEAR appends [batch,nqt] present-stripe masks
  int32_t* epochs = nullptr;          // [nqt, group] monotonic live-cohort epoch (H14 persist)
  unsigned* stripes_done = nullptr;   // [nqt, group] completed-stripe counter (H14 persist)
  int32_t* live_epoch_base = nullptr; // [batch, nqt] cumulative live batches before b
  int32_t* present_masks = nullptr;   // [batch, nqt] present-stripe bitmask
  int stripes = SCA_H6_STRIPES;       // runtime stripe count; persistent uses fixed macro
  int8_t* h36_shifts = nullptr;       // [B, nqt, Hq, 128] per-row power-of-2 shift in [-120, 120]
  unsigned* h36_partials = nullptr;   // [B, Hkv, nkt, 2] per-kt (max_abs_bf16 << 16) | nf_bit (V, K)
  uint8_t* h36_do_nf = nullptr;       // [B, nqt, Hq] nonzero iff dO tile has non-finite values
  uint32_t* h36_row_kv = nullptr;     // [B, Hkv, total_length] per-row (max_abs_v << 16) | max_abs_k
  unsigned* h36_any_special = nullptr; // single zeroed word: nonzero iff any Q/K/V/dO/LSE is special
#if SCA_K2_ROUND_META
  // Nonpersistent launches do not have epochs. Keep the kernel parameter
  // layout intact; use that pointer slot for the [B,nkt] live round counts.
  static_assert(!SCA_H14_PERSIST);
  __host__ __device__ int32_t* round_counts() const { return live_epoch_base; }
#endif

};

inline int FusedStripeCount(const FusedCohortScratch& s) {
#if (SCA_H14_ADAPTIVE || SCA_H36_RUNTIME_STRIPES) && !SCA_H14_PERSIST
  return s.stripes;
#else
  (void)s;
  return SCA_H6_STRIPES;
#endif
}
inline bool ValidFusedStripes(const FusedCohortScratch& s) {
#if (SCA_H14_ADAPTIVE || SCA_H36_RUNTIME_STRIPES) && !SCA_H14_PERSIST
  return s.stripes == 1 || s.stripes == 2 || s.stripes == SCA_H6_STRIPES;
#else
  return s.stripes == SCA_H6_STRIPES;
#endif
}

cudaError_t LaunchH36ScanKv(const UmmaLaunchParams& p, const FusedCohortScratch& s,
                            cudaStream_t stream);
cudaError_t LaunchH36ScanQ(const UmmaLaunchParams& p, const FusedCohortScratch& s,
                           cudaStream_t stream);
cudaError_t LaunchH36TileScales(const UmmaLaunchParams& p, const FusedCohortScratch& s,
                                cudaStream_t stream, bool fuse_delta = false);
cudaError_t LaunchH36Scales(const UmmaLaunchParams& p, const FusedCohortScratch& s,
                            cudaStream_t stream);
bool CanLaunchFusedCohort(const UmmaLaunchParams& p, bool allow_analytic = false);
cudaError_t LaunchFusedCohort(const UmmaLaunchParams& p, const FusedCohortScratch& s,
                       int b, int hk, cudaStream_t stream);
cudaError_t LaunchFusedCohortPersistent(const UmmaLaunchParams& p, const FusedCohortScratch& s,
                                        cudaStream_t stream);

// Explicit row bounds, D=Dv=128, contiguous DPS outputs. These wrappers
// return cudaErrorInvalidValue on preflight refusal and otherwise return the
// CUDA launch/API status. No synchronization or allocation is performed.
// Build once per call. Each kt's consumer must visit qt in descending order;
// the ordinal orders contributors to each qt in ASCENDING kt order.
cudaError_t LaunchFusedCohortMetadata(const UmmaLaunchParams& p,
                                    const FusedCohortScratch& s,
                                    cudaStream_t stream);
// Reset before every (batch, kv-head) cohort, on the same stream as its core.
// SKIP_CLEAR resets only turns/counter: ordinal zero COPYs every present tile.
// Legacy mode additionally clears all stripes; masks suppress absent loads.
cudaError_t LaunchFusedCohortInit(const UmmaLaunchParams& p,
                                const FusedCohortScratch& s,
                                cudaStream_t stream);
// Run after all contributions finish, before reusing scratch. Applies scale
// exactly once; never reads scratch for dead rows or contributor-free tiles.
cudaError_t LaunchFusedCohortFinalize(const UmmaLaunchParams& p,
                                    const FusedCohortScratch& s,
                                    int b, int hk, cudaStream_t stream);

}  // namespace xattn::ops::flash_sca_native::umma
