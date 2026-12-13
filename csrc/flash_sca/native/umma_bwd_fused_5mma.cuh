// Native Blackwell (sm_103a) non-deterministic single-kernel fused 5-MMA SCA backward:
// BackwardFused5MmaPersistKernel<E> (S^T, dP^T, dV, dQ = dS @ K, dK in one KV-persistent CTA
// with hardware TMA cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32) plus
// DqAccumFinalizeKernel<E> (single-pass FP32 -> BF16/FP16 scaled finalizer).
#pragma once

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "flash_sca/native/bwd_pipe_host.h"
#include "flash_sca/native/umma_bwd_entry.h"
#include "flash_sca/native/umma_bwd_kv_r128.cuh"

namespace xattn::ops::flash_sca_native::umma {

namespace fused5mma {

inline constexpr int kPackWarps = 8;
inline constexpr int kPackThreads = 256;
inline constexpr int kReduceWarps = 4;
inline constexpr int kReduceThreads = 128;
inline constexpr int kControlWarps = 4;
inline constexpr int kControlThreads = 128;
inline constexpr int kProducerWarp = 12;
inline constexpr int kMmaWarp = 13;
inline constexpr int kThreads = 512;
inline constexpr uint32_t kPackRegs = 136;
inline constexpr uint32_t kReduceRegs = 168;
inline constexpr uint32_t kControlRegs = 64;
inline constexpr int kRows = 128;
inline constexpr int kQStages = 2;
inline constexpr int kChunks = 8;
inline constexpr int kChunkCols = 16;
inline constexpr int kChunkFloats = kRows * kChunkCols;
inline constexpr int kChunkBytes = kChunkFloats * sizeof(float);

static_assert(kThreads == kPackThreads + kReduceThreads + kControlThreads);
static_assert(kPackThreads == kPackWarps * 32);
static_assert(kReduceThreads == kReduceWarps * 32);
static_assert(kControlThreads == kControlWarps * 32);
static_assert(kChunks * kChunkCols == 128);
static_assert(kRows == kBwdQueryRows);
static_assert(kRows == 2 * kTmaRows);
static_assert(kChunkBytes == 8192);
static_assert(kPackThreads * kPackRegs + kReduceThreads * kReduceRegs +
                  kControlThreads * kControlRegs <=
              65536);

template <uint32_t Regs>
__device__ __forceinline__ void RegAlloc() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(Regs));
}

template <uint32_t Regs>
__device__ __forceinline__ void RegDealloc() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(Regs));
}

struct Bars {
  static constexpr int kK = 0;
  static constexpr int kV = 1;
  static constexpr int kLdQ = 2;
  static constexpr int kLdG = 4;
  static constexpr int kSFull = 5;
  static constexpr int kPFull = 6;
  static constexpr int kDpFull = 7;
  static constexpr int kDsFull = 8;
  static constexpr int kDvDone = 9;
  static constexpr int kDqFull = 10;
  static constexpr int kDqTmemEmpty = 11;
  static constexpr int kAcc = 12;
  static constexpr int kKFree = 14;
  static constexpr int kVFree = 15;
  static constexpr int kStaged = 16;
  static constexpr int kTileFull = 18;
  static constexpr int kTileEmpty = 20;
  static constexpr int kCount = 22;
};

inline constexpr uint32_t kFirst = 1u << 16;
inline constexpr uint32_t kLast = 1u << 17;
inline constexpr uint32_t kNewQuery = 1u << 18;
inline constexpr uint32_t kFull = 1u << 19;
inline constexpr uint32_t kSegmented = 1u << 20;

inline constexpr int32_t kEmpty = -1;
inline constexpr int32_t kEnd = -2;

struct alignas(16) Ticket {
  uint32_t bh;
  int32_t kt;
  int32_t qt;
  uint32_t hf;

  __device__ __forceinline__ int Batch() const { return static_cast<int>(bh >> 16); }

  __device__ __forceinline__ int KeyHead() const { return static_cast<int>(bh & 0xffffu); }

  __device__ __forceinline__ int QueryHead() const { return static_cast<int>(hf & 0xffffu); }

  __device__ __forceinline__ bool Has(uint32_t bit) const { return (hf & bit) != 0; }
};

static_assert(sizeof(Ticket) == 16);
static_assert(alignof(Ticket) == 16);

struct Plan {
  static constexpr int kSlabBytes = 128 * 64 * 2;
  static constexpr int kTileBytes = 2 * kSlabBytes;
  static constexpr int kQBytes = kTileBytes;

  static constexpr int kQOff = 0;
  static constexpr int kGOff = kQOff + 2 * kQBytes;
  static constexpr int kKOff = kGOff + kTileBytes;
  static constexpr int kVOff = kKOff + kTileBytes;
  static constexpr int kDsOff = kVOff + kTileBytes;
  static constexpr int kReduceOff = kDsOff + kTileBytes;
  static constexpr int kMetaOff = kReduceOff + 2 * kChunkBytes;

  using Table = kvpipe::ColumnTable<4>;

  static constexpr int kBarOff = kMetaOff + Table::kBytes;
  static constexpr int kRingOff = kBarOff + 8 * Bars::kCount;
  static constexpr int kSlotOff = kRingOff + 2 * sizeof(Ticket);
  static constexpr int kEndOff = kSlotOff + sizeof(uint32_t);

  static constexpr int kSmemBytes = ((kEndOff + 1023) / 1024) * 1024 + 1024;

  static constexpr int kdKCol = 0;
  static constexpr int kdVCol = 128;
  static constexpr int kSCol = 256;
  static constexpr int kdPCol = 384;
  static constexpr int kdQCol = kdPCol;
  static constexpr int kAllocCols = 512;

  static_assert(kQBytes == 32768);
  static_assert(kSlabBytes == 16384);
  static_assert(kGOff == 65536);
  static_assert(kKOff == 98304);
  static_assert(kVOff == 131072);
  static_assert(kDsOff == 163840);
  static_assert(kReduceOff == 196608);
  static_assert(kMetaOff == 212992);
  static_assert(Table::kBytes == 6144);
  static_assert(kBarOff == 219136);
  static_assert(kRingOff == 219312);
  static_assert(kSlotOff == 219344);
  static_assert(kEndOff == 219348);
  static_assert(kSmemBytes == 221184);
  static_assert(kSmemBytes <= 232448);

  static_assert(kSlabBytes % 1024 == 0);
  static_assert(kQBytes % 1024 == 0);
  static_assert(kGOff % 1024 == 0);
  static_assert(kKOff % 1024 == 0);
  static_assert(kVOff % 1024 == 0);
  static_assert(kDsOff % 1024 == 0);
  static_assert(kReduceOff % 1024 == 0);
  static_assert(kChunkBytes % 1024 == 0);
  static_assert(kMetaOff % 16 == 0);
  static_assert(kBarOff % 8 == 0);
  static_assert(kRingOff % 16 == 0);
  static_assert(kSlotOff % 4 == 0);
  static_assert(kdKCol + 128 == kdVCol);
  static_assert(kdVCol + 128 == kSCol);
  static_assert(kSCol + 128 == kdPCol);
  static_assert(kdQCol + 128 == kAllocCols);
};

__device__ __forceinline__ uint32_t Bar(uint32_t base, int i) {
  return base + 8u * static_cast<uint32_t>(i);
}

__device__ __forceinline__ void PackSync() {
#if XATTN_UMMA_DEVICE_ASM
  asm volatile("barrier.cta.sync 1, 256;" ::: "memory");
#endif
}

__device__ __forceinline__ void ReduceSync() {
#if XATTN_UMMA_DEVICE_ASM
  asm volatile("barrier.cta.sync 2, 128;" ::: "memory");
#endif
}

__device__ __forceinline__ void TmaReduceAddBulkF32(void* dst, uint32_t src, uint32_t bytes) {
#if XATTN_UMMA_DEVICE_ASM
  asm volatile(
      "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 "
      "[%0], [%1], %2;"
      ::"l"(dst),
      "r"(src), "r"(bytes)
      : "memory");
#else
  (void)dst;
  (void)src;
  (void)bytes;
#endif
}

template <int N>
__device__ __forceinline__ void BulkWaitRead() {
  static_assert(N >= 0 && N <= 7);
#if XATTN_UMMA_DEVICE_ASM
  asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory");
#endif
}

__device__ __forceinline__ void Load8(uint32_t addr, float (&v)[8]) {
#if XATTN_UMMA_DEVICE_ASM
  uint32_t x[8];
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x8.b32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
      : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]), "=r"(x[4]), "=r"(x[5]), "=r"(x[6]),
        "=r"(x[7])
      : "r"(addr)
      : "memory");
  TmemWaitLd();
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __uint_as_float(x[i]);
  }
#else
  (void)addr;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = 0.f;
#endif
}

__device__ __forceinline__ void Publish(unsigned char* smem, uint32_t bar0, uint64_t u,
                                        const Ticket& t) {
  const int slot = static_cast<int>(u & 1u);

  if (u >= 2) {
    MbarWait(Bar(bar0, Bars::kTileEmpty + slot), static_cast<uint32_t>(((u - 2) >> 1) & 1u));
  }

  Ticket* const ring = reinterpret_cast<Ticket*>(smem + Plan::kRingOff);

  ring[slot] = t;
  dvpipe::MbarArrive(Bar(bar0, Bars::kTileFull + slot));
}

template <bool SingleThread>
__device__ __forceinline__ Ticket Take(unsigned char* smem, uint32_t bar0, uint32_t u) {
  const int slot = static_cast<int>(u & 1u);

  MbarWait(Bar(bar0, Bars::kTileFull + slot), (u >> 1) & 1u);

  const Ticket* const ring = reinterpret_cast<const Ticket*>(smem + Plan::kRingOff);
  const Ticket t = ring[slot];

  dvpipe::MbarArrive(Bar(bar0, Bars::kTileEmpty + slot));
  return t;
}

__device__ __forceinline__ void LoadTile(unsigned char* dst, const CUtensorMap* map,
                                         uint32_t barrier, int head, int row, int batch) {
  MbarArriveExpectTx(barrier, Plan::kTileBytes);

#pragma unroll
  for (int s = 0; s < 2; ++s) {
#pragma unroll
    for (int rr = 0; rr < 128; rr += kTmaRows) {
      TmaLoad4D(dst + s * Plan::kSlabBytes + rr * 128, map, barrier, s * 64, head, row + rr,
                batch);
    }
  }
}

__device__ __forceinline__ void StoreTile(const CUtensorMap* map, uint32_t src, int head, int row,
                                          int batch) {
#pragma unroll
  for (int s = 0; s < 2; ++s) {
#pragma unroll
    for (int rr = 0; rr < 128; rr += kTmaRows) {
      TmaStoreAtom(map, src + static_cast<uint32_t>(s * Plan::kSlabBytes + rr * 128), s * 64, head,
                   row + rr, batch);
    }
  }
  TmaStoreCommit();
  TmaStoreWaitRead();
}

__device__ __forceinline__ void Producer(const UmmaLaunchParams& lp, unsigned char* smem,
                                         uint32_t bar0) {
  using Pl = Plan;
  using Br = Bars;

  const Params& p = lp.params;
  const int64_t nkt = (p.total_length + 127) / 128;
  const int64_t work = nkt * p.batch * p.kv_heads;

  const bool queue = lp.kv_ljf_order != nullptr && lp.kv_counter != nullptr;

  int64_t identity = static_cast<int64_t>(blockIdx.x);
  uint64_t u = 0;
  uint64_t r = 0;
  uint64_t live = 0;
  uint64_t staged = 0;
  uint32_t lastbits = 0;

  for (;;) {
    int64_t w;

    if (queue) {
      w = static_cast<int64_t>(atomicAdd(lp.kv_counter, 1u));
    } else {
      w = identity;
      identity += static_cast<int64_t>(gridDim.x);
    }

    if (w >= work) {
      const Ticket end{0u, 0, kEnd, 0u};
      Publish(smem, bar0, u++, end);
      break;
    }

    int b;
    int hk;
    int kt;

    if (queue) {
      const uint32_t x = static_cast<uint32_t>(lp.kv_ljf_order[w]);
      b = static_cast<int>(x >> 24);
      hk = static_cast<int>((x >> 16) & 255u);
      kt = static_cast<int>(x & 65535u);
    } else {
      const int64_t bh_idx = w / nkt;
      kt = static_cast<int>(w - bh_idx * nkt);
      b = static_cast<int>(bh_idx / p.kv_heads);
      hk = static_cast<int>(bh_idx - int64_t(b) * p.kv_heads);
    }

    const uint32_t bh = (static_cast<uint32_t>(b) << 16) | static_cast<uint32_t>(hk);

    const int64_t kb = int64_t(kt) * 128;
    const int64_t ke = kb + 128;

    int64_t qf = 0;
    int64_t ql = -1;

    if (p.q_length > 0) {
      QueryTileEnvelope<128>(p, b, kt, kb, ke - 1, &qf, &ql);
    }

    dkpipe::Round c{};
    dkpipe::FirstRound(p, b, kb, ke, qf, ql, &c);

    if (c.t > ql) {
      const Ticket empty{bh, kt, kEmpty, 0u};
      Publish(smem, bar0, u++, empty);
      continue;
    }

    const bool seg = detail::SegmentTest(p, b);

    const CUtensorMap* kmap;
    const CUtensorMap* vmap;
    int key_row;

    ResolveKeyMap(lp, kb, &kmap, &vmap, &key_row);

    bool first = true;

    while (c.t <= ql) {
      dkpipe::Round n = c;
      kvr128::NextR<false>(p, b, kb, ke, ql, &n);

      const bool last = n.t > ql;
      const int hq = static_cast<int>(int64_t(hk) * p.group + c.gh);
      const int i0 = static_cast<int>(c.t * 128);

      uint32_t hf = static_cast<uint32_t>(hq);
      if (first) hf |= kFirst;
      if (last) hf |= kLast;
      if (c.gh == 0) hf |= kNewQuery;
      if (seg) hf |= kSegmented;
      if (!seg && FullTile(c.m, kb, ke)) hf |= kFull;

      const Ticket t{bh, kt, static_cast<int32_t>(c.t), hf};

      Publish(smem, bar0, u++, t);

      const int st = static_cast<int>(r & 1u);
      unsigned char* const sq = smem + st * Pl::kQBytes;

      if (first) {
        if (live != 0) {
          MbarWait(Bar(bar0, Br::kKFree), static_cast<uint32_t>((live - 1) & 1u));
        }
        LoadTile(smem + Pl::kKOff, kmap, Bar(bar0, Br::kK), hk, key_row, b);
        if (live != 0) {
          MbarWait(Bar(bar0, Br::kVFree), static_cast<uint32_t>((live - 1) & 1u));
        }
        LoadTile(smem + Pl::kVOff, vmap, Bar(bar0, Br::kV), hk, key_row, b);
      }

      if (r >= 2) {
        MbarWait(Bar(bar0, Br::kAcc + st), static_cast<uint32_t>(((r - 2) >> 1) & 1u));

        if ((lastbits & 2u) != 0u) {
          MbarWait(Bar(bar0, Br::kStaged + static_cast<int>(staged & 1u)),
                   static_cast<uint32_t>((staged >> 1) & 1u));
          ++staged;
        }
      }

      LoadTile(sq, &lp.maps.q, Bar(bar0, Br::kLdQ + st), hq, i0, b);

      if (r != 0) {
        MbarWait(Bar(bar0, Br::kDvDone), static_cast<uint32_t>((r - 1) & 1u));
      }

      LoadTile(smem + Pl::kGOff, &lp.maps.dy, Bar(bar0, Br::kLdG), hq, i0, b);

      lastbits = ((lastbits << 1) | static_cast<uint32_t>(last)) & 3u;

      ++r;
      first = false;
      c = n;
    }

    ++live;
  }

  if (live != 0) {
    const uint32_t ph = static_cast<uint32_t>((live - 1) & 1u);

    MbarWait(Bar(bar0, Br::kKFree), ph);
    MbarWait(Bar(bar0, Br::kVFree), ph);
    MbarWait(Bar(bar0, Br::kDvDone), static_cast<uint32_t>((r - 1) & 1u));

    const uint64_t first_pending = r > 1 ? r - 2 : 0;

    for (uint64_t x = first_pending; x < r; ++x) {
      MbarWait(Bar(bar0, Br::kAcc + static_cast<int>(x & 1u)), static_cast<uint32_t>((x >> 1) & 1u));
    }

    while (staged < live) {
      MbarWait(Bar(bar0, Br::kStaged + static_cast<int>(staged & 1u)),
               static_cast<uint32_t>((staged >> 1) & 1u));
      ++staged;
    }
  }

  const uint64_t first_ticket = u > 1 ? u - 2 : 0;

  for (uint64_t x = first_ticket; x < u; ++x) {
    MbarWait(Bar(bar0, Br::kTileEmpty + static_cast<int>(x & 1u)),
             static_cast<uint32_t>((x >> 1) & 1u));
  }
}

__device__ __forceinline__ uint64_t KStep(int kk) {
  return static_cast<uint64_t>((kk >> 2) * (Plan::kSlabBytes / 16) + (kk & 3) * 2);
}

__device__ __forceinline__ uint64_t MnStep(int kk) { return static_cast<uint64_t>(kk * 128); }

template <class E>
__device__ __forceinline__ void MmaIssuer(unsigned char* smem, uint32_t bar0, uint32_t tbase) {
  using Pl = Plan;
  using Br = Bars;

  constexpr uint32_t lbo = Pl::kSlabBytes / 16;
  constexpr int fmt = BwdTok<E>::kFormat;

  const uint32_t ss = MakeInstrDesc(fmt, 128, 128, 0, 0);
  const uint32_t grad = MakeInstrDesc(fmt, 128, 128, 0, 1);
  const uint32_t dq = MakeInstrDesc(fmt, 128, 128, 1, 1);

  const uint32_t base = SmemAddr(smem);

  const uint64_t k0 = MakeSmemDesc(base + Pl::kKOff).value;
  const uint64_t v0 = MakeSmemDesc(base + Pl::kVOff).value;
  const uint64_t q0 = MakeSmemDesc(base + Pl::kQOff).value;
  const uint64_t g0 = MakeSmemDesc(base + Pl::kGOff).value;

  const uint64_t km = MakeSmemDesc(base + Pl::kKOff, lbo, 64).value;
  const uint64_t qm = MakeSmemDesc(base + Pl::kQOff, lbo, 64).value;
  const uint64_t gm = MakeSmemDesc(base + Pl::kGOff, lbo, 64).value;

  const uint64_t dsk = MakeSmemDesc(base + Pl::kDsOff).value;
  const uint64_t dsm = MakeSmemDesc(base + Pl::kDsOff, lbo, 64).value;

  auto issue_s = [&](uint32_t r) {
    const uint64_t qs = q0 + uint64_t(r & 1u) * (Pl::kQBytes / 16);
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
      const uint64_t off = KStep(kk);
      MmaSsRaw(tbase + Pl::kSCol, k0 + off, qs + off, ss, static_cast<uint32_t>(kk != 0));
    }
    MmaCommitRaw(Bar(bar0, Br::kSFull));
  };

  uint32_t u = 0;
  uint32_t r = 0;
  uint32_t live = 0;
  bool have_dq = false;

  for (;;) {
    const Ticket t = Take<true>(smem, bar0, u++);

    if (t.qt == kEnd) break;
    if (t.qt == kEmpty) continue;

    const bool first = t.Has(kFirst);
    const bool last = t.Has(kLast);
    const int st = static_cast<int>(r & 1u);

    if (first) {
      MbarWait(Bar(bar0, Br::kK), live & 1u);

      MbarWait(Bar(bar0, Br::kLdQ + st), (r >> 1) & 1u);

      TmemFenceAfterSync();
      __syncwarp();
      if (ElectOne()) {
        issue_s(r);
      }
      __syncwarp();

      MbarWait(Bar(bar0, Br::kV), live & 1u);
      ++live;
    }

    MbarWait(Bar(bar0, Br::kLdG), r & 1u);

    if (have_dq) {
      MbarWait(Bar(bar0, Br::kDqTmemEmpty), (r - 1u) & 1u);
    }

    TmemFenceAfterSync();
    __syncwarp();
    if (ElectOne()) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint64_t off = KStep(kk);

        MmaSsRaw(tbase + Pl::kdPCol, v0 + off, g0 + off, ss, static_cast<uint32_t>(kk != 0));
      }

      MmaCommitRaw(Bar(bar0, Br::kDpFull));

      if (last) {
        MmaCommitRaw(Bar(bar0, Br::kVFree));
      }
    }
    __syncwarp();

    MbarWait(Bar(bar0, Br::kPFull), r & 1u);
    TmemFenceAfterSync();
    __syncwarp();
    if (ElectOne()) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        MmaTsRaw(tbase + Pl::kdVCol, tbase + kvr128::PackedCol(Pl::kSCol, kk), gm + MnStep(kk),
                 grad, static_cast<uint32_t>(!first || kk != 0));
      }

      MmaCommitRaw(Bar(bar0, Br::kDvDone));
    }
    __syncwarp();

    if (!last) {
      const uint32_t next = r + 1u;

      MbarWait(Bar(bar0, Br::kLdQ + static_cast<int>(next & 1u)), (next >> 1) & 1u);

      TmemFenceAfterSync();
      __syncwarp();
      if (ElectOne()) {
        issue_s(next);
      }
      __syncwarp();
    }

    MbarWait(Bar(bar0, Br::kDsFull), r & 1u);
    TmemFenceAfterSync();
    __syncwarp();
    if (ElectOne()) {
#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        const uint64_t off = MnStep(kk);

        MmaSsRaw(tbase + Pl::kdQCol, dsm + off, km + off, dq, static_cast<uint32_t>(kk != 0));
      }

      MmaCommitRaw(Bar(bar0, Br::kDqFull));

      if (last) {
        MmaCommitRaw(Bar(bar0, Br::kKFree));
      }

      const uint64_t qs = qm + uint64_t(st) * (Pl::kQBytes / 16);

#pragma unroll
      for (int kk = 0; kk < 8; ++kk) {
        MmaSsRaw(tbase + Pl::kdKCol, dsk + KStep(kk), qs + MnStep(kk), grad,
                 static_cast<uint32_t>(!first || kk != 0));
      }

      MmaCommitRaw(Bar(bar0, Br::kAcc + st));
    }
    __syncwarp();
    have_dq = true;
    ++r;
  }

  if (have_dq) {
    MbarWait(Bar(bar0, Br::kDqTmemEmpty), (r - 1u) & 1u);
  }
}

template <bool Seg>
__device__ __forceinline__ uint32_t Visibility32(const unsigned char* tb, int o, int32_t j,
                                                 int64_t ks) {
  using CT = Plan::Table;

  const int32_t* const lo = reinterpret_cast<const int32_t*>(tb + CT::kLo) + o;
  const int32_t* const hi = reinterpret_cast<const int32_t*>(tb + CT::kHi) + o;
  const int64_t* const sg = reinterpret_cast<const int64_t*>(tb + CT::kSg) + o;

  uint32_t vm = 0;

#pragma unroll 4
  for (int i = 0; i < 32; ++i) {
    bool visible = j >= lo[i] && j <= hi[i];

    if constexpr (Seg) {
      visible = visible && ks == sg[i];
    }

    if (visible) vm |= 1u << i;
  }

  return vm;
}

template <class E>
__device__ __forceinline__ void PackP32(uint32_t addr, const float* nl2, uint32_t vm,
                                        float scale_log2, float (&pe)[32]) {
  uint32_t packed[16];

  if (__all_sync(0xffffffffu, vm == 0u)) {
#pragma unroll
    for (int i = 0; i < 32; ++i) pe[i] = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) packed[i] = 0u;
  } else {
    TmemLoad32(addr, pe);
    TmemWaitLd();

    if (__all_sync(0xffffffffu, vm == 0xffffffffu)) {
      kvr128::PStageFullInPlace<E>(pe, nl2, scale_log2, packed);
    } else {
      kvr128::PStageVmInPlace<E>(pe, nl2, vm, scale_log2, packed);
    }
  }

  dkpipe::TmemStore16(addr, packed);
}

__device__ __forceinline__ void Sts128(uint32_t smem_addr, uint32_t x, uint32_t y, uint32_t z,
                                       uint32_t w) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "r"(smem_addr), "r"(x), "r"(y), "r"(z), "r"(w)
               : "memory");
}

template <class E, bool Masked>
__device__ __forceinline__ void PackDs32Body(uint32_t addr, const float (&pe)[32],
                                             const float* delta, uint32_t vm, uint32_t ds_base,
                                             uint32_t swz_bytes, uint32_t chunk0_bytes) {
  float dp[32];
  TmemLoad32(addr, dp);
  TmemWaitLd();

#pragma unroll
  for (int g = 0; g < 4; ++g) {
    const int start = 8 * g;
    uint32_t w[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const int x = start + 2 * h;
      const float2 prob = make_float2(pe[x], pe[x + 1]);
      const float2 grad = make_float2(dp[x], dp[x + 1]);
      const float2 dl = *reinterpret_cast<const float2*>(delta + x);
      float2 ds = pt::MulX2(prob, pt::SubX2(grad, dl));
      if constexpr (Masked) {
        if (((vm >> x) & 1u) == 0u) ds.x = 0.f;
        if (((vm >> (x + 1)) & 1u) == 0u) ds.y = 0.f;
      }
      w[h] = kvpipe::PackPair<E>(ds.x, ds.y);
    }
    const uint32_t off = (chunk0_bytes + static_cast<uint32_t>(g << 4)) ^ swz_bytes;
    Sts128(ds_base + off, w[0], w[1], w[2], w[3]);
  }
}

template <class E>
__device__ __forceinline__ void PackDs32(uint32_t addr, const float (&pe)[32], const float* delta,
                                         uint32_t vm, uint32_t ds_base, uint32_t swz_bytes,
                                         uint32_t chunk0_bytes) {
  if (__all_sync(0xffffffffu, vm == 0u)) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const uint32_t off = (chunk0_bytes + static_cast<uint32_t>(g << 4)) ^ swz_bytes;
      Sts128(ds_base + off, 0u, 0u, 0u, 0u);
    }
    return;
  }

  if (__all_sync(0xffffffffu, vm == 0xffffffffu)) {
    PackDs32Body<E, false>(addr, pe, delta, vm, ds_base, swz_bytes, chunk0_bytes);
  } else {
    PackDs32Body<E, true>(addr, pe, delta, vm, ds_base, swz_bytes, chunk0_bytes);
  }
}

template <class E>
__device__ __forceinline__ uint4 PackGrad8(const float* v, float mul) {
  const float2 m = make_float2(mul, mul);

  const float2 a = pt::MulX2(make_float2(v[0], v[1]), m);
  const float2 b = pt::MulX2(make_float2(v[2], v[3]), m);
  const float2 c = pt::MulX2(make_float2(v[4], v[5]), m);
  const float2 d = pt::MulX2(make_float2(v[6], v[7]), m);

  return make_uint4(pt::Pack2Fast<E>::Of(a.x, a.y), pt::Pack2Fast<E>::Of(b.x, b.y),
                    pt::Pack2Fast<E>::Of(c.x, c.y), pt::Pack2Fast<E>::Of(d.x, d.y));
}

template <class E>
__device__ __forceinline__ void KeyEpilogue(const UmmaLaunchParams& lp, const Ticket& t,
                                            unsigned char* smem, uint32_t bar0, uint32_t tbase,
                                            uint32_t r, uint32_t staged, bool any) {
  using Pl = Plan;
  using Br = Bars;

  const Params& p = lp.params;

  unsigned tid_u;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid_u));
  const int tid = static_cast<int>(tid_u);
  const int row = tid & 127;
  const int w4 = (tid >> 5) & 3;

  const bool is_k = tid < 128;
  const int b = t.Batch();
  const int hk = t.KeyHead();

  const int64_t kb = int64_t(t.kt) * 128;
  const int64_t ke = kb + 128;
  const int64_t j = kb + row;

  const int width = static_cast<int>(is_k ? p.qk_dim : p.value_dim);

  const float mul = is_k ? p.scale : 1.f;

  const bool prev_tma = ke <= p.prev_length && lp.maps.has_dprev_kv_map;

  const bool curr_tma = kb >= p.prev_length && lp.maps.has_dkv_map;

  const bool tma = any && (prev_tma || curr_tma);

  if (any) {
    MbarWait(Bar(bar0, Br::kAcc + static_cast<int>(r & 1u)), (r >> 1) & 1u);

    TmemFenceAfterSync();
  }

  unsigned char* const dst = smem + (is_k ? int(r & 1u) * Pl::kQBytes : Pl::kDsOff);

  void* direct = nullptr;

  if (!tma && j < p.total_length) {
    if (j < p.prev_length) {
      direct = KeyGradRow<E, false>(is_k ? p.dprev_k : p.dprev_v,
                                    (int64_t(b) * p.prev_length + j) * p.kv_heads + hk, width);
    } else {
      direct = KeyGradRow<E, false>(
          is_k ? p.dk : p.dv,
          (int64_t(b) * p.k_length + j - p.prev_length) * p.kv_heads + hk, width);
    }
  }

  const uint32_t col = is_k ? Pl::kdKCol : Pl::kdVCol;
  const uint32_t lane_base = static_cast<uint32_t>(32 * w4) << 16;

#pragma unroll 1
  for (int cc = 0; cc < 128; cc += 32) {
    float v[32];

    if (any) {
      TmemLoad32(lane_base | (tbase + col + cc), v);
      TmemWaitLd();
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) v[i] = 0.f;
    }

#pragma unroll
    for (int x = 0; x < 32; x += 8) {
      const int d = cc + x;

      if (tma) {
        const int off = SmemElementOffset(d >> 6, 128, row, d);

        *reinterpret_cast<uint4*>(dst + off) = PackGrad8<E>(v + x, mul);
      } else if (direct != nullptr && d < width) {
        E* const out = static_cast<E*>(direct) + d;

        *reinterpret_cast<uint4*>(out) = PackGrad8<E>(v + x, mul);
      }
    }
  }

  if (!any) return;

  TmemFenceBeforeSync();

  if (tma) {
    FenceProxyAsyncShared();
    PackSync();

    if ((tid & 127) < 32) {
      __syncwarp();
      if (ElectOne()) {
        const CUtensorMap* map;

        if (prev_tma) {
          map = is_k ? &lp.maps.dprev_k : &lp.maps.dprev_v;
        } else {
          map = is_k ? &lp.maps.dk : &lp.maps.dv;
        }

        const int out_row = static_cast<int>(prev_tma ? kb : kb - p.prev_length);

        StoreTile(map, SmemAddr(dst), hk, out_row, b);
      }
      __syncwarp();
    }

    PackSync();
  }

  dvpipe::MbarArrive(Bar(bar0, Br::kStaged + static_cast<int>(staged & 1u)));
}

template <class E>
__device__ __forceinline__ void PackWarps(const KvPipeLaunch& L, unsigned char* smem, uint32_t bar0,
                                          uint32_t tbase) {
  using Pl = Plan;
  using Br = Bars;
  using CT = Pl::Table;

  const UmmaLaunchParams& lp = L.lp;
  const Params& p = lp.params;

  const int tid = static_cast<int>(threadIdx.x);
  const int row = tid & 127;
  const int ch = tid >> 7;
  const int w4 = (tid >> 5) & 3;
  const uint32_t lane_base = static_cast<uint32_t>(32 * w4) << 16;

  uint32_t u = 0;
  uint32_t r = 0;
  uint32_t staged = 0;

  uint32_t vm0 = 0xffffffffu;
  uint32_t vm1 = 0xffffffffu;

  for (;;) {
    const Ticket t = Take<false>(smem, bar0, u++);

    if (t.qt == kEnd) break;

    if (t.qt == kEmpty) {
      KeyEpilogue<E>(lp, t, smem, bar0, tbase, r, staged, false);
      continue;
    }

    const int b = t.Batch();
    const int hk = t.KeyHead();

    const bool full = t.Has(kFull);
    const bool seg = t.Has(kSegmented);
    const bool refresh = t.Has(kNewQuery) && !full;

    const int buf = static_cast<int>(r & 1u);
    const int base = 128 * buf;
    unsigned char* const tb = smem + Pl::kMetaOff;

    if (tid < 128) {
      const int o = base + tid;
      const int64_t i = int64_t(t.qt) * 128 + tid;

      dkpipe::Round c{};
      c.t = t.qt;
      c.gh = int64_t(t.QueryHead()) - int64_t(hk) * p.group;

      const kvr128::RoundStat st = kvr128::LoadRoundStat<false>(L, b, hk, c, i);

      reinterpret_cast<float*>(tb + CT::kL2)[o] = st.nlse2;
      reinterpret_cast<float*>(tb + CT::kDl)[o] = st.delta;

      if (refresh) {
        const kvr128::RoundBounds bd = kvr128::LoadRoundBounds<false>(L, b, c, i, seg);

        reinterpret_cast<int32_t*>(tb + CT::kLo)[o] = bd.lo;
        reinterpret_cast<int32_t*>(tb + CT::kHi)[o] = bd.hi;

        if (seg) {
          reinterpret_cast<int64_t*>(tb + CT::kSg)[o] = bd.seg;
        }
      }
    }

    PackSync();

    const int q0 = ch * 64;
    const int o = base + q0;

    if (full) {
      vm0 = 0xffffffffu;
      vm1 = 0xffffffffu;
    } else if (refresh) {
      const int64_t j = int64_t(t.kt) * 128 + row;
      const int32_t j32 = static_cast<int32_t>(j);

      if (seg) {
        const int64_t ks =
            j < p.total_length ? p.k_segment[int64_t(b) * p.total_length + j] : int64_t{0};

        vm0 = Visibility32<true>(tb, o, j32, ks);
        vm1 = Visibility32<true>(tb, o + 32, j32, ks);
      } else {
        vm0 = Visibility32<false>(tb, o, j32, 0);
        vm1 = Visibility32<false>(tb, o + 32, j32, 0);
      }
    }

    float pe0[32];
    float pe1[32];

    MbarWait(Bar(bar0, Br::kSFull), r & 1u);
    TmemFenceAfterSync();

    {
      const float* const nl2 = reinterpret_cast<const float*>(tb + CT::kL2) + o;
      const uint32_t scol = lane_base | (tbase + Pl::kSCol + q0);
      PackP32<E>(scol, nl2, vm0, p.scale_log2, pe0);
      PackP32<E>(scol + 32, nl2 + 32, vm1, p.scale_log2, pe1);
    }

    TmemWaitSt();
    TmemFenceBeforeSync();

    dvpipe::MbarArrive(Bar(bar0, Br::kPFull));

    MbarWait(Bar(bar0, Br::kDpFull), r & 1u);
    TmemFenceAfterSync();

    {
      const float* const dl = reinterpret_cast<const float*>(tb + CT::kDl) + o;
      const uint32_t dcol = lane_base | (tbase + Pl::kdPCol + q0);
      uint32_t ds_base =
          SmemAddr(smem) + static_cast<uint32_t>(Pl::kDsOff + ch * Pl::kSlabBytes + row * 128);
      asm volatile("" : "+r"(ds_base));
      const uint32_t swz_bytes = static_cast<uint32_t>((row & 7) << 4);
      PackDs32<E>(dcol, pe0, dl, vm0, ds_base, swz_bytes, 0u);
      PackDs32<E>(dcol + 32, pe1, dl + 32, vm1, ds_base, swz_bytes, 64u);
    }

    TmemFenceBeforeSync();
    FenceProxyAsyncShared();

    dvpipe::MbarArrive(Bar(bar0, Br::kDsFull));

    if (t.Has(kLast)) {
      KeyEpilogue<E>(lp, t, smem, bar0, tbase, r, staged, true);
      ++staged;
    }

    ++r;
  }
}

template <int Offset>
__device__ __forceinline__ void ReduceChunk(const float (&v)[32], int chunk, int row,
                                            unsigned char* smem, float* accum) {
  static_assert(Offset == 0 || Offset == 16);

  const bool leader_warp = threadIdx.x < 288u;

  unsigned char* const stage = smem + Plan::kReduceOff + (chunk & 1) * kChunkBytes;

  if (leader_warp) {
    __syncwarp();
    if (ElectOne()) {
      BulkWaitRead<1>();
    }
    __syncwarp();
  }

  ReduceSync();

  float4* const dst = reinterpret_cast<float4*>(stage) + 4 * row;

  const int permutation = (row >> 1) & 3;

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = Offset + 4 * j;

    dst[j ^ permutation] = make_float4(v[i], v[i + 1], v[i + 2], v[i + 3]);
  }

  FenceProxyAsyncShared();
  ReduceSync();

  if (leader_warp) {
    __syncwarp();
    if (ElectOne()) {
      TmaReduceAddBulkF32(accum + int64_t(chunk) * kChunkFloats, SmemAddr(stage), kChunkBytes);

      TmaStoreCommit();
    }
    __syncwarp();
  }
}

__device__ __forceinline__ void ReduceWarps(const UmmaLaunchParams& lp, unsigned char* smem,
                                            uint32_t bar0, uint32_t tbase) {
  using Pl = Plan;
  using Br = Bars;

  const Params& p = lp.params;
  const int tid = static_cast<int>(threadIdx.x) - 256;
  const int row = tid;
  const int w4 = tid >> 5;

  const uint32_t lane_base = static_cast<uint32_t>(32 * w4) << 16;

  const int64_t nqt = (p.q_length + 127) / 128;

  uint32_t u = 0;
  uint32_t r = 0;

  for (;;) {
    const Ticket t = Take<false>(smem, bar0, u++);

    if (t.qt == kEnd) break;
    if (t.qt == kEmpty) continue;

    const int64_t tile = (int64_t(t.Batch()) * p.query_heads + t.QueryHead()) * nqt + t.qt;

    float* const dst = p.dq_accum + tile * 16384;

    MbarWait(Bar(bar0, Br::kDqFull), r & 1u);
    TmemFenceAfterSync();

    // One-shot drain of all 128 FP32 columns from TMEM before any UBLKRED global reduction,
    // immediately releasing kdQCol for MmaIssuer's next dP(r+1) MMA (~40 cyc vs ~1200 cyc).
    float v0[32];
    float v1[32];
    float v2[32];
    float v3[32];

    const uint32_t addr = lane_base | (tbase + Pl::kdQCol);
    TmemLoad32(addr, v0);
    TmemLoad32(addr + 32, v1);
    TmemLoad32(addr + 64, v2);
    TmemLoad32(addr + 96, v3);
    TmemWaitLd();
    TmemFenceBeforeSync();
    dvpipe::MbarArrive(Bar(bar0, Br::kDqTmemEmpty));

    ReduceChunk<0>(v0, 0, row, smem, dst);
    ReduceChunk<16>(v0, 1, row, smem, dst);
    ReduceChunk<0>(v1, 2, row, smem, dst);
    ReduceChunk<16>(v1, 3, row, smem, dst);
    ReduceChunk<0>(v2, 4, row, smem, dst);
    ReduceChunk<16>(v2, 5, row, smem, dst);
    ReduceChunk<0>(v3, 6, row, smem, dst);
    ReduceChunk<16>(v3, 7, row, smem, dst);

    ++r;
  }

  if (threadIdx.x < 288u) {
    __syncwarp();
    if (ElectOne()) {
      BulkWaitRead<0>();
    }
    __syncwarp();
  }

  ReduceSync();
}

__device__ __forceinline__ unsigned FreshWarpId() {
  unsigned t;
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(t));
  return t >> 5;
}

template <class E>
__global__ void __launch_bounds__(kThreads, 1)
BackwardFused5MmaPersistKernel(const __grid_constant__ KvPipeLaunch L) {
  using Pl = Plan;
  using Br = Bars;

  extern __shared__ __align__(1024) unsigned char smem_raw[];

  unsigned char* const smem = smem_raw + ((1024u - (SmemAddr(smem_raw) & 1023u)) & 1023u);

  const uint32_t bar0 = SmemAddr(smem + Pl::kBarOff);

  uint32_t* const slot = reinterpret_cast<uint32_t*>(smem + Pl::kSlotOff);

  if (threadIdx.x == 0u) {
#pragma unroll
    for (int i = 0; i < Br::kCount; ++i) {
      int count = 1;

      if (i == Br::kPFull || i == Br::kDsFull || i == Br::kStaged || i == Br::kStaged + 1) {
        count = kPackThreads;
      }

      if (i == Br::kDqTmemEmpty) {
        count = kReduceThreads;
      }

      if (i == Br::kTileEmpty || i == Br::kTileEmpty + 1) {
        count = kPackThreads + kReduceThreads + 32;
      }

      MbarInit(Bar(bar0, i), count);
    }

    MbarInitFence();
  }

  if (FreshWarpId() == 0u) {
    TmemAlloc(Pl::kAllocCols, slot);
    TmemRelinquish();
  }

  TmemFenceBeforeSync();
  __syncthreads();
  TmemFenceAfterSync();

  const uint32_t tbase = *slot & 0x1ffu;

  {
    const unsigned warp = FreshWarpId();
    if (warp < static_cast<unsigned>(kPackWarps)) {
      RegAlloc<kPackRegs>();
      PackWarps<E>(L, smem, bar0, tbase);
    } else if (warp < static_cast<unsigned>(kProducerWarp)) {
      RegAlloc<kReduceRegs>();
      ReduceWarps(L.lp, smem, bar0, tbase);
    } else {
      RegDealloc<kControlRegs>();
      if (warp == static_cast<unsigned>(kProducerWarp)) {
        __syncwarp();
        if (ElectOne()) {
          Producer(L.lp, smem, bar0);
        }
        __syncwarp();
      } else if (warp == static_cast<unsigned>(kMmaWarp)) {
        MmaIssuer<E>(smem, bar0, tbase);
      }
    }
  }

  TmemFenceBeforeSync();
  __syncthreads();
  TmemFenceAfterSync();

  if (FreshWarpId() == 0u) {
    TmemDealloc(tbase, Pl::kAllocCols);
  }
}

template <class E>
__global__ void __maxnreg__(32)
DqAccumFinalizeKernel(const float* __restrict__ accum, E* __restrict__ out, int nq, int hq,
                      int width, float scale) {
  const int tid = static_cast<int>(threadIdx.x);
  const int x = static_cast<int>(blockIdx.x);

  const int q = (x >> 4) * 128 + (x & 1) * 64 + (tid >> 2);

  const int d = ((x >> 1) & 7) * 16 + (tid & 3) * 4;

  if (q >= nq || d >= width) return;

  const int b = static_cast<int>(blockIdx.z);
  const int h = static_cast<int>(blockIdx.y);

  const int64_t bh = int64_t(b) * hq + h;

  const int vec = tid ^ ((tid >> 3) & 3);

  const int64_t src = (bh * static_cast<int64_t>(gridDim.x) + x) * 1024 + int64_t(vec) * 4;

  const float4 v = *reinterpret_cast<const float4*>(accum + src);

  const float2 m = make_float2(scale, scale);

  const float2 a = pt::MulX2(make_float2(v.x, v.y), m);
  const float2 c = pt::MulX2(make_float2(v.z, v.w), m);

  const uint2 packed =
      make_uint2(pt::Pack2Fast<E>::Of(a.x, a.y), pt::Pack2Fast<E>::Of(c.x, c.y));

  const int64_t dst = ((int64_t(b) * nq + q) * hq + h) * width + d;

  *reinterpret_cast<uint2*>(out + dst) = packed;
}

inline void CheckCuda(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    dkdv_detail::RaiseCuda(operation, status);
  }
}

inline int DeviceAttribute(cudaDeviceAttr attr, int device) {
  int value = 0;

  CheckCuda(cudaDeviceGetAttribute(&value, attr, device),
            "flash_sca fused 5mma: cudaDeviceGetAttribute");

  return value;
}

struct CachedDeviceCaps {
  int dev = -1;
  int major = 0;
  int minor = 0;
  int smem_cap = 0;
  int sms = 0;
};

inline const CachedDeviceCaps& GetDeviceCaps(int device) {
  static thread_local CachedDeviceCaps c{};
  if (c.dev != device) {
    c.major = DeviceAttribute(cudaDevAttrComputeCapabilityMajor, device);
    c.minor = DeviceAttribute(cudaDevAttrComputeCapabilityMinor, device);
    c.smem_cap = DeviceAttribute(cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    c.sms = DeviceAttribute(cudaDevAttrMultiProcessorCount, device);
    c.dev = device;
  }
  return c;
}

template <class E>
inline void LaunchDqAccumFinalizeT(const Params& p, cudaStream_t stream) {
  if (p.batch == 0 || p.q_length == 0) return;

  if (p.dq == nullptr) {
    throw std::runtime_error("flash_sca fused 5mma: missing dQ output");
  }

  if (p.total_length == 0) {
    const int64_t n = p.batch * p.q_length * p.query_heads * p.qk_dim;

    CheckCuda(cudaMemsetAsync(p.dq, 0, static_cast<size_t>(n) * sizeof(E), stream),
              "flash_sca fused 5mma: empty dQ memset");
    return;
  }

  if (p.dq_accum == nullptr) {
    throw std::runtime_error("flash_sca fused 5mma: missing dQ accumulator");
  }

  const int64_t nqt = (p.q_length + 127) / 128;

  const dim3 grid(static_cast<unsigned>(16 * nqt), static_cast<unsigned>(p.query_heads),
                  static_cast<unsigned>(p.batch));

  DqAccumFinalizeKernel<E><<<grid, 256, 0, stream>>>(
      p.dq_accum, static_cast<E*>(p.dq), static_cast<int>(p.q_length),
      static_cast<int>(p.query_heads), static_cast<int>(p.qk_dim), p.scale);

  CheckCuda(cudaGetLastError(), "flash_sca fused 5mma: finalize launch");
}

inline bool Aligned16(const void* ptr) {
  return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace fused5mma

template <class E>
bool CanLaunchUmmaBackwardFused5Mma(const UmmaLaunchParams& lp) {
  using namespace fused5mma;

  const Params& p = lp.params;

  if (p.element != BwdTok<E>::kElement) return false;

  if (p.saved_fp32 || p.subtract_before_scale || p.key_grads_fp32) {
    return false;
  }

  if (QkBucket(p.qk_dim) != 128 || ValueBucket(p.value_dim) != 128) {
    return false;
  }

  if (p.qk_dim < 8 || p.qk_dim > 128 || p.value_dim < 8 || p.value_dim > 128 ||
      p.qk_dim % 8 != 0 || p.value_dim % 8 != 0) {
    return false;
  }

  if (p.batch < 0 || p.batch > 65535 || p.query_heads <= 0 || p.query_heads > 65535 ||
      p.kv_heads <= 0 || p.kv_heads > 65535 || p.group <= 0 || p.group > p.query_heads ||
      p.query_heads != p.kv_heads * p.group) {
    return false;
  }

  if (p.prev_length < 0 || p.k_length < 0 || p.q_length < 0 || p.total_length < 0 ||
      p.prev_length > INT32_MAX || p.k_length > INT32_MAX || p.q_length > INT32_MAX ||
      p.total_length > INT32_MAX || p.total_length != p.prev_length + p.k_length || p.chunk <= 0) {
    return false;
  }

  if (p.q_length > p.total_length && p.total_length != 0) {
    return false;
  }

  if (!(p.scale > 0.f) || !std::isfinite(p.scale) || !std::isfinite(p.scale_log2)) {
    return false;
  }

  if ((p.row_lo == nullptr) != (p.row_hi == nullptr)) {
    return false;
  }

  if ((p.q_segment == nullptr) != (p.k_segment == nullptr)) {
    return false;
  }

  if (p.segment_exact != nullptr && p.q_segment == nullptr) {
    return false;
  }

  if (p.dq_accum != nullptr && !Aligned16(p.dq_accum)) {
    return false;
  }

  if (DqAccumNumFloats(p) < 0) return false;

  if (p.batch == 0) return true;

  if (p.q_length > 0 && (p.dq == nullptr || !Aligned16(p.dq))) {
    return false;
  }

  if (p.k_length > 0 &&
      (p.dk == nullptr || p.dv == nullptr || !Aligned16(p.dk) || !Aligned16(p.dv))) {
    return false;
  }

  if ((p.prev_length > 0) != (p.dprev_k != nullptr) ||
      (p.prev_length > 0) != (p.dprev_v != nullptr)) {
    return false;
  }

  if (!Aligned16(p.dprev_k) || !Aligned16(p.dprev_v)) {
    return false;
  }

  if (!lp.maps.packed_kv && p.prev_length % 128 != 0) {
    return false;
  }

  if (p.total_length > 0 && p.q_length > 0) {
    if (p.q.ptr == nullptr || p.dy == nullptr || p.lse_in == nullptr || p.delta == nullptr ||
        p.tile_bounds == nullptr) {
      return false;
    }

    if (p.k_length > 0 && (p.k.ptr == nullptr || p.v.ptr == nullptr)) {
      return false;
    }

    if (p.prev_length > 0 && (p.prev_k.ptr == nullptr || p.prev_v.ptr == nullptr)) {
      return false;
    }

    if (!Aligned16(p.q.ptr) || !Aligned16(p.dy) || !Aligned16(p.lse_in) || !Aligned16(p.delta)) {
      return false;
    }

    if (p.tile_count != (p.q_length + 63) / 64) {
      return false;
    }

    if (p.key_tile_range != nullptr && p.key_tile_count != (p.total_length + 63) / 64) {
      return false;
    }
  }

  if (lp.kv_ljf_order != nullptr && lp.kv_counter != nullptr) {
    const int64_t nkt = (p.total_length + 127) / 128;

    if (p.batch > 256 || p.kv_heads > 256 || nkt > 65536 ||
        nkt * p.batch * p.kv_heads > INT32_MAX) {
      return false;
    }

    if ((reinterpret_cast<uintptr_t>(lp.kv_counter) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(lp.kv_ljf_order) & 3u) != 0u) {
      return false;
    }
  }

  int device = 0;
  CheckCuda(cudaGetDevice(&device), "flash_sca fused 5mma: cudaGetDevice");
  const CachedDeviceCaps& caps = GetDeviceCaps(device);
  if (caps.major != 10 || caps.minor != 3) return false;
  return caps.smem_cap >= fused5mma::Plan::kSmemBytes;
}

template <class E>
bool LaunchUmmaBackwardFused5Mma(const UmmaLaunchParams& lp, cudaStream_t stream) {
  using Pl = fused5mma::Plan;

  const Params& p = lp.params;

  if (!CanLaunchUmmaBackwardFused5Mma<E>(lp)) return false;

  if (p.batch == 0 || p.total_length == 0) return true;

  if (p.q_length > 0 && p.dq_accum == nullptr) {
    return false;
  }

  int device = 0;
  fused5mma::CheckCuda(cudaGetDevice(&device), "flash_sca fused 5mma: cudaGetDevice");
  const fused5mma::CachedDeviceCaps& caps = fused5mma::GetDeviceCaps(device);

  const auto kernel = fused5mma::BackwardFused5MmaPersistKernel<E>;

  fused5mma::CheckCuda(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Pl::kSmemBytes),
      "flash_sca fused 5mma: cudaFuncSetAttribute");

  const int64_t nkt = (p.total_length + 127) / 128;
  const int64_t work = nkt * p.batch * p.kv_heads;

  const unsigned grid =
      static_cast<unsigned>(work < int64_t(caps.sms) ? work : int64_t(caps.sms));

  KvPipeLaunch launch{};
  launch.lp = lp;

  kernel<<<grid, fused5mma::kThreads, Pl::kSmemBytes, stream>>>(launch);

  fused5mma::CheckCuda(cudaGetLastError(), "flash_sca fused 5mma: persistent launch");

  fused5mma::Fused5MmaLaunchCount().fetch_add(1, std::memory_order_relaxed);

  InSituLaunchedKeyRows() = 128;

  return true;
}

}  // namespace xattn::ops::flash_sca_native::umma
