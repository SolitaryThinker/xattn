// H12: persistent BackwardKvR128 (included inside namespace kvr128 by umma_bwd_kv_r128.cuh).
//
// One CTA per SM fetches 128-key tiles (b, kv head, key tile) from kv_ljf_order (heaviest first)
// by atomicAdd on the per-call lp.kv_counter. Inside a tile the round loop is BackwardKvR128Kernel's: the same
// MMAs with the same operands in the same order, the same P / dS expressions, so dK / dV are its
// bits. What the persistent loop adds is the overlap at tile boundaries:
// - K/V of tile T+1 load into sk/sv as soon as the last dP of tile T completes (S and dP are the
//   only readers of K and V); the issuer commits kKvFree right behind that dP.
// - The pack warps drain dK/dV(T) (TMEM -> bf16 -> SMEM -> TMA) while S(T+1, 0) and dP(T+1, 0)
//   run in the free S/dP columns. dV/dK(T+1, 0) (accumulate = 0) wait p_full / ds_full of round
//   0 of T+1, which the pack warps arrive only after their drain loads.
// - The drain stages in the Q/dO stage of tile T's last round (free once dK(last) completed)
//   and arrives kStaged; the producer issues the TMA store of that stage and reloads it for
//   round last + 2 only after the store has read it.
// Rounds, stages and barrier phases count across tiles (r is global over the CTA's rounds).
// PRECONDITION: *lp.kv_counter == 0 at launch. The kernel never resets it; the worklist builder
// (BuildKeyRangeAndLjfKernel / BuildLjfWorklistsKernel, sca_dispatch.cu) zeroes it once per
// call, before this launch on the stream order. A second launch without that reset would claim
// only the sentinel and leave dK/dV unwritten.
// Bits do not depend on which CTA takes a tile: each tile has one owner and a fixed order.

// Compile switch read by LaunchUmmaBackwardKvR128PlainT (0: one CTA per tile, the old launch).
#ifndef XATTN_KV_R128_PERSIST
#define XATTN_KV_R128_PERSIST 1
#endif

// No CTA ever waits on another: each claims a tile from lp.kv_counter (zeroed each call by the
// worklist builder) and runs it to the end; the grid is min(tiles, SMs) at 1 CTA/SM.
static_assert(kStages == 2, "lastbits >> 1 (round r - 2 used this stage) assumes 2 stages");

struct PBars {
  static constexpr int kKvFree = Bars::kCount;      // sk/sv free: last dP of the tile (commit)
  // + (e & 1) for the e-th live tile: dK/dV drained into its stage (256 arrivals). Two barriers
  // so the producer can never be two phases behind on one: live tile e + 2 has a round with
  // index >= last(e) + 2, whose load the producer issues only after its wait for tile e.
  static constexpr int kStaged = kKvFree + 1;
  static constexpr int kTileFull = kStaged + 2;     // + slot (1 arrival, producer)
  static constexpr int kTileEmpty = kTileFull + 2;  // + slot (MMA warp + 8 pack warps)
  static constexpr int kCount = kTileEmpty + 2;
  static constexpr int kRingOff = 8 * kCount;  // ring of 2 x 8 int32 after the barriers
  static_assert(kRingOff + 2 * 32 <= 256, "barriers + ring fit Plan's 256-byte barrier area");
};

struct PTile {
  int32_t w, b, hk, kt, qf, ql, pad0, pad1;
};

template <typename E>
__global__ void __launch_bounds__(kThreads, 1) BackwardKvR128PersistKernel(
    const __grid_constant__ KvPipeLaunch L) {
  constexpr bool kComp = false;
  const UmmaLaunchParams& lp = L.lp;
  using Pl = Plan;
  using Br = Bars;
  using ColumnTable = Pl::Table;
  const Params& p = lp.params;
  extern __shared__ __align__(1024) unsigned char smem_raw[];
  unsigned char* const smem = smem_raw + ((1024u - (SmemAddr(smem_raw) & 1023u)) & 1023u);

  unsigned char* const sk = smem + Pl::kKOff;
  unsigned char* const sv = smem + Pl::kVOff;
  const uint32_t bar0 = SmemAddr(smem + Pl::kBarOff);
  uint32_t* const tmem_slot = reinterpret_cast<uint32_t*>(smem + Pl::kSlotOff);
  PTile* const ring = reinterpret_cast<PTile*>(smem + Pl::kBarOff + PBars::kRingOff);
  const uint32_t bar_k = bar0 + 8u * Br::kK;
  const uint32_t bar_v = bar0 + 8u * Br::kV;
  auto bar = [&](int i) { return bar0 + 8u * static_cast<uint32_t>(i); };

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t nt_total = p.total_length;
  const int64_t nkt = (nt_total + kKeyRows - 1) / kKeyRows;
  const int32_t total_work = static_cast<int32_t>(nkt * p.kv_heads * p.batch);

  if (tid == 0) {
    for (int i = 0; i < PBars::kCount; ++i) {
      int count = 1;
      if (i == Br::kPFull || i == Br::kDsFull || i == PBars::kStaged ||
          i == PBars::kStaged + 1) {
        count = kPackThreads;
      }
      if (i == PBars::kTileEmpty || i == PBars::kTileEmpty + 1) count = 1 + kPackWarps;
      MbarInit(bar(i), count);
    }
    MbarInitFence();
  }
  if (warp == 0) {
    TmemAlloc(Pl::kAllocCols, tmem_slot);
    TmemRelinquish();
  }
  TmemFenceBeforeSync();
  __syncthreads();
  TmemFenceAfterSync();

  const uint32_t tbase = *tmem_slot & 0x1FFu;
  const int elem_fmt = BwdTok<E>::kFormat;

  // Consumers' view of tile T (slot T & 1): wait, copy, release.
  auto take_tile = [&](uint32_t T) -> PTile {
    const int slot = static_cast<int>(T & 1u);
    MbarWait(bar(PBars::kTileFull + slot), (T >> 1) & 1u);
    const PTile t = ring[slot];
    __syncwarp();
    if (lane == 0) dvpipe::MbarArrive(bar(PBars::kTileEmpty + slot));
    return t;
  };

  if (warp == kProducerWarp) {
    // ---------------------------------------------------------------- scheduler + TMA producer
    if (lane == 0) {
      uint32_t r = 0, live = 0, lastbits = 0, staged_waits = 0;
      // Live tiles whose dK/dV the pack warps drain into the stage of their last round; the
      // producer stores each (TMA) before it reloads that stage for round last + 2.
      struct PendEpi {
        int32_t b, hk;
        int64_t kb;
        uint32_t st;
        bool tma, prev;
      };
      PendEpi pend[2];
      int npend = 0;
      auto store_epi = [&]() {
        const PendEpi e = pend[0];
        pend[0] = pend[1];
        --npend;
        MbarWait(bar(PBars::kStaged + static_cast<int>(staged_waits & 1u)),
                 (staged_waits >> 1) & 1u);
        ++staged_waits;
        if (e.tma) {
          const CUtensorMap* const dk_map = e.prev ? &lp.maps.dprev_k : &lp.maps.dk;
          const CUtensorMap* const dv_map = e.prev ? &lp.maps.dprev_v : &lp.maps.dv;
          const int tma_row0 = static_cast<int>(e.prev ? e.kb : (e.kb - p.prev_length));
          const uint32_t dk_sbase = SmemAddr(smem + e.st * Pl::kStageBytes);
          const uint32_t dv_sbase = dk_sbase + Pl::kQBytes;
#pragma unroll
          for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int rr = 0; rr < kKeyRows; rr += kTmaRows) {
              TmaStoreAtom(dk_map, dk_sbase + static_cast<uint32_t>(s * Pl::kSlabBytes + rr * 128),
                           s * 64, e.hk, tma_row0 + rr, e.b);
              TmaStoreAtom(dv_map, dv_sbase + static_cast<uint32_t>(s * Pl::kSlabBytes + rr * 128),
                           s * 64, e.hk, tma_row0 + rr, e.b);
            }
          }
          TmaStoreCommit();
          TmaStoreWaitRead();
        }
      };
      for (uint32_t T = 0;; ++T) {
        const int slot = static_cast<int>(T & 1u);
        if (T >= 2) MbarWait(bar(PBars::kTileEmpty + slot), ((T - 2) >> 1) & 1u);
        PTile t{};
        t.w = static_cast<int32_t>(atomicAdd(lp.kv_counter, 1u));
        int64_t b = 0, hk = 0, kt = 0, qf = 1, ql = 0;
        if (t.w < total_work) {
          const uint32_t packed = static_cast<uint32_t>(lp.kv_ljf_order[t.w]);
          b = static_cast<int64_t>(packed >> 24);
          hk = static_cast<int64_t>((packed >> 16) & 0xffu);
          kt = static_cast<int64_t>(packed & 0xffffu);
          QueryTileEnvelope<kKeyRows>(p, b, kt, kt * kKeyRows, kt * kKeyRows + kKeyRows - 1, &qf,
                                      &ql);
        }
        t.b = static_cast<int32_t>(b);
        t.hk = static_cast<int32_t>(hk);
        t.kt = static_cast<int32_t>(kt);
        t.qf = static_cast<int32_t>(qf);
        t.ql = static_cast<int32_t>(ql);
        ring[slot] = t;
        dvpipe::MbarArrive(bar(PBars::kTileFull + slot));
        if (t.w >= total_work) {
          while (npend > 0) store_epi();
          break;
        }
        const int64_t kb = kt * kKeyRows;
        const int64_t ke = kb + kKeyRows;
        dkpipe::Round c;
        dkpipe::FirstRound(p, b, kb, ke, qf, ql, &c);
        if (c.t > ql) continue;  // no rounds: zeros from registers, no loads
        if (live > 0) MbarWait(bar(PBars::kKvFree), (live - 1) & 1u);
        {
          const CUtensorMap* kmap;
          const CUtensorMap* vmap;
          int row0;
          ResolveKeyMap(lp, kb, &kmap, &vmap, &row0);
          MbarArriveExpectTx(bar_k, Pl::kKBytes);
#pragma unroll
          for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int rr = 0; rr < kKeyRows; rr += kTmaRows) {
              TmaLoad4D(sk + s * Pl::kSlabBytes + rr * 128, kmap, bar_k, s * 64,
                        static_cast<int>(hk), row0 + rr, static_cast<int>(b));
            }
          }
          MbarArriveExpectTx(bar_v, Pl::kVBytes);
#pragma unroll
          for (int s = 0; s < 2; ++s) {
#pragma unroll
            for (int rr = 0; rr < kKeyRows; rr += kTmaRows) {
              TmaLoad4D(sv + s * Pl::kSlabBytes + rr * 128, vmap, bar_v, s * 64,
                        static_cast<int>(hk), row0 + rr, static_cast<int>(b));
            }
          }
        }
        ++live;
        while (c.t <= ql) {
          const uint32_t st = r % kStages;
          unsigned char* const qs = smem + st * Pl::kStageBytes;
          unsigned char* const gs = qs + Pl::kQBytes;
          const uint32_t blq = bar(Br::kLdQ + st);
          const uint32_t blg = bar(Br::kLdG + st);
          const int hq = static_cast<int>(hk * p.group + c.gh);
          const int i0 = static_cast<int>(c.t * kBwdQueryRows);
          auto load_q = [&]() {
            MbarArriveExpectTx(blq, Pl::kQBytes);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
#pragma unroll
              for (int rr = 0; rr < kRoundQueries; rr += kTmaRows) {
                TmaLoad4D(qs + s * Pl::kSlabBytes + rr * 128, &lp.maps.q, blq, s * 64, hq, i0 + rr,
                          static_cast<int>(b));
              }
            }
          };
          auto load_g = [&]() {
            MbarArriveExpectTx(blg, Pl::kGBytes);
#pragma unroll
            for (int s = 0; s < 2; ++s) {
#pragma unroll
              for (int rr = 0; rr < kRoundQueries; rr += kTmaRows) {
                TmaLoad4D(gs + s * Pl::kSlabBytes + rr * 128, &lp.maps.dy, blg, s * 64, hq,
                          i0 + rr, static_cast<int>(b));
              }
            }
          };
          if (r < static_cast<uint32_t>(kStages)) {
            load_q();
            load_g();
          } else {
            const uint32_t prev_ph = ((r - kStages) / kStages) & 1u;
            MbarWait(bar(Br::kDvDone + st), prev_ph);
            if ((lastbits >> 1) & 1u) {
              // Round r - 2 closed a tile whose dK/dV are drained into this stage.
              store_epi();
            }
            load_g();
            MbarWait(bar(Br::kAcc + st), prev_ph);
            load_q();
          }
          dkpipe::Round n = c;
          NextR<kComp>(p, b, kb, ke, ql, &n);
          lastbits = (lastbits << 1) | (n.t > ql ? 1u : 0u);
          if (n.t > ql) {
            const bool up = (ke <= p.prev_length) && lp.maps.has_dprev_kv_map;
            const bool uc = (kb >= p.prev_length) && lp.maps.has_dkv_map;
            pend[npend++] = PendEpi{static_cast<int32_t>(b), static_cast<int32_t>(hk), kb, st,
                                    up || uc, up};
          }
          ++r;
          c = n;
        }
      }
    }
    __syncwarp();
  } else if (warp == kMmaWarp) {
    // ---------------------------------------------------------------- MMA issuer
    const uint32_t s_idesc = MakeInstrDesc(elem_fmt, kKeyRows, kRoundQueries, 0, 0);
    const uint32_t v_idesc = MakeInstrDesc(elem_fmt, kKeyRows, 128, 0, 1);
    const uint32_t k_idesc = MakeInstrDesc(elem_fmt, kKeyRows, 128, 0, 1);
    constexpr uint32_t kSlabLbo = static_cast<uint32_t>(Pl::kSlabBytes / 16);
    static_assert(kSlabLbo < (1u << 14), "LBO field");
    const uint32_t s_base = SmemAddr(smem);
    const uint64_t k_desc0 = MakeSmemDesc(SmemAddr(sk)).value;
    const uint64_t v_desc0 = MakeSmemDesc(SmemAddr(sv)).value;
    const uint64_t q_desc0 = MakeSmemDesc(s_base).value;
    const uint64_t g_desc0 = MakeSmemDesc(s_base + Pl::kQBytes).value;
    const uint64_t dk_q_desc0 = MakeSmemDesc(s_base, kSlabLbo, 64).value;
    const uint64_t dv_g_desc0 = MakeSmemDesc(s_base + Pl::kQBytes, kSlabLbo, 64).value;
    auto issue_s_raw = [&](uint32_t r) {
      const uint64_t qs = q_desc0 + static_cast<uint64_t>((r % kStages) * (Pl::kStageBytes >> 4));
#pragma unroll
      for (int kk = 0; kk < 128 / 16; ++kk) {
        const uint64_t off =
            static_cast<uint64_t>(((kk >> 2) * Pl::kSlabBytes + (kk & 3) * 32) >> 4);
        MmaSsRaw(tbase + Pl::kSCol, k_desc0 + off, qs + off, s_idesc, kk == 0 ? 0u : 1u);
      }
    };
    auto issue_dp_raw = [&](uint32_t r) {
      const uint64_t gs = g_desc0 + static_cast<uint64_t>((r % kStages) * (Pl::kStageBytes >> 4));
#pragma unroll
      for (int kk = 0; kk < 128 / 16; ++kk) {
        const uint64_t off =
            static_cast<uint64_t>(((kk >> 2) * Pl::kSlabBytes + (kk & 3) * 32) >> 4);
        MmaSsRaw(tbase + Pl::kdPCol, v_desc0 + off, gs + off, s_idesc, kk == 0 ? 0u : 1u);
      }
    };
    auto issue_dv_raw = [&](uint32_t r, bool first) {
      const uint64_t gs =
          dv_g_desc0 + static_cast<uint64_t>((r % kStages) * (Pl::kStageBytes >> 4));
#pragma unroll
      for (int kl = 0; kl < kSteps; ++kl) {
        MmaTsRaw(tbase + Pl::kdVCol, tbase + PackedCol(Pl::kSCol, kl),
                 gs + static_cast<uint64_t>((kl * 16 * 128) >> 4), v_idesc,
                 (first && kl == 0) ? 0u : 1u);
      }
    };
    auto issue_dk_raw = [&](uint32_t r, bool first) {
      const uint64_t qs =
          dk_q_desc0 + static_cast<uint64_t>((r % kStages) * (Pl::kStageBytes >> 4));
#pragma unroll
      for (int kl = 0; kl < kSteps; ++kl) {
        MmaTsRaw(tbase + Pl::kdKCol, tbase + PackedCol(Pl::kdPCol, kl),
                 qs + static_cast<uint64_t>((kl * 16 * 128) >> 4), k_idesc,
                 (first && kl == 0) ? 0u : 1u);
      }
    };
    uint32_t r = 0, live = 0;
    for (uint32_t T = 0;; ++T) {
      const PTile t = take_tile(T);
      if (t.w >= total_work) break;
      const int64_t b = t.b, kb = static_cast<int64_t>(t.kt) * kKeyRows, ke = kb + kKeyRows;
      const int64_t ql = t.ql;
      dkpipe::Round c;
      dkpipe::FirstRound(p, b, kb, ke, t.qf, ql, &c);
      if (c.t > ql) continue;
      const uint32_t r0 = r;
      const uint32_t kv_ph = live & 1u;
      ++live;
      MbarWait(bar_k, kv_ph);
      MbarWait(bar(Br::kLdQ + r % kStages), (r / kStages) & 1u);
      TmemFenceAfterSync();
      __syncwarp();
      if (ElectOne()) {
        issue_s_raw(r);
        MmaCommitRaw(bar(Br::kSFull));
      }
      __syncwarp();
      MbarWait(bar_v, kv_ph);
      MbarWait(bar(Br::kLdG + r % kStages), (r / kStages) & 1u);
      TmemFenceAfterSync();
      {
        dkpipe::Round n0 = c;
        NextR<kComp>(p, b, kb, ke, ql, &n0);
        const bool single = n0.t > ql;
        __syncwarp();
        if (ElectOne()) {
          issue_dp_raw(r);
          MmaCommitRaw(bar(Br::kDpFull));
          if (single) MmaCommitRaw(bar(PBars::kKvFree));
        }
        __syncwarp();
      }
      for (;;) {
        dkpipe::Round n = c;
        NextR<kComp>(p, b, kb, ke, ql, &n);
        const bool more = n.t <= ql;
        const uint32_t r1 = r + 1;
        MbarWait(bar(Br::kPFull), r & 1u);
        TmemFenceAfterSync();
        __syncwarp();
        if (ElectOne()) {
          issue_dv_raw(r, r == r0);
          MmaCommitRaw(bar(Br::kDvDone + r % kStages));
        }
        __syncwarp();
        if (more) {
          MbarWait(bar(Br::kLdQ + r1 % kStages), (r1 / kStages) & 1u);
          TmemFenceAfterSync();
          __syncwarp();
          if (ElectOne()) {
            issue_s_raw(r1);  // over P^T(r): ordered behind dV(r) by this one issuer
            MmaCommitRaw(bar(Br::kSFull));
          }
          __syncwarp();
        }
        MbarWait(bar(Br::kDsFull), r & 1u);
        TmemFenceAfterSync();
        __syncwarp();
        if (ElectOne()) {
          issue_dk_raw(r, r == r0);
          MmaCommitRaw(bar(Br::kAcc + r % kStages));
        }
        __syncwarp();
        if (!more) {
          ++r;
          break;
        }
        dkpipe::Round n2 = n;
        NextR<kComp>(p, b, kb, ke, ql, &n2);
        const bool last_dp = n2.t > ql;
        MbarWait(bar(Br::kLdG + r1 % kStages), (r1 / kStages) & 1u);
        TmemFenceAfterSync();
        __syncwarp();
        if (ElectOne()) {
          issue_dp_raw(r1);  // over dS^T(r): ordered behind dK(r)
          MmaCommitRaw(bar(Br::kDpFull));
          if (last_dp) MmaCommitRaw(bar(PBars::kKvFree));
        }
        __syncwarp();
        c = n;
        ++r;
      }
    }
    __syncwarp();
  } else if (warp < kPackWarps) {
    // ---------------------------------------------------------------- pack warps 0..7
    const int w4 = warp & 3;
    const int ch = warp >> 2;
    const uint32_t lane_base = static_cast<uint32_t>(32 * w4) << 16;
    unsigned char* const tb = smem + Pl::kMetaOff;
    const bool is_k = (ch == 0);
    const int64_t width = is_k ? p.qk_dim : p.value_dim;
    const float mul = is_k ? p.scale : 1.f;
    const uint32_t acc_col = is_k ? Pl::kdKCol : Pl::kdVCol;
    uint32_t r = 0;
    uint32_t staged = 0;  // live tiles drained so far (selects kStaged + (staged & 1))
    for (uint32_t T = 0;; ++T) {
      const PTile t = take_tile(T);
      if (t.w >= total_work) break;
      const int64_t b = t.b, hk = t.hk;
      const int64_t kb = static_cast<int64_t>(t.kt) * kKeyRows, ke = kb + kKeyRows;
      const int64_t ql = t.ql;
      const bool seg = detail::SegmentTest(p, b);
      const int64_t j = kb + w4 * 32 + lane;
      const int64_t ks = (seg && j < nt_total) ? p.k_segment[b * nt_total + j] : 0;
      const int32_t j32 = static_cast<int32_t>(j);
      dkpipe::Round c;
      dkpipe::FirstRound(p, b, kb, ke, t.qf, ql, &c);
      RoundStat cm_st;
      RoundBounds cm_bd;
      int64_t loaded_bnd_t = -1;
      int64_t vm_cached_t = -1;
      uint32_t vm[2] = {0xffffffffu, 0xffffffffu};
      if (c.t <= ql && tid < kRoundQueries) {
        cm_st = LoadRoundStat<kComp>(L, b, hk, c, c.t * kBwdQueryRows + tid);
        const bool full0 = !seg && FullTile(c.m, kb, ke);
        if (!full0) {
          cm_bd = LoadRoundBounds<kComp>(L, b, c, c.t * kBwdQueryRows + tid, seg);
          loaded_bnd_t = c.t;
        }
      }
      auto compute_vm = [&](int o) -> uint32_t {
        const int32_t* const lo = reinterpret_cast<const int32_t*>(tb + ColumnTable::kLo) + o;
        const int32_t* const hi = reinterpret_cast<const int32_t*>(tb + ColumnTable::kHi) + o;
        const int64_t* const sg = reinterpret_cast<const int64_t*>(tb + ColumnTable::kSg) + o;
        uint32_t mask = 0u;
#pragma unroll
        for (int q = 0; q < pt::kBlock / 4; ++q) {
          const int4 LO = *reinterpret_cast<const int4*>(lo + 4 * q);
          const int4 HI = *reinterpret_cast<const int4*>(hi + 4 * q);
          const int32_t lov[4] = {LO.x, LO.y, LO.z, LO.w};
          const int32_t hiv[4] = {HI.x, HI.y, HI.z, HI.w};
          int64_t sv4[4] = {0, 0, 0, 0};
          if (seg) {
            const longlong2 A = *reinterpret_cast<const longlong2*>(sg + 4 * q);
            const longlong2 B = *reinterpret_cast<const longlong2*>(sg + 4 * q + 2);
            sv4[0] = A.x;
            sv4[1] = A.y;
            sv4[2] = B.x;
            sv4[3] = B.y;
          }
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            bool v = (j32 >= lov[e]) && (j32 <= hiv[e]);
            if (seg) v = v && (ks == sv4[e]);
            if (v) mask |= (1u << (4 * q + e));
          }
        }
        return mask;
      };
      const uint32_t r0 = r;
      while (c.t <= ql) {
        dkpipe::Round n = c;
        NextR<kComp>(p, b, kb, ke, ql, &n);
        const bool full = !seg && FullTile(c.m, kb, ke);
        const bool need_vm = !full && (c.t != vm_cached_t);
        const uint32_t buf = r & 1u;
        if (tid < kRoundQueries) {
          const int o = static_cast<int>(2u * buf) * kvpipe::kRoundQueries + tid;
          reinterpret_cast<float*>(tb + ColumnTable::kL2)[o] = cm_st.nlse2;
          reinterpret_cast<float*>(tb + ColumnTable::kDl)[o] = cm_st.delta;
          if (need_vm) {
            reinterpret_cast<int32_t*>(tb + ColumnTable::kLo)[o] = cm_bd.lo;
            reinterpret_cast<int32_t*>(tb + ColumnTable::kHi)[o] = cm_bd.hi;
            if (seg) reinterpret_cast<int64_t*>(tb + ColumnTable::kSg)[o] = cm_bd.seg;
          }
        }
        dvpipe::PackBarrierSync();
        if (n.t <= ql && tid < kRoundQueries) {
          cm_st = LoadRoundStat<kComp>(L, b, hk, n, n.t * kBwdQueryRows + tid);
          const bool next_full = !seg && FullTile(n.m, kb, ke);
          if (!next_full && n.t != loaded_bnd_t) {
            cm_bd = LoadRoundBounds<kComp>(L, b, n, n.t * kBwdQueryRows + tid, seg);
            loaded_bnd_t = n.t;
          }
        }
        const int obase = static_cast<int>(2u * buf) * kvpipe::kRoundQueries + 64 * ch;
        if (need_vm) {
          vm[0] = compute_vm(obase);
          vm[1] = compute_vm(obase + 32);
          vm_cached_t = c.t;
        }
        float pe[2][pt::kBlock];
        MbarWait(bar(Br::kSFull), r & 1u);
        TmemFenceAfterSync();
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int c0 = 64 * ch + 32 * blk;
          const uint32_t scol = tbase + Pl::kSCol + c0;
          if (!full && __all_sync(0xffffffffu, vm[blk] == 0u)) {
            uint32_t z[pt::kBlock / 2];
#pragma unroll
            for (int i = 0; i < pt::kBlock / 2; ++i) z[i] = 0u;
            dkpipe::TmemStore16(lane_base | scol, z);
            continue;
          }
          TmemLoad32(lane_base | scol, pe[blk]);
          TmemWaitLd();
          const float* const nl2 =
              reinterpret_cast<const float*>(tb + ColumnTable::kL2) + obase + 32 * blk;
          uint32_t pv[pt::kBlock / 2];
          if (full || __all_sync(0xffffffffu, vm[blk] == 0xffffffffu)) {
            PStageFullInPlace<E>(pe[blk], nl2, p.scale_log2, pv);
          } else {
            PStageVmInPlace<E>(pe[blk], nl2, vm[blk], p.scale_log2, pv);
          }
          dkpipe::TmemStore16(lane_base | scol, pv);
        }
        TmemWaitSt();
        TmemFenceBeforeSync();
        dvpipe::MbarArrive(bar(Br::kPFull));
        MbarWait(bar(Br::kDpFull), r & 1u);
        TmemFenceAfterSync();
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
          const int c0 = 64 * ch + 32 * blk;
          const uint32_t dcol = tbase + Pl::kdPCol + c0;
          if (!full && __all_sync(0xffffffffu, vm[blk] == 0u)) {
            uint32_t z[pt::kBlock / 2];
#pragma unroll
            for (int i = 0; i < pt::kBlock / 2; ++i) z[i] = 0u;
            dkpipe::TmemStore16(lane_base | dcol, z);
            continue;
          }
          float dp[pt::kBlock];
          TmemLoad32(lane_base | dcol, dp);
          TmemWaitLd();
          const float* const dl =
              reinterpret_cast<const float*>(tb + ColumnTable::kDl) + obase + 32 * blk;
          uint32_t dsv[pt::kBlock / 2];
          if (full || __all_sync(0xffffffffu, vm[blk] == 0xffffffffu)) {
            DsStage<E, false>(pe[blk], dp, dl, 0xffffffffu, dsv);
          } else {
            DsStage<E, true>(pe[blk], dp, dl, vm[blk], dsv);
          }
          dkpipe::TmemStore16(lane_base | dcol, dsv);
        }
        TmemWaitSt();
        TmemFenceBeforeSync();
        dvpipe::MbarArrive(bar(Br::kDsFull));
        ++r;
        c = n;
      }
      const bool any = r > r0;

      // ---------------------------------------------------------------- epilogue of this tile
      const bool use_prev_tma = (ke <= p.prev_length) && lp.maps.has_dprev_kv_map;
      const bool use_curr_tma = (kb >= p.prev_length) && lp.maps.has_dkv_map;
      if (any) {
        const uint32_t last = r - 1;
        MbarWait(bar(Br::kAcc + last % kStages), (last / kStages) & 1u);
        TmemFenceAfterSync();
      }
      const int staged_bar = PBars::kStaged + static_cast<int>(staged & 1u);
      if (any) ++staged;
      if (any && (use_prev_tma || use_curr_tma)) {
        // Stage in the Q (dK) / dO (dV) halves of the last round's stage: dK(last) completed.
        unsigned char* const st_base = smem + ((r - 1) % kStages) * Pl::kStageBytes;
        unsigned char* const s_out = st_base + (is_k ? 0 : Pl::kQBytes);
        const int krow = w4 * 32 + lane;
        const int swz = krow & 7;
        const float2 mul2 = make_float2(mul, mul);
#pragma unroll
        for (int cc = 0; cc < 128; cc += 32) {
          float v[32];
          TmemLoad32(lane_base | (tbase + acc_col + cc), v);
          TmemWaitLd();
          if (j < nt_total) {
            uint4* const chunks =
                reinterpret_cast<uint4*>(s_out + (cc >> 6) * Pl::kSlabBytes + krow * 128);
            const int chunk0 = (cc & 63) >> 3;
            union {
              uint4 u4[4];
              uint32_t w[16];
            } pk;
#pragma unroll
            for (int x = 0; x < 16; ++x) {
              const float2 m = pt::MulX2(make_float2(v[2 * x], v[2 * x + 1]), mul2);
              pk.w[x] = pt::Pack2Fast<E>::Of(m.x, m.y);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) chunks[(chunk0 + i) ^ swz] = pk.u4[i];
          }
        }
        TmemFenceBeforeSync();
        FenceProxyAsyncShared();
        // The producer issues the TMA store of this stage (and reloads it after the read).
        dvpipe::MbarArrive(bar(staged_bar));
      } else {
        void* row_out = nullptr;
        if (j < p.prev_length) {
          row_out = KeyGradRow<E, false>(is_k ? p.dprev_k : p.dprev_v,
                                         (b * p.prev_length + j) * p.kv_heads + hk, width);
        } else if (j >= p.prev_length && j < nt_total) {
          const int64_t lk = j - p.prev_length;
          row_out = KeyGradRow<E, false>(is_k ? p.dk : p.dv,
                                         (b * p.k_length + lk) * p.kv_heads + hk, width);
        }
        for (int cc = 0; cc < 128; cc += 32) {
          float v[32];
          if (any) {
            TmemLoad32(lane_base | (tbase + acc_col + cc), v);
            TmemWaitLd();
          } else {
#pragma unroll
            for (int x = 0; x < 32; ++x) v[x] = 0.f;
          }
          if (row_out != nullptr) StoreKeyGrad32<E, false>(row_out, cc, width, v, mul);
        }
        if (any) {
          TmemFenceBeforeSync();
          // Nothing staged: the producer counts one kStaged phase per live tile all the same.
          dvpipe::MbarArrive(bar(staged_bar));
        }
      }
    }
  }

  TmemFenceBeforeSync();
  __syncthreads();
  TmemFenceAfterSync();
  if (warp == 0) TmemDealloc(tbase, Pl::kAllocCols);
}

// Wave 1, Unit 1B: persistent R128 with pack-owned gradient stores (StreamPlan,
// 231,424 B) and optional early publication of the two 64-query reduction halves
// (64*half + 32*ch).
//
// Included inside namespace xattn::ops::flash_sca_native::umma::kvr128.

struct StreamPlan : Plan {
  static constexpr int kCtrlOff = Plan::kBarOff;
  static constexpr int kMetaOff = kCtrlOff + 1024;

  static constexpr int kEpiKOff = kMetaOff;
  static constexpr int kEpiVOff = kEpiKOff + kSlabBytes;
  static constexpr int kBodyEnd = kEpiVOff + kSlabBytes;
  static constexpr int kEnd = kBodyEnd;
  static constexpr int kSmemBytes = kBodyEnd + 1024;

  static_assert(Plan::kSmemBytes == 204800);
  static_assert(kSlabBytes == 16384);
  static_assert(kCtrlOff == 196608);
  static_assert(Plan::kRedOff + 32 == 196912);
  static_assert(kMetaOff >= Plan::kRedOff + 32);
  static_assert(kMetaOff == 197632);
  static_assert(Table::kBytes <= kSlabBytes);
  static_assert(kEpiKOff == 197632);
  static_assert(kEpiVOff == 214016);
  static_assert(kBodyEnd == 230400);
  static_assert(kEpiKOff % 1024 == 0);
  static_assert(kEpiVOff % 1024 == 0);
  static_assert(kSmemBytes == 231424);
  static_assert(kSmemBytes <= 232448);
};

struct PBarsV2 : Bars {
  static constexpr int kPFullLo = Bars::kPFull;
  static constexpr int kDsFullLo = Bars::kDsFull;

  static constexpr int kKvFree = Bars::kCount;
  static constexpr int kPFullHi = kKvFree + 1;
  static constexpr int kDsFullHi = kPFullHi + 1;

  static constexpr int kTileFull = kDsFullHi + 1;
  static constexpr int kTileEmpty = kTileFull + 2;
  static constexpr int kCount = kTileEmpty + 2;
  static constexpr int kRingOff = 8 * kCount;

  static_assert(kK == 0);
  static_assert(kV == 1);
  static_assert(kLdQ == 2);
  static_assert(kLdG == 4);
  static_assert(kSFull == 6);
  static_assert(kPFullLo == 7);
  static_assert(kDpFull == 8);
  static_assert(kDsFullLo == 9);
  static_assert(kDvDone == 10);
  static_assert(kAcc == 12);
  static_assert(kKvFree == 14);
  static_assert(kPFullHi == 15);
  static_assert(kDsFullHi == 16);
  static_assert(kTileFull == 17);
  static_assert(kTileEmpty == 19);
  static_assert(kCount == 21);
  static_assert(kRingOff == 168);
  static_assert(sizeof(PTile) == 32);
  static_assert(kRingOff + 2 * sizeof(PTile) <= 256);
  static_assert(kRingOff % alignof(PTile) == 0);
  static_assert(StreamPlan::kBarOff % alignof(PTile) == 0);
};

static_assert(kStages == 2);
static_assert(kSteps == 8);
static_assert(kKeyRows == 128);
static_assert(kRoundQueries == 128);
static_assert(2 * kvpipe::kRoundQueries == kRoundQueries);
static_assert(kTmaRows == 64);
static_assert(pt::kBlock == 32);
static_assert(kPackWarps == 8);
static_assert(kPackThreads == 256);
static_assert(kProducerWarp == 8);
static_assert(kMmaWarp == 9);
static_assert(kThreads == 320);

__device__ __forceinline__ void EpiGroupSync(int ch) {
  if (ch == 0) {
    asm volatile("bar.sync 2, 128;" ::: "memory");
  } else {
    asm volatile("bar.sync 3, 128;" ::: "memory");
  }
}

// Drain one 128-row x 64-feature accumulator slab.
//
// acc_col already includes the TMEM allocation base and the feature
// offset of this slab. Both 32-feature fragments use the same 16 KiB
// shared-memory destination.
template <typename E>
__device__ __forceinline__ void Pack64ToSw128(unsigned char* dst, uint32_t lane_base,
                                              uint32_t acc_col, int krow, bool valid, float mul) {
  const int swz = krow & 7;
  const float2 mul2 = make_float2(mul, mul);

#pragma unroll
  for (int cc = 0; cc < 64; cc += 32) {
    float v[32];
    TmemLoad32(lane_base | (acc_col + static_cast<uint32_t>(cc)), v);
    TmemWaitLd();

    if (valid) {
      uint4* const chunks = reinterpret_cast<uint4*>(dst + krow * 128);
      const int chunk0 = cc >> 3;

#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int x = 8 * i;

        const float2 m0 = pt::MulX2(make_float2(v[x + 0], v[x + 1]), mul2);
        const float2 m1 = pt::MulX2(make_float2(v[x + 2], v[x + 3]), mul2);
        const float2 m2 = pt::MulX2(make_float2(v[x + 4], v[x + 5]), mul2);
        const float2 m3 = pt::MulX2(make_float2(v[x + 6], v[x + 7]), mul2);

        chunks[(chunk0 + i) ^ swz] =
            make_uint4(pt::Pack2Fast<E>::Of(m0.x, m0.y), pt::Pack2Fast<E>::Of(m1.x, m1.y),
                       pt::Pack2Fast<E>::Of(m2.x, m2.y), pt::Pack2Fast<E>::Of(m3.x, m3.y));
      }
    }
  }
}

// Four consecutive K16 operations. The source includes tbase.
// Only the first K16 operation of a tile clears its accumulator.
template <int Half>
__device__ __forceinline__ void IssueGradientHalf(uint32_t dst, uint32_t src, uint64_t bdesc,
                                                  uint32_t idesc, bool first) {
  static_assert(Half == 0 || Half == 1);
  constexpr int kBase = 4 * Half;

#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int kl = kBase + k;

    MmaTsRaw(dst, PackedCol(static_cast<int>(src), kl), bdesc + static_cast<uint64_t>(kl * 128),
             idesc, (first && kl == 0) ? 0u : 1u);
  }
}

// Both modes retain the same eight-operation accumulation chain.
//
// In whole-operand mode the two fragments execute consecutively under
// one publication wait. In early-half mode the same elected lane issues
// the low fragment, waits with its warp, then issues the high fragment.
// The completion commit follows the high fragment in both modes.
template <bool kEarlyHalf>
__device__ __forceinline__ void IssueGradientV2(uint32_t dst, uint32_t src, uint64_t bdesc,
                                                uint32_t idesc, bool first, uint32_t phase,
                                                uint32_t ready_lo, uint32_t ready_hi,
                                                uint32_t done) {
  MbarWait(ready_lo, phase);
  TmemFenceAfterSync();
  __syncwarp();

  const bool issuer = ElectOne();

  if constexpr (kEarlyHalf) {
    if (issuer) {
      IssueGradientHalf<0>(dst, src, bdesc, idesc, first);
    }
    __syncwarp();

    MbarWait(ready_hi, phase);
    TmemFenceAfterSync();
    __syncwarp();
  }

  if (issuer) {
    if constexpr (!kEarlyHalf) {
      IssueGradientHalf<0>(dst, src, bdesc, idesc, first);
    }

    IssueGradientHalf<1>(dst, src, bdesc, idesc, first);
    MmaCommitRaw(done);
  }

  __syncwarp();
}

// All four input matrices use four 64-row x 64-feature TMA boxes.
template <int Bytes>
__device__ __forceinline__ void LoadMatrix128V2(unsigned char* dst, const CUtensorMap* map,
                                                uint32_t ready, int h, int row0, int b) {
  static_assert(Bytes == 2 * StreamPlan::kSlabBytes);

  MbarArriveExpectTx(ready, Bytes);

#pragma unroll
  for (int s = 0; s < 2; ++s) {
#pragma unroll
    for (int rr = 0; rr < kKeyRows; rr += kTmaRows) {
      TmaLoad4D(dst + s * StreamPlan::kSlabBytes + rr * 128, map, ready, s * 64, h, row0 + rr, b);
    }
  }
}

__device__ __forceinline__ void PublishPackedV2(uint32_t ready) {
  TmemWaitSt();
  TmemFenceBeforeSync();
  dvpipe::MbarArrive(ready);
}

// Return the warp-uniform empty decision. The matching dS block uses
// this exact decision so that a skipped P load cannot expose an
// uninitialized probability fragment.
template <typename E>
__device__ __forceinline__ bool PackP32V2(uint32_t addr, float (&pe)[pt::kBlock], const float* nl2,
                                          uint32_t vm, bool full, float scale_log2) {
  uint32_t packed[pt::kBlock / 2];
  const bool empty = !full && __all_sync(0xffffffffu, vm == 0u);

  if (empty) {
#pragma unroll
    for (int i = 0; i < pt::kBlock / 2; ++i) {
      packed[i] = 0u;
    }
  } else {
    TmemLoad32(addr, pe);
    TmemWaitLd();

    if (full || __all_sync(0xffffffffu, vm == 0xffffffffu)) {
      PStageFullInPlace<E>(pe, nl2, scale_log2, packed);
    } else {
      PStageVmInPlace<E>(pe, nl2, vm, scale_log2, packed);
    }
  }

  dkpipe::TmemStore16(addr, packed);
  return empty;
}

template <typename E>
__device__ __forceinline__ void PackDs32V2(uint32_t addr, const float (&pe)[pt::kBlock],
                                           const float* dl, uint32_t vm, bool full, bool empty) {
  uint32_t packed[pt::kBlock / 2];

  if (empty) {
#pragma unroll
    for (int i = 0; i < pt::kBlock / 2; ++i) {
      packed[i] = 0u;
    }
  } else {
    float dp[pt::kBlock];

    TmemLoad32(addr, dp);
    TmemWaitLd();

    if (full || __all_sync(0xffffffffu, vm == 0xffffffffu)) {
      DsStage<E, false>(pe, dp, dl, 0xffffffffu, packed);
    } else {
      DsStage<E, true>(pe, dp, dl, vm, packed);
    }
  }

  dkpipe::TmemStore16(addr, packed);
}

template <typename E, bool kEarlyHalf>
__global__ void __launch_bounds__(kThreads, 1)
    BackwardKvR128PersistV2Kernel(const __grid_constant__ KvPipeLaunch L) {
  constexpr bool kComp = false;

  using Pl = StreamPlan;
  using Br = PBarsV2;
  using ColumnTable = Pl::Table;

  const UmmaLaunchParams& lp = L.lp;
  const Params& p = lp.params;

  extern __shared__ __align__(1024) unsigned char smem_raw[];

  unsigned char* const smem = smem_raw + ((1024u - (SmemAddr(smem_raw) & 1023u)) & 1023u);

  unsigned char* const sk = smem + Pl::kKOff;
  unsigned char* const sv = smem + Pl::kVOff;

  const uint32_t bar0 = SmemAddr(smem + Pl::kBarOff);

  uint32_t* const tmem_slot = reinterpret_cast<uint32_t*>(smem + Pl::kSlotOff);

  PTile* const ring = reinterpret_cast<PTile*>(smem + Pl::kBarOff + Br::kRingOff);

  auto bar = [&](int i) { return bar0 + 8u * static_cast<uint32_t>(i); };

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int64_t nt_total = p.total_length;
  const int64_t nkt = (nt_total + kKeyRows - 1) / kKeyRows;
  const int32_t total_work = static_cast<int32_t>(nkt * p.kv_heads * p.batch);

  // ---------------------------------------------------------------
  // CTA-local mbarriers, descriptor ring and TMEM allocation.
  // ---------------------------------------------------------------
  if (tid == 0) {
    for (int i = 0; i < Br::kCount; ++i) {
      int count = 1;

      if (i == Br::kPFullLo || i == Br::kPFullHi || i == Br::kDsFullLo || i == Br::kDsFullHi) {
        count = kPackThreads;
      } else if (i == Br::kTileEmpty || i == Br::kTileEmpty + 1) {
        count = 1 + kPackWarps;
      }

      MbarInit(bar(i), count);
    }

    MbarInitFence();
  }

  if (warp == 0) {
    TmemAlloc(Pl::kAllocCols, tmem_slot);
    TmemRelinquish();
  }

  TmemFenceBeforeSync();
  __syncthreads();
  TmemFenceAfterSync();

  const uint32_t tbase = *tmem_slot & 0x1ffu;

  // The consumer copies its descriptor into private state before
  // releasing the slot. One release per consumer warp, including
  // empty descriptors and the terminal descriptor.
  auto take_tile = [&](uint32_t T) -> PTile {
    const int slot = static_cast<int>(T & 1u);
    const uint32_t phase = (T >> 1) & 1u;

    MbarWait(bar(Br::kTileFull + slot), phase);

    const PTile t = ring[slot];

    __syncwarp();

    if (lane == 0) {
      dvpipe::MbarArrive(bar(Br::kTileEmpty + slot));
    }

    return t;
  };

  if (warp == kProducerWarp) {
    // -------------------------------------------------------------
    // Warp 8. Persistent scheduling and input TMA loads.
    // -------------------------------------------------------------
    if (lane == 0) {
      uint64_t r = 0;
      uint32_t live = 0;

      for (uint32_t T = 0;; ++T) {
        const int slot = static_cast<int>(T & 1u);

        if (T >= 2u) {
          MbarWait(bar(Br::kTileEmpty + slot), ((T - 2u) >> 1) & 1u);
        }

        const int32_t work = static_cast<int32_t>(atomicAdd(lp.kv_counter, 1u));

        int64_t b = 0;
        int64_t hk = 0;
        int64_t kt = 0;
        int64_t qf = 1;
        int64_t ql = 0;

        if (work < total_work) {
          const uint32_t packed = static_cast<uint32_t>(lp.kv_ljf_order[work]);

          b = static_cast<int64_t>(packed >> 24);
          hk = static_cast<int64_t>((packed >> 16) & 0xffu);
          kt = static_cast<int64_t>(packed & 0xffffu);

          QueryTileEnvelope<kKeyRows>(p, b, kt, kt * kKeyRows, kt * kKeyRows + kKeyRows - 1, &qf,
                                      &ql);
        }

        ring[slot] = PTile{work,
                           static_cast<int32_t>(b),
                           static_cast<int32_t>(hk),
                           static_cast<int32_t>(kt),
                           static_cast<int32_t>(qf),
                           static_cast<int32_t>(ql),
                           0,
                           0};

        dvpipe::MbarArrive(bar(Br::kTileFull + slot));

        if (work >= total_work) {
          break;
        }

        const int64_t kb = kt * kKeyRows;
        const int64_t ke = kb + kKeyRows;

        dkpipe::Round c;
        dkpipe::FirstRound(p, b, kb, ke, qf, ql, &c);

        if (c.t > ql) {
          continue;
        }

        if (live != 0u) {
          MbarWait(bar(Br::kKvFree), (live - 1u) & 1u);
        }

        {
          const CUtensorMap* kmap;
          const CUtensorMap* vmap;
          int row0;

          ResolveKeyMap(lp, kb, &kmap, &vmap, &row0);

          LoadMatrix128V2<Pl::kKBytes>(sk, kmap, bar(Br::kK), static_cast<int>(hk), row0,
                                       static_cast<int>(b));

          LoadMatrix128V2<Pl::kVBytes>(sv, vmap, bar(Br::kV), static_cast<int>(hk), row0,
                                       static_cast<int>(b));
        }

        ++live;

        while (c.t <= ql) {
          const int st = static_cast<int>(r % kStages);

          unsigned char* const qs = smem + st * Pl::kStageBytes;
          unsigned char* const gs = qs + Pl::kQBytes;

          const uint32_t blq = bar(Br::kLdQ + st);
          const uint32_t blg = bar(Br::kLdG + st);

          const int hq = static_cast<int>(hk * p.group + c.gh);
          const int i0 = static_cast<int>(c.t * kBwdQueryRows);

          auto load_q = [&]() {
            LoadMatrix128V2<Pl::kQBytes>(qs, &lp.maps.q, blq, hq, i0, static_cast<int>(b));
          };

          auto load_g = [&]() {
            LoadMatrix128V2<Pl::kGBytes>(gs, &lp.maps.dy, blg, hq, i0, static_cast<int>(b));
          };

          if (r < static_cast<uint64_t>(kStages)) {
            load_q();
            load_g();
          } else {
            const uint32_t prev_ph = static_cast<uint32_t>(((r - kStages) / kStages) & 1u);

            MbarWait(bar(Br::kDvDone + st), prev_ph);
            load_g();

            MbarWait(bar(Br::kAcc + st), prev_ph);
            load_q();
          }

          NextR<kComp>(p, b, kb, ke, ql, &c);
          ++r;
        }
      }
    }

    __syncwarp();

  } else if (warp == kMmaWarp) {
    // -------------------------------------------------------------
    // Warp 9. Single-warp UMMA issuer.
    // -------------------------------------------------------------
    const int elem_fmt = BwdTok<E>::kFormat;

    const uint32_t s_idesc = MakeInstrDesc(elem_fmt, kKeyRows, kRoundQueries, 0, 0);

    const uint32_t grad_idesc = MakeInstrDesc(elem_fmt, kKeyRows, 128, 0, 1);

    constexpr uint32_t kSlabLbo = static_cast<uint32_t>(Pl::kSlabBytes / 16);

    static_assert(kSlabLbo < (1u << 14));

    const uint32_t s_base = SmemAddr(smem);

    const uint64_t k_desc0 = MakeSmemDesc(SmemAddr(sk)).value;
    const uint64_t v_desc0 = MakeSmemDesc(SmemAddr(sv)).value;

    const uint64_t q_desc0 = MakeSmemDesc(s_base).value;

    const uint64_t g_desc0 = MakeSmemDesc(s_base + Pl::kQBytes).value;

    const uint64_t dk_q_desc0 = MakeSmemDesc(s_base, kSlabLbo, 64).value;

    const uint64_t dv_g_desc0 = MakeSmemDesc(s_base + Pl::kQBytes, kSlabLbo, 64).value;

    // Both score products use the original eight K16 MMAs and
    // the original descriptor offsets.
    auto issue_score = [&](uint32_t round, bool dp, bool last_dp) {
      const int st = static_cast<int>(round % kStages);
      const uint32_t phase = (round / kStages) & 1u;

      const uint32_t ready = bar((dp ? Br::kLdG : Br::kLdQ) + st);

      const uint32_t done = bar(dp ? Br::kDpFull : Br::kSFull);

      const uint32_t dst = tbase + (dp ? Pl::kdPCol : Pl::kSCol);

      const uint64_t adesc = dp ? v_desc0 : k_desc0;

      const uint64_t bdesc =
          (dp ? g_desc0 : q_desc0) + static_cast<uint64_t>(st * (Pl::kStageBytes >> 4));

      MbarWait(ready, phase);
      TmemFenceAfterSync();
      __syncwarp();

      if (ElectOne()) {
#pragma unroll
        for (int kk = 0; kk < 128 / 16; ++kk) {
          const uint64_t off =
              static_cast<uint64_t>(((kk >> 2) * Pl::kSlabBytes + (kk & 3) * 32) >> 4);

          MmaSsRaw(dst, adesc + off, bdesc + off, s_idesc, kk == 0 ? 0u : 1u);
        }

        MmaCommitRaw(done);

        if (dp && last_dp) {
          MmaCommitRaw(bar(Br::kKvFree));
        }
      }

      __syncwarp();
    };

    uint32_t r = 0;
    uint32_t live = 0;

    for (uint32_t T = 0;; ++T) {
      const PTile t = take_tile(T);

      if (t.w >= total_work) {
        break;
      }

      const int64_t b = t.b;
      const int64_t kb = static_cast<int64_t>(t.kt) * kKeyRows;
      const int64_t ke = kb + kKeyRows;
      const int64_t ql = t.ql;

      dkpipe::Round c;
      dkpipe::FirstRound(p, b, kb, ke, t.qf, ql, &c);

      if (c.t > ql) {
        continue;
      }

      const uint32_t kv_ph = live & 1u;
      ++live;

      // Prologue S(r).
      MbarWait(bar(Br::kK), kv_ph);
      issue_score(r, false, false);

      // Keep c one round ahead of the current gradient round.
      // Its validity determines whether this dP releases K/V.
      MbarWait(bar(Br::kV), kv_ph);
      NextR<kComp>(p, b, kb, ke, ql, &c);
      issue_score(r, true, c.t > ql);

      bool first = true;

      for (;;) {
        const bool more = c.t <= ql;
        const int st = static_cast<int>(r % kStages);
        const uint32_t phase = r & 1u;

        const uint64_t stage_off = static_cast<uint64_t>(st * (Pl::kStageBytes >> 4));

        // dV(r), K16 steps 0 through 7.
        IssueGradientV2<kEarlyHalf>(tbase + Pl::kdVCol, tbase + Pl::kSCol, dv_g_desc0 + stage_off,
                                    grad_idesc, first, phase, bar(Br::kPFullLo), bar(Br::kPFullHi),
                                    bar(Br::kDvDone + st));

        // Both halves of P(r) have been consumed by this issuer.
        if (more) {
          issue_score(r + 1u, false, false);
        }

        // dK(r), K16 steps 0 through 7.
        IssueGradientV2<kEarlyHalf>(tbase + Pl::kdKCol, tbase + Pl::kdPCol, dk_q_desc0 + stage_off,
                                    grad_idesc, first, phase, bar(Br::kDsFullLo), bar(Br::kDsFullHi),
                                    bar(Br::kAcc + st));

        ++r;

        if (!more) {
          break;
        }

        first = false;

        // Both halves of dS(r - 1) have been consumed.
        // Advance the lookahead to determine whether this is the
        // final dP of the current live tile.
        NextR<kComp>(p, b, kb, ke, ql, &c);
        issue_score(r, true, c.t > ql);
      }
    }

    __syncwarp();

  } else if (warp < kPackWarps) {
    // -------------------------------------------------------------
    // Warps 0 through 7. Metadata, P, dS and gradient epilogues.
    // -------------------------------------------------------------
    const int w4 = warp & 3;
    const int ch = warp >> 2;
    const int krow = w4 * 32 + lane;

    const bool is_k = ch == 0;
    const bool lead = w4 == 0 && lane == 0;

    const uint32_t lane_base = static_cast<uint32_t>(32 * w4) << 16;

    const uint32_t acc_col = is_k ? Pl::kdKCol : Pl::kdVCol;

    const float mul = is_k ? p.scale : 1.f;

    // StreamPlan relocates this table into the dK slab.
    unsigned char* const tb = smem + Pl::kMetaOff;

    // blk is a 32-query block in whole-operand mode and a
    // 64-query reduction-half index in early-half mode.
    auto query_col = [ch](int blk) { return kEarlyHalf ? 64 * blk + 32 * ch : 64 * ch + 32 * blk; };

    const int c0 = query_col(0);
    const int c1 = query_col(1);

    uint32_t r = 0;

    for (uint32_t T = 0;; ++T) {
      const PTile t = take_tile(T);

      if (t.w >= total_work) {
        break;
      }

      const int64_t b = t.b;
      const int64_t hk = t.hk;
      const int64_t kb = static_cast<int64_t>(t.kt) * kKeyRows;
      const int64_t ke = kb + kKeyRows;
      const int64_t ql = t.ql;

      const bool seg = detail::SegmentTest(p, b);
      const int64_t j = kb + krow;

      const int64_t ks = (seg && j < nt_total) ? p.k_segment[b * nt_total + j] : 0;

      const int32_t j32 = static_cast<int32_t>(j);

      dkpipe::Round c;
      dkpipe::FirstRound(p, b, kb, ke, t.qf, ql, &c);

      const bool any = c.t <= ql;

      RoundStat cm_st;
      RoundBounds cm_bd;

      int64_t loaded_bnd_t = -1;
      int64_t vm_cached_t = -1;

      uint32_t vm[2] = {0xffffffffu, 0xffffffffu};

      if (any && tid < kRoundQueries) {
        const int64_t ic = c.t * kBwdQueryRows + tid;

        cm_st = LoadRoundStat<kComp>(L, b, hk, c, ic);

        const bool full0 = !seg && FullTile(c.m, kb, ke);

        if (!full0) {
          cm_bd = LoadRoundBounds<kComp>(L, b, c, ic, seg);
          loaded_bnd_t = c.t;
        }
      }

      // Four queries per vector load. Assemble the same per-key
      // visibility bits as the original implementation without
      // addressable temporary arrays for the vector components.
      auto compute_vm = [&](int o) -> uint32_t {
        const int32_t* const lo = reinterpret_cast<const int32_t*>(tb + ColumnTable::kLo) + o;

        const int32_t* const hi = reinterpret_cast<const int32_t*>(tb + ColumnTable::kHi) + o;

        const int64_t* const sg = reinterpret_cast<const int64_t*>(tb + ColumnTable::kSg) + o;

        uint32_t mask = 0u;

#pragma unroll
        for (int q = 0; q < pt::kBlock / 4; ++q) {
          const int4 LO = *reinterpret_cast<const int4*>(lo + 4 * q);

          const int4 HI = *reinterpret_cast<const int4*>(hi + 4 * q);

          uint32_t bits = ((j32 >= LO.x && j32 <= HI.x) ? 1u : 0u) |
                          ((j32 >= LO.y && j32 <= HI.y) ? 2u : 0u) |
                          ((j32 >= LO.z && j32 <= HI.z) ? 4u : 0u) |
                          ((j32 >= LO.w && j32 <= HI.w) ? 8u : 0u);

          if (seg) {
            const longlong2 A = *reinterpret_cast<const longlong2*>(sg + 4 * q);

            const longlong2 B = *reinterpret_cast<const longlong2*>(sg + 4 * q + 2);

            const uint32_t same_segment = ((ks == A.x) ? 1u : 0u) | ((ks == A.y) ? 2u : 0u) |
                                          ((ks == B.x) ? 4u : 0u) | ((ks == B.y) ? 8u : 0u);

            bits &= same_segment;
          }

          mask |= bits << (4 * q);
        }

        return mask;
      };

      while (c.t <= ql) {
        dkpipe::Round n = c;
        NextR<kComp>(p, b, kb, ke, ql, &n);

        const bool full = !seg && FullTile(c.m, kb, ke);
        const bool need_vm = !full && c.t != vm_cached_t;

        const uint32_t buf = r & 1u;

        const int rbase = static_cast<int>(2u * buf) * kvpipe::kRoundQueries;

        const int obase = rbase + 64 * ch;

        // Mode 1 uses the original 64-query group ownership.
        // Mode 2 distributes every 64-query half across both groups.
        const int o0 = kEarlyHalf ? rbase + c0 : obase;
        const int o1 = kEarlyHalf ? rbase + c1 : obase + 32;

        // The dK group is the exclusive metadata writer.
        if (tid < kRoundQueries) {
          const int o = rbase + tid;

          reinterpret_cast<float*>(tb + ColumnTable::kL2)[o] = cm_st.nlse2;

          reinterpret_cast<float*>(tb + ColumnTable::kDl)[o] = cm_st.delta;

          if (need_vm) {
            reinterpret_cast<int32_t*>(tb + ColumnTable::kLo)[o] = cm_bd.lo;

            reinterpret_cast<int32_t*>(tb + ColumnTable::kHi)[o] = cm_bd.hi;

            if (seg) {
              reinterpret_cast<int64_t*>(tb + ColumnTable::kSg)[o] = cm_bd.seg;
            }
          }
        }

        dvpipe::PackBarrierSync();

        // Prefetch the next head or query tile into registers.
        if (n.t <= ql && tid < kRoundQueries) {
          const int64_t ic = n.t * kBwdQueryRows + tid;

          cm_st = LoadRoundStat<kComp>(L, b, hk, n, ic);

          const bool next_full = !seg && FullTile(n.m, kb, ke);

          if (!next_full && n.t != loaded_bnd_t) {
            cm_bd = LoadRoundBounds<kComp>(L, b, n, ic, seg);

            loaded_bnd_t = n.t;
          }
        }

        if (need_vm) {
          vm[0] = compute_vm(o0);
          vm[1] = compute_vm(o1);
          vm_cached_t = c.t;
        }

        const float* const nl2 = reinterpret_cast<const float*>(tb + ColumnTable::kL2);

        const float* const dl = reinterpret_cast<const float*>(tb + ColumnTable::kDl);

        float pe[2][pt::kBlock];

        const uint32_t scol = tbase + Pl::kSCol;
        const uint32_t dcol = tbase + Pl::kdPCol;

        // ---------------------------------------------------------
        // P publication.
        // ---------------------------------------------------------
        MbarWait(bar(Br::kSFull), r & 1u);
        TmemFenceAfterSync();

        const bool empty0 = PackP32V2<E>(lane_base | (scol + static_cast<uint32_t>(c0)), pe[0],
                                         nl2 + o0, vm[0], full, p.scale_log2);

        if constexpr (kEarlyHalf) {
          PublishPackedV2(bar(Br::kPFullLo));
        }

        const bool empty1 = PackP32V2<E>(lane_base | (scol + static_cast<uint32_t>(c1)), pe[1],
                                         nl2 + o1, vm[1], full, p.scale_log2);

        PublishPackedV2(bar(kEarlyHalf ? Br::kPFullHi : Br::kPFull));

        // ---------------------------------------------------------
        // dS publication.
        // ---------------------------------------------------------
        MbarWait(bar(Br::kDpFull), r & 1u);
        TmemFenceAfterSync();

        PackDs32V2<E>(lane_base | (dcol + static_cast<uint32_t>(c0)), pe[0], dl + o0, vm[0], full,
                      empty0);

        if constexpr (kEarlyHalf) {
          PublishPackedV2(bar(Br::kDsFullLo));
        }

        PackDs32V2<E>(lane_base | (dcol + static_cast<uint32_t>(c1)), pe[1], dl + o1, vm[1], full,
                      empty1);

        PublishPackedV2(bar(kEarlyHalf ? Br::kDsFullHi : Br::kDsFull));

        ++r;
        c = n;
      }

      // -----------------------------------------------------------
      // Gradient epilogue.
      // -----------------------------------------------------------
      const bool use_prev_tma = ke <= p.prev_length && lp.maps.has_dprev_kv_map;

      const bool use_curr_tma = kb >= p.prev_length && lp.maps.has_dkv_map;

      const bool use_tma = any && (use_prev_tma || use_curr_tma);

      if (use_tma) {
        // Retire every metadata read before the dK group aliases
        // the table with its first output slab.
        TmemFenceBeforeSync();
        dvpipe::PackBarrierSync();
        TmemFenceAfterSync();
      }

      // Both live epilogues require completed accumulators.
      // The direct-store fallback uses this same wait.
      if (any) {
        const uint32_t last = r - 1u;
        const int st = static_cast<int>(last & 1u);
        const uint32_t ph = (last >> 1) & 1u;

        const uint32_t done = is_k ? bar(Br::kAcc + st) : bar(Br::kDvDone + st);

        MbarWait(done, ph);
        TmemFenceAfterSync();
      }

      if (use_tma) {
        unsigned char* const dst = smem + (is_k ? Pl::kEpiKOff : Pl::kEpiVOff);

        const CUtensorMap* const out_map =
            is_k ? (use_prev_tma ? &lp.maps.dprev_k : &lp.maps.dk)
                 : (use_prev_tma ? &lp.maps.dprev_v : &lp.maps.dv);

        const int row0 = static_cast<int>(use_prev_tma ? kb : kb - p.prev_length);

        const uint32_t dst_smem = SmemAddr(dst);

#pragma unroll
        for (int s = 0; s < 2; ++s) {
          Pack64ToSw128<E>(dst, lane_base, tbase + acc_col + static_cast<uint32_t>(64 * s), krow,
                           j < nt_total, mul);

          // Every writer publishes its generic-proxy SMEM stores
          // before the group's elected TMA issuer proceeds.
          TmemFenceBeforeSync();
          FenceProxyAsyncShared();
          EpiGroupSync(ch);

          if (lead) {
#pragma unroll
            for (int rr = 0; rr < kKeyRows; rr += kTmaRows) {
              TmaStoreAtom(out_map, dst_smem + static_cast<uint32_t>(rr * 128), 64 * s,
                           static_cast<int>(hk), row0 + rr, static_cast<int>(b));
            }

            TmaStoreCommit();
            TmaStoreWaitRead();
          }

          // The same slab may be overwritten only after the
          // issuer has observed completion of all source reads.
          EpiGroupSync(ch);
          TmemFenceAfterSync();
        }

      } else {
        // Direct global stores cover split tiles, unavailable
        // output maps and zero-round tiles.
        const int64_t width = is_k ? p.qk_dim : p.value_dim;

        void* row_out = nullptr;

        if (j < p.prev_length) {
          row_out = KeyGradRow<E, false>(is_k ? p.dprev_k : p.dprev_v,
                                         (b * p.prev_length + j) * p.kv_heads + hk, width);

        } else if (j < nt_total) {
          const int64_t lk = j - p.prev_length;

          row_out = KeyGradRow<E, false>(is_k ? p.dk : p.dv, (b * p.k_length + lk) * p.kv_heads + hk,
                                         width);
        }

        for (int cc = 0; cc < 128; cc += 32) {
          float v[32];

          if (any) {
            TmemLoad32(lane_base | (tbase + acc_col + static_cast<uint32_t>(cc)), v);

            TmemWaitLd();
          } else {
#pragma unroll
            for (int x = 0; x < 32; ++x) {
              v[x] = 0.f;
            }
          }

          if (row_out != nullptr) {
            StoreKeyGrad32<E, false>(row_out, cc, width, v, mul);
          }
        }

        if (any) {
          TmemFenceBeforeSync();
        }
      }
    }

    // The two elected pack issuers own every bulk-store group.
    // Wait for complete writes at CTA retirement.
    if (lead) {
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
  }

  TmemFenceBeforeSync();
  __syncthreads();
  TmemFenceAfterSync();

  if (warp == 0) {
    TmemDealloc(tbase, Pl::kAllocCols);
  }
}
