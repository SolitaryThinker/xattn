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
          if (lp.kv_ljf_order != nullptr) {
            const uint32_t packed = static_cast<uint32_t>(lp.kv_ljf_order[t.w]);
            b = static_cast<int64_t>(packed >> 24);
            hk = static_cast<int64_t>((packed >> 16) & 0xffu);
            kt = static_cast<int64_t>(packed & 0xffffu);
          } else {
            const int64_t rem = static_cast<int64_t>(t.w);
            kt = rem % nkt;
            const int64_t bh = rem / nkt;
            hk = bh % p.kv_heads;
            b = bh / p.kv_heads;
          }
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
            PStageFullInPlace<E>(pe[blk], nl2, p.scale, p.scale_log2, pv);
          } else {
            PStageVmInPlace<E>(pe[blk], nl2, vm[blk], p.scale, p.scale_log2, pv);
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
