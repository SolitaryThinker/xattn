#include "flash_sca/native/fused_cohort.h"
#include "flash_sca/native/h6_striped.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>

namespace xattn::ops::flash_sca_native::umma {
namespace {

#if SCA_H36_FP16_DQ
// Per-(b,hk) KV max-abs scan + per-(b,hk,qt,gh) single-pass tile scale selection
// + 128-bit uint4 vectorized H36Finalize (0 float atomics, 0 host sync, CUDA-Graph safe).
// Ignore non-finite BF16/FP32 values during magnitude scans so masked/unseen NaN/Inf
// rows never poison the per-tile exponent shift (visible NaN/Inf still propagates
// naturally through the MMA path because every valid shift yields a finite positive power of 2).
__device__ __forceinline__ unsigned H36FiniteAbsBf16(unsigned raw16) {
  const unsigned a = raw16 & 0x7fffu;
  return (a < 0x7f80u) ? a : 0u;
}
__device__ __forceinline__ unsigned H36FiniteAbsF32(float x) {
  const unsigned a = __float_as_uint(x) & 0x7fffffffu;
  return (a < 0x7f800000u) ? a : 0u;
}
__device__ __forceinline__ unsigned H36AbsBf16Word(unsigned x) {
  return max(H36FiniteAbsBf16(x), H36FiniteAbsBf16(x >> 16));
}
__device__ __forceinline__ unsigned H36AbsBf16U4(const uint4& x) {
  return max(max(H36AbsBf16Word(x.x), H36AbsBf16Word(x.y)),
             max(H36AbsBf16Word(x.z), H36AbsBf16Word(x.w)));
}
__device__ __forceinline__ unsigned H36WarpMax(unsigned v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ unsigned H36Sub16Max(unsigned v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ unsigned H36ScanContigU4(const uint4* __restrict__ vec,
                                                    int64_t n_u4, int64_t start, int64_t step) {
  unsigned acc = 0;
  int64_t i = start;
  for (; i + step < n_u4; i += step * 2) {
    const uint4 a = __ldg(vec + i);
    const uint4 b = __ldg(vec + i + step);
    acc = max(acc, max(H36AbsBf16U4(a), H36AbsBf16U4(b)));
  }
  if (i < n_u4) acc = max(acc, H36AbsBf16U4(__ldg(vec + i)));
  return acc;
}

__global__ void __launch_bounds__(256) H36ScanKv(Params p, FusedCohortScratch s) {
  const int part = blockIdx.x;
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int Hkv = p.kv_heads;
  const bool fast_pow2 = (Hkv <= 16) && ((Hkv & (Hkv - 1)) == 0);
  auto is_contig_kv = [&](const Operand& op, int64_t seq_len) {
    return (Hkv <= 1 || op.head_stride == 128) &&
           (seq_len <= 1 || op.row_stride == int64_t(Hkv) * 128) &&
           (p.batch <= 1 || op.batch_stride == seq_len * Hkv * 128);
  };
  const bool kv_contig =
      (p.k_length <= 0 || (is_contig_kv(p.v, p.k_length) && is_contig_kv(p.k, p.k_length))) &&
      (p.prev_length <= 0 || (is_contig_kv(p.prev_v, p.prev_length) && is_contig_kv(p.prev_k, p.prev_length)));
  const bool kv_aligned =
      ((reinterpret_cast<uintptr_t>(p.v.ptr) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(p.k.ptr) & 15u) == 0) &&
      (p.prev_length <= 0 || (((reinterpret_cast<uintptr_t>(p.prev_v.ptr) & 15u) == 0) &&
                              ((reinterpret_cast<uintptr_t>(p.prev_k.ptr) & 15u) == 0)));

  if (fast_pow2 && kv_aligned && kv_contig) {
    // SCA_H39_KV_PARTS * 256 = 16384 = 1024 * 16; 1024 % Hkv == 0, so each thread hits
    // a constant hk = (t >> 4) % Hkv while streaming pure unbranched LDG.128!
    const int64_t step_u4 = int64_t(SCA_H39_KV_PARTS) * 256;
    const int64_t start_u4 = int64_t(part) * 256 + t;
    unsigned mv = 0, mk = 0;
    if (p.k_length > 0) {
      const int64_t n_u4 = p.k_length * Hkv * 16;
      const int64_t base = int64_t(b) * n_u4;
      mv = max(mv, H36ScanContigU4(static_cast<const uint4*>(p.v.ptr) + base, n_u4, start_u4, step_u4));
      mk = max(mk, H36ScanContigU4(static_cast<const uint4*>(p.k.ptr) + base, n_u4, start_u4, step_u4));
    }
    if (p.prev_length > 0) {  // Never dereference prev sentinel when P == 0.
      const int64_t n_u4 = p.prev_length * Hkv * 16;
      const int64_t base = int64_t(b) * n_u4;
      mv = max(mv, H36ScanContigU4(static_cast<const uint4*>(p.prev_v.ptr) + base, n_u4, start_u4, step_u4));
      mk = max(mk, H36ScanContigU4(static_cast<const uint4*>(p.prev_k.ptr) + base, n_u4, start_u4, step_u4));
    }

    mv = H36Sub16Max(mv);
    mk = H36Sub16Max(mk);
    __shared__ unsigned sm_v[16], sm_k[16];
    if ((t & 15) == 0) {
      sm_v[t >> 4] = mv;
      sm_k[t >> 4] = mk;
    }
    __syncthreads();
    if (t < Hkv) {
      unsigned bv = 0, bk = 0;
      for (int g = t; g < 16; g += Hkv) {
        bv = max(bv, sm_v[g]);
        bk = max(bk, sm_k[g]);
      }
      const int64_t out = ((int64_t(b) * Hkv + t) * SCA_H39_KV_PARTS + part) * 2;
      s.h36_partials[out + 0] = bv << 16;
      s.h36_partials[out + 1] = bk << 16;
    }
  } else if (Hkv <= 16 && kv_aligned && kv_contig) {
    // Coalesced contiguous LDG.128 streaming for non-pow2 Hkv <= 16 (e.g. R2 Hkv=6):
    // pack rows_per_blk = 16 / Hkv complete rows per block step so each active thread
    // hits a constant hk = (t >> 4) % Hkv with 2x ILP and 1 syncthreads.
    const int rows_per_blk = 16 / Hkv;
    const int active_sw = rows_per_blk * Hkv;
    const int sw = t >> 4;
    const int active_threads = active_sw * 16;
    const int64_t blk_u4 = int64_t(active_threads);
    const int64_t step_u4 = int64_t(SCA_H39_KV_PARTS) * blk_u4;
    const int64_t start_u4 = int64_t(part) * blk_u4 + t;
    unsigned mv = 0, mk = 0;
    if (t < active_threads) {
      if (p.k_length > 0) {
        const int64_t n_u4 = p.k_length * Hkv * 16;
        const int64_t base = int64_t(b) * n_u4;
        mv = max(mv, H36ScanContigU4(static_cast<const uint4*>(p.v.ptr) + base, n_u4, start_u4, step_u4));
        mk = max(mk, H36ScanContigU4(static_cast<const uint4*>(p.k.ptr) + base, n_u4, start_u4, step_u4));
      }
      if (p.prev_length > 0) {
        const int64_t n_u4 = p.prev_length * Hkv * 16;
        const int64_t base = int64_t(b) * n_u4;
        mv = max(mv, H36ScanContigU4(static_cast<const uint4*>(p.prev_v.ptr) + base, n_u4, start_u4, step_u4));
        mk = max(mk, H36ScanContigU4(static_cast<const uint4*>(p.prev_k.ptr) + base, n_u4, start_u4, step_u4));
      }
    }
    mv = H36Sub16Max(mv);
    mk = H36Sub16Max(mk);
    __shared__ unsigned sm_v[16], sm_k[16];
    if ((t & 15) == 0) {
      sm_v[sw] = (sw < active_sw) ? mv : 0u;
      sm_k[sw] = (sw < active_sw) ? mk : 0u;
    }
    __syncthreads();
    if (t < Hkv) {
      unsigned bv = 0, bk = 0;
      for (int g = t; g < active_sw; g += Hkv) {
        bv = max(bv, sm_v[g]);
        bk = max(bk, sm_k[g]);
      }
      const int64_t out = ((int64_t(b) * Hkv + t) * SCA_H39_KV_PARTS + part) * 2;
      s.h36_partials[out + 0] = bv << 16;
      s.h36_partials[out + 1] = bk << 16;
    }
  } else {
    const int row_lane = t >> 4, col_u4 = t & 15;
    const int row_step = SCA_H39_KV_PARTS * 16, row_init = part * 16 + row_lane;
    __shared__ unsigned sm_v[8], sm_k[8];
    for (int hk = 0; hk < Hkv; ++hk) {
      unsigned mv = 0, mk = 0;
      auto scan_hk = [&](const Operand& op, int64_t seq_len, unsigned& acc) {
        if (seq_len <= 0) return;
        const auto* sc = static_cast<const unsigned short*>(op.ptr);
        const bool aligned = (reinterpret_cast<uintptr_t>(op.ptr) & 15u) == 0 &&
                             (p.batch <= 1 || (op.batch_stride & 7) == 0) &&
                             (seq_len <= 1 || (op.row_stride & 7) == 0) &&
                             (Hkv <= 1 || (op.head_stride & 7) == 0);
        if (aligned) {
          int64_t r = row_init;
          for (; r + row_step < seq_len; r += row_step * 2) {
            const int64_t off0 = int64_t(b) * op.batch_stride + r * op.row_stride +
                                 int64_t(hk) * op.head_stride + col_u4 * 8;
            const int64_t off1 = off0 + int64_t(row_step) * op.row_stride;
            const uint4 a = __ldg(reinterpret_cast<const uint4*>(sc + off0));
            const uint4 c = __ldg(reinterpret_cast<const uint4*>(sc + off1));
            acc = max(acc, max(H36AbsBf16U4(a), H36AbsBf16U4(c)));
          }
          if (r < seq_len) {
            const int64_t off0 = int64_t(b) * op.batch_stride + r * op.row_stride +
                                 int64_t(hk) * op.head_stride + col_u4 * 8;
            acc = max(acc, H36AbsBf16U4(__ldg(reinterpret_cast<const uint4*>(sc + off0))));
          }
        } else {
          for (int64_t r = row_init; r < seq_len; r += row_step) {
            const int64_t elem_off = int64_t(b) * op.batch_stride + r * op.row_stride +
                                     int64_t(hk) * op.head_stride + col_u4 * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = max(acc, H36FiniteAbsBf16(sc[elem_off + e]));
          }
        }
      };
      scan_hk(p.v, p.k_length, mv);
      scan_hk(p.prev_v, p.prev_length, mv);
      scan_hk(p.k, p.k_length, mk);
      scan_hk(p.prev_k, p.prev_length, mk);
      mv = H36WarpMax(mv);
      mk = H36WarpMax(mk);
      if ((t & 31) == 0) { sm_v[t >> 5] = mv; sm_k[t >> 5] = mk; }
      __syncthreads();
      if (t == 0) {
        unsigned bv = 0, bk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) { bv = max(bv, sm_v[w]); bk = max(bk, sm_k[w]); }
        const int64_t out = ((int64_t(b) * Hkv + hk) * SCA_H39_KV_PARTS + part) * 2;
        s.h36_partials[out + 0] = bv << 16;
        s.h36_partials[out + 1] = bk << 16;
      }
      __syncthreads();
    }
  }
}

__global__ void __launch_bounds__(256) H36ScanTileAndChoose(Params p, FusedCohortScratch s) {
  const int qt = blockIdx.x;
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int Hq = p.query_heads;
  const int Hkv = p.kv_heads;
  const int64_t r0 = int64_t(qt) * 128;

  __shared__ uint8_t live[128];
  __shared__ unsigned sm_all_live;
  __shared__ unsigned sm_kv[2][64];
  __shared__ unsigned sm_do[256];

  if (t == 0) sm_all_live = 1u;
  __syncthreads();

  if (t < 128) {
    const int64_t row = r0 + t;
    uint8_t ok = 0;
    if (row < p.q_length) {
      const int64_t ri = int64_t(b) * p.q_length + row;
      ok = (max(0, p.row_lo[ri]) <= min(int(p.total_length - 1), p.row_hi[ri])) ? 1 : 0;
    }
    live[t] = ok;
    if (!ok) atomicAnd(&sm_all_live, 0u);
  }
  if (t < Hkv && t < 64) {
    const int64_t kv_base = (int64_t(b) * Hkv + t) * SCA_H39_KV_PARTS * 2;
    unsigned mv = 0, mk = 0;
    for (int part = 0; part < SCA_H39_KV_PARTS; ++part) {
      mv = max(mv, s.h36_partials[kv_base + part * 2 + 0]);
      mk = max(mk, s.h36_partials[kv_base + part * 2 + 1]);
    }
    sm_kv[0][t] = mv;
    sm_kv[1][t] = mk;
  }
  __syncthreads();

  const bool dy_aligned = (reinterpret_cast<uintptr_t>(p.dy) & 15u) == 0;
  const auto* __restrict__ dy_vec = static_cast<const uint4*>(p.dy);
  const auto* dy_sc = static_cast<const unsigned short*>(p.dy);
  const int col_u4 = t & 15;
  const int dh = t >> 4;

  // Fast unbranched streaming for Hq==48 all-live tiles (99% of 650B tiles): 2x row ILP LDG.128.
  if (Hq == 48 && dy_aligned && sm_all_live) {
    unsigned m0 = 0, m1 = 0, m2 = 0;
    const uint4* __restrict__ base = dy_vec + (int64_t(b) * p.q_length + r0) * (48 * 16) + dh * 16 + col_u4;
    for (int r = 0; r < 128; r += 2) {
      const uint4* p0 = base + int64_t(r) * (48 * 16);
      const uint4* p1 = p0 + (48 * 16);
      const uint4 a0 = __ldg(p0 + 0 * 256);
      const uint4 a1 = __ldg(p0 + 1 * 256);
      const uint4 a2 = __ldg(p0 + 2 * 256);
      const uint4 b0 = __ldg(p1 + 0 * 256);
      const uint4 b1 = __ldg(p1 + 1 * 256);
      const uint4 b2 = __ldg(p1 + 2 * 256);
      m0 = max(m0, max(H36AbsBf16U4(a0), H36AbsBf16U4(b0)));
      m1 = max(m1, max(H36AbsBf16U4(a1), H36AbsBf16U4(b1)));
      m2 = max(m2, max(H36AbsBf16U4(a2), H36AbsBf16U4(b2)));
    }
    m0 = H36Sub16Max(m0);
    m1 = H36Sub16Max(m1);
    m2 = H36Sub16Max(m2);
    if (col_u4 == 0) {
      sm_do[0 + dh] = m0 << 16;
      sm_do[16 + dh] = m1 << 16;
      sm_do[32 + dh] = m2 << 16;
    }
  } else if (Hq <= 16 && dy_aligned && sm_all_live) {
    unsigned m0 = 0;
    if (dh < Hq) {
      const int64_t row_stride_u4 = int64_t(Hq) * 16;
      const uint4* __restrict__ base =
          dy_vec + (int64_t(b) * p.q_length + r0) * row_stride_u4 + dh * 16 + col_u4;
      for (int r = 0; r < 128; r += 2) {
        const uint4* p0 = base + int64_t(r) * row_stride_u4;
        const uint4* p1 = p0 + row_stride_u4;
        const uint4 a0 = __ldg(p0);
        const uint4 b0 = __ldg(p1);
        m0 = max(m0, max(H36AbsBf16U4(a0), H36AbsBf16U4(b0)));
      }
    }
    m0 = H36Sub16Max(m0);
    if (col_u4 == 0 && dh < Hq) sm_do[dh] = m0 << 16;
  } else if (Hq <= 32 && dy_aligned && sm_all_live) {
    unsigned m0 = 0, m1 = 0;
    const bool has1 = (16 + dh) < Hq;
    const int64_t row_stride_u4 = int64_t(Hq) * 16;
    const uint4* __restrict__ base =
        dy_vec + (int64_t(b) * p.q_length + r0) * row_stride_u4 + dh * 16 + col_u4;
    for (int r = 0; r < 128; r += 2) {
      const uint4* p0 = base + int64_t(r) * row_stride_u4;
      const uint4* p1 = p0 + row_stride_u4;
      const uint4 a0 = __ldg(p0);
      const uint4 b0 = __ldg(p1);
      m0 = max(m0, max(H36AbsBf16U4(a0), H36AbsBf16U4(b0)));
      if (has1) {
        const uint4 a1 = __ldg(p0 + 256);
        const uint4 b1 = __ldg(p1 + 256);
        m1 = max(m1, max(H36AbsBf16U4(a1), H36AbsBf16U4(b1)));
      }
    }
    m0 = H36Sub16Max(m0);
    m1 = H36Sub16Max(m1);
    if (col_u4 == 0) {
      sm_do[dh] = m0 << 16;
      if (has1) sm_do[16 + dh] = m1 << 16;
    }
  } else if (Hq <= 64 && dy_aligned) {
    unsigned mdo[4] = {0, 0, 0, 0};
    const int ngrp = (Hq + 15) >> 4;
    for (int r = 0; r < 128; ++r) {
      if (!live[r]) continue;
      const uint4* row_ptr = dy_vec + (int64_t(b) * p.q_length + r0 + r) * Hq * 16;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int hq = g * 16 + dh;
        if (g < ngrp && hq < Hq) {
          mdo[g] = max(mdo[g], H36AbsBf16U4(__ldg(row_ptr + hq * 16 + col_u4)));
        }
      }
    }
#pragma unroll
    for (int g = 0; g < 4; ++g) {
      if (g < ngrp) {
        const unsigned rmax = H36Sub16Max(mdo[g]);
        const int hq = g * 16 + dh;
        if (col_u4 == 0 && hq < Hq) sm_do[hq] = rmax << 16;
      }
    }
  } else {
    for (int h0 = 0; h0 < Hq; h0 += 16) {
      const int hq = h0 + dh;
      unsigned mdo = 0;
      if (hq < Hq) {
        for (int r = 0; r < 128; ++r) {
          if (!live[r]) continue;
          const int64_t idx = ((int64_t(b) * p.q_length + r0 + r) * Hq + hq) * 16 + col_u4;
          if (dy_aligned) mdo = max(mdo, H36AbsBf16U4(dy_vec[idx]));
          else {
#pragma unroll
            for (int e = 0; e < 8; ++e) mdo = max(mdo, H36FiniteAbsBf16(dy_sc[idx * 8 + e]));
          }
        }
      }
      const unsigned rmax = H36Sub16Max(mdo);
      if (col_u4 == 0 && hq < Hq && hq < 256) sm_do[hq] = rmax << 16;
    }
  }
  __syncthreads();

  // Warp-parallel Delta scan + exact power-of-2 exponent selection (zero extra syncthreads).
  const int warp = t >> 5;
  const int lane = t & 31;
  for (int hq = warp; hq < Hq; hq += 8) {
    unsigned mdl = 0;
    const float* dl = p.delta + (int64_t(b) * Hq + hq) * p.q_length + r0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int r = lane + k * 32;
      if (live[r]) mdl = max(mdl, H36FiniteAbsF32(dl[r]));
    }
    mdl = H36WarpMax(mdl);
    if (lane == 0) {
      const unsigned bdo = (hq < 256) ? sm_do[hq] : 0u;
      const int hk = hq / p.group;
      unsigned mv = 0, mk = 0;
      if (hk < 64) {
        mv = sm_kv[0][hk];
        mk = sm_kv[1][hk];
      } else {
        const int64_t kv_base = (int64_t(b) * Hkv + hk) * SCA_H39_KV_PARTS * 2;
        for (int part = 0; part < SCA_H39_KV_PARTS; ++part) {
          mv = max(mv, s.h36_partials[kv_base + part * 2 + 0]);
          mk = max(mk, s.h36_partials[kv_base + part * 2 + 1]);
        }
      }
      auto finite_pos = [](unsigned bits) -> bool {
        return bits != 0u && bits < 0x7f800000u;
      };
      int shift = 0;
      if (finite_pos(mk) && ((finite_pos(bdo) && finite_pos(mv)) || finite_pos(mdl))) {
        constexpr int64_t kMissing = -10000LL;
        const int64_t dot = (finite_pos(bdo) && finite_pos(mv))
            ? (int64_t(ilogbf(__uint_as_float(bdo))) + 1LL +
               int64_t(ilogbf(__uint_as_float(mv))) + 1LL + 7LL)
            : kMissing;
        const int64_t delta = finite_pos(mdl)
            ? (int64_t(ilogbf(__uint_as_float(mdl))) + 1LL)
            : kMissing;
        const int64_t bound =
            max(dot, delta) + 1LL + int64_t(ilogbf(__uint_as_float(mk))) + 1LL;
        const int64_t raw_shift = 10LL - bound;
        shift = static_cast<int>(max(int64_t(-120), min(int64_t(120), raw_shift)));
      }
      const int64_t out = ((int64_t(b) * s.nqt + qt) * Hq + hq) * 2;
      s.h36_scales[out + 0] = ldexpf(1.f, shift);
      s.h36_scales[out + 1] = ldexpf(p.scale, -shift);
    }
  }
}

__device__ __forceinline__ uint2 H36SumPack4(const uint2& v0, const uint2& v1,
                                             int present, float fwd_scale) {
  float2 lo = make_float2(0.f, 0.f), hi = make_float2(0.f, 0.f);
  if (present & 1) {
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&v0.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&v0.y));
    lo.x += a0.x; lo.y += a0.y; hi.x += a1.x; hi.y += a1.y;
  }
  if (present & 2) {
    const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&v1.x));
    const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&v1.y));
    lo.x += b0.x; lo.y += b0.y; hi.x += b1.x; hi.y += b1.y;
  }
  lo.x *= fwd_scale; lo.y *= fwd_scale;
  hi.x *= fwd_scale; hi.y *= fwd_scale;
  const __nv_bfloat162 r0 = __float22bfloat162_rn(lo);
  const __nv_bfloat162 r1 = __float22bfloat162_rn(hi);
  return make_uint2(*reinterpret_cast<const unsigned*>(&r0),
                    *reinterpret_cast<const unsigned*>(&r1));
}

template<int Stripes>
__global__ __launch_bounds__(256) void H36Finalize(Params p, FusedCohortScratch s, int b, int hk, const int* masks) {
  const int qt = blockIdx.x / p.group, g = blockIdx.x % p.group;
  const int tid = threadIdx.x;
  __shared__ uint8_t live[128];
  __shared__ uint2 rounded[128 * 32];

  if (tid < 128) {
    const int64_t row = int64_t(qt) * 128 + tid;
    uint8_t ok = 0;
    if (row < p.q_length) {
      const int64_t ri = int64_t(b) * p.q_length + row;
      ok = (max(0, p.row_lo[ri]) <= min(int(p.total_length - 1), p.row_hi[ri])) ? 1 : 0;
    }
    live[tid] = ok;
  }
  __syncthreads();

  const int present = masks ? masks[int64_t(b) * s.nqt + qt] : ((1 << Stripes) - 1);
  const float fwd_scale =
      s.h36_scales[((int64_t(b) * s.nqt + qt) * p.query_heads + int64_t(hk) * p.group + g) * 2 + 1];

  static_assert(XATTN_FUSED_AOS4 == 1, "H36Finalize requires AoS4 FP16 tile layout");
  const int64_t tile_stride_u4 = int64_t(s.nqt) * p.group * 2048;
  const int64_t tile_base_u4 = (int64_t(qt) * p.group + g) * 2048;
  const auto* dq_u4 = reinterpret_cast<const uint4*>(s.dq);

  // Process 2 uint4s (4 rows x 4 features) per iteration so all stripes' LDG.128 loads
  // overlap in flight before FP32 reduction and BF16 packing.
  for (int base = tid; base < 2048; base += 512) {
    const int k0 = base;
    const int k1 = base + 256;
    const int fg0 = k0 >> 6, lr0 = (k0 & 63) << 1;
    const int fg1 = k1 >> 6, lr1 = (k1 & 63) << 1;
    const bool any0 = (live[lr0] | live[lr0 + 1]) != 0;
    const bool any1 = (live[lr1] | live[lr1 + 1]) != 0;

    uint4 raw0[Stripes], raw1[Stripes];
#pragma unroll
    for (int st = 0; st < Stripes; ++st) {
      if (present & (1 << st)) {
        const int64_t sbase = int64_t(st) * tile_stride_u4 + tile_base_u4;
        if (any0) raw0[st] = dq_u4[sbase + k0];
        if (any1) raw1[st] = dq_u4[sbase + k1];
      }
    }

    auto reduce_pair = [&](const uint4 (&raw)[Stripes], int fg, int lr) {
      if constexpr (Stripes == 2) {
        const uint2 p0 = live[lr]
            ? H36SumPack4(make_uint2(raw[0].x, raw[0].y), make_uint2(raw[1].x, raw[1].y),
                          present, fwd_scale)
            : make_uint2(0, 0);
        const uint2 p1 = live[lr + 1]
            ? H36SumPack4(make_uint2(raw[0].z, raw[0].w), make_uint2(raw[1].z, raw[1].w),
                          present, fwd_scale)
            : make_uint2(0, 0);
        rounded[lr * 32 + (fg ^ (lr & 15))] = p0;
        rounded[(lr + 1) * 32 + (fg ^ ((lr + 1) & 15))] = p1;
      } else {
        auto sum_one = [&](bool is_live, bool hi_half) -> uint2 {
          if (!is_live) return make_uint2(0, 0);
          float2 lo = make_float2(0.f, 0.f), hi = make_float2(0.f, 0.f);
#pragma unroll
          for (int st = 0; st < Stripes; ++st) {
            if (present & (1 << st)) {
              const unsigned ux = hi_half ? raw[st].z : raw[st].x;
              const unsigned uy = hi_half ? raw[st].w : raw[st].y;
              const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&ux));
              const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&uy));
              lo.x += a0.x; lo.y += a0.y; hi.x += a1.x; hi.y += a1.y;
            }
          }
          lo.x *= fwd_scale; lo.y *= fwd_scale;
          hi.x *= fwd_scale; hi.y *= fwd_scale;
          const __nv_bfloat162 r0 = __float22bfloat162_rn(lo);
          const __nv_bfloat162 r1 = __float22bfloat162_rn(hi);
          return make_uint2(*reinterpret_cast<const unsigned*>(&r0),
                            *reinterpret_cast<const unsigned*>(&r1));
        };
        rounded[lr * 32 + (fg ^ (lr & 15))] = sum_one(live[lr] != 0, false);
        rounded[(lr + 1) * 32 + (fg ^ ((lr + 1) & 15))] = sum_one(live[lr + 1] != 0, true);
      }
    };
    reduce_pair(raw0, fg0, lr0);
    reduce_pair(raw1, fg1, lr1);
  }

  __syncthreads();
  auto* out_bf16 = static_cast<__nv_bfloat16*>(p.dq);
  for (int k = tid; k < 2048; k += blockDim.x) {
    const int lr = k >> 4, c8 = k & 15;
    const int64_t row = int64_t(qt) * 128 + lr;
    if (row < p.q_length) {
      const int fg0 = c8 * 2, fg1 = fg0 + 1;
      const uint2 u0 = rounded[lr * 32 + (fg0 ^ (lr & 15))];
      const uint2 u1 = rounded[lr * 32 + (fg1 ^ (lr & 15))];
      const int64_t out =
          ((int64_t(b) * p.q_length + row) * p.query_heads + int64_t(hk) * p.group + g) * 128 +
          c8 * 8;
      *reinterpret_cast<uint4*>(out_bf16 + out) = make_uint4(u0.x, u0.y, u1.x, u1.y);
    }
  }
}
#endif

bool Valid(const Params& p, const FusedCohortScratch& s) {
  return ValidFusedStripes(s) && p.qk_dim == 128 && p.value_dim == 128 &&
      p.batch > 0 && p.batch <= 65535 &&
      p.q_length > 0 && p.q_length <= INT_MAX &&
      p.total_length > 0 && p.total_length <= INT_MAX &&
      p.group > 0 && p.group <= 65535 && p.kv_heads > 0 &&
      p.query_heads == p.group * p.kv_heads &&
      p.row_lo && p.row_hi && !p.q_segment && !p.k_segment &&
      s.nqt == (p.q_length + 127) / 128 &&
      s.nkt == (p.total_length + 127) / 128 &&
      s.nkt <= (48 * 1024 / int(sizeof(int)) - 256) &&
      s.dq && s.pairs && s.turns && s.counter &&
      (!SCA_H6_SKIP_CLEAR || s.ranges) &&
      (!SCA_H14_PERSIST || (s.epochs && s.stripes_done && s.live_epoch_base && s.present_masks && p.dq)) &&
      (p.element == Element::kHalf || p.element == Element::kBFloat16);
}

// One CTA owns one query tile and computes its complete sparse contributor
// order. No scheduling-dependent operation participates in that order.
template<int Stripes>
__global__ __launch_bounds__(128) void BuildPairs(Params p, FusedCohortScratch s) {
  __shared__ int lows[128], highs[128];
  __shared__ int s_min_lo[4], s_max_hi[4], s_max_lo[4], s_min_hi[4];
  extern __shared__ int admitted[];
  const int qt = blockIdx.x, b = blockIdx.y, t = threadIdx.x;
  const int64_t row = int64_t(qt) * 128 + t;
  int lo = 1, hi = 0;
  if (row < p.q_length) {
    const int64_t i = int64_t(b) * p.q_length + row;
    lo = max(0, p.row_lo[i]);
    hi = min(int(p.total_length - 1), p.row_hi[i]);
  }
  lows[t] = lo;
  highs[t] = hi;
  const bool row_live = (lo <= hi);
  const int w_min_lo = __reduce_min_sync(0xffffffffu, row_live ? lo : INT_MAX);
  const int w_max_hi = __reduce_max_sync(0xffffffffu, row_live ? hi : -1);
  const int w_max_lo = __reduce_max_sync(0xffffffffu, row_live ? lo : INT_MAX);
  const int w_min_hi = __reduce_min_sync(0xffffffffu, row_live ? hi : -1);
  if ((t & 31) == 0) {
    const int w = t >> 5;
    s_min_lo[w] = w_min_lo;
    s_max_hi[w] = w_max_hi;
    s_max_lo[w] = w_max_lo;
    s_min_hi[w] = w_min_hi;
  }
  __syncthreads();
  const int tile_min_lo = min(min(s_min_lo[0], s_min_lo[1]), min(s_min_lo[2], s_min_lo[3]));
  const int tile_max_hi = max(max(s_max_hi[0], s_max_hi[1]), max(s_max_hi[2], s_max_hi[3]));
  const int tile_max_lo = max(max(s_max_lo[0], s_max_lo[1]), max(s_max_lo[2], s_max_lo[3]));
  const int tile_min_hi = min(min(s_min_hi[0], s_min_hi[1]), min(s_min_hi[2], s_min_hi[3]));
  const int kt_begin = (tile_min_lo <= tile_max_hi) ? (tile_min_lo >> 7) : s.nkt;
  const int kt_end = (tile_min_lo <= tile_max_hi) ? min(s.nkt - 1, tile_max_hi >> 7) : -1;

  for (int kt = t; kt < s.nkt; kt += 128) {
    if (kt < kt_begin || kt > kt_end) {
      admitted[kt] = 0;
      s.pairs[(int64_t(b) * s.nkt + kt) * s.nqt + qt] = -1;
      continue;
    }
    const int64_t kl = int64_t(kt) * 128;
    const int64_t kh = (kl + 127 < p.total_length) ? kl + 127 : p.total_length - 1;
    if (tile_max_lo <= kl && tile_min_hi >= kh) {
      admitted[kt] = 3;
      continue;
    }
    int live = 0, full = 1;
    for (int r = 0; r < 128; ++r) {
      if (lows[r] <= highs[r] && lows[r] <= kh && highs[r] >= kl) live = 1;
      if (lows[r] > kl || highs[r] < kh) full = 0;
    }
    admitted[kt] = live ? (2 | full) : 0;
    if (!live) {
      s.pairs[(int64_t(b) * s.nkt + kt) * s.nqt + qt] = -1;
    }
  }
  __syncthreads();
  if (t == 0) {
    __shared__ int ordinal[4];
    __shared__ int last_kt[4];
    #pragma unroll
    for (int st = 0; st < Stripes; ++st) { ordinal[st] = 0; last_kt[st] = -1; }
    for (int kt = kt_begin; kt <= kt_end; ++kt) {
      const int st = kt % Stripes;
      if (admitted[kt]) {
        s.pairs[(int64_t(b) * s.nkt + kt) * s.nqt + qt] =
            ((ordinal[st]++ << 1) | (admitted[kt] & 1));
        last_kt[st] = kt;
      }
    }
    #pragma unroll
    for (int st = 0; st < Stripes; ++st) {
      if (last_kt[st] >= 0) {
        s.pairs[(int64_t(b) * s.nkt + last_kt[st]) * s.nqt + qt] |= (1 << 30);
      }
    }
#if SCA_H6_SKIP_CLEAR || SCA_H14_PERSIST
    int present = 0;
    #pragma unroll
    for (int stripe = 0; stripe < Stripes; ++stripe)
      if (ordinal[stripe]) present |= 1 << stripe;
    if (s.present_masks) {
      s.present_masks[int64_t(b) * s.nqt + qt] = present;
    } else if (s.ranges) {
      s.ranges[int64_t(p.batch) * s.nkt * 2 + int64_t(b) * s.nqt + qt] = present;
    }
#endif
  }
#if SCA_H14_PERSIST
  // Dead rows (including wholly contributor-free tiles) never reach the inline
  // finalizer. Zero their DPS dQ without touching any live-row output.
  if (row < p.q_length && lo > hi) {
    uint4* out = reinterpret_cast<uint4*>(p.dq);
    const int64_t base = (int64_t(b) * p.q_length + row) * p.query_heads * 16;
    for (int64_t i = 0; i < p.query_heads * 16; ++i)
      out[base + i] = make_uint4(0, 0, 0, 0);
  }
#endif
}

__global__ void BuildKtRanges(FusedCohortScratch s, int batch) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<batch*s.nkt) {
    int first=s.nqt,last=-1;
    for(int qt=0;qt<s.nqt;++qt) if(s.pairs[int64_t(i)*s.nqt+qt]>=0) {
      first=min(first,qt);last=qt;
    }
    s.ranges[2*i]=first;s.ranges[2*i+1]=last;
  }
#if SCA_H14_PERSIST
  if(s.live_epoch_base && s.present_masks && i < s.nqt) {
    int acc = 0;
    for(int b = 0; b < batch; ++b) {
      s.live_epoch_base[int64_t(b) * s.nqt + i] = acc;
      if(s.present_masks[int64_t(b) * s.nqt + i] != 0) ++acc;
    }
  }
#endif
}

__global__ void InitCohort(FusedCohortScratch s, int64_t turn_count, int64_t ep_per_slot, int64_t epoch_count) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < turn_count) s.turns[i] = 0;
#if SCA_H14_PERSIST
  if (i < epoch_count) {
    s.epochs[i] = static_cast<int32_t>(i / ep_per_slot);
    s.stripes_done[i] = 0;
  }
#elif !SCA_H6_SKIP_CLEAR
#if SCA_H36_FP16_DQ
  if (i < turn_count * 2048) reinterpret_cast<uint4*>(s.dq)[i] = make_uint4(0,0,0,0);
#else
  if (i < turn_count * 4096) reinterpret_cast<float4*>(s.dq)[i] = make_float4(0,0,0,0);
#endif
#endif
  if (i == 0) *s.counter = 0;
}

template <typename T> __device__ T Round(float x);
template <> __device__ __half Round<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __nv_bfloat16 Round<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

template <typename T>
__global__ void Finalize(Params p, FusedCohortScratch s, int b, int hk) {
  const int qt = blockIdx.x, g = blockIdx.y;
  __shared__ int contributors;
  if (threadIdx.x == 0) {
    contributors = 0;
    for (int kt = 0; kt < s.nkt; ++kt) {
      if (s.pairs[(int64_t(b) * s.nkt + kt) * s.nqt + qt] >= 0) {
        contributors = 1;
        break;
      }
    }
  }
  __syncthreads();
  T* out = static_cast<T*>(p.dq);
  for (int i = threadIdx.x * 8; i < 128 * 128; i += blockDim.x * 8) {
    const int64_t row = int64_t(qt) * 128 + i / 128;
    if (row >= p.q_length) continue;
    const int64_t ri = int64_t(b) * p.q_length + row;
    const int lo = max(0, p.row_lo[ri]);
    const int hi = min(int(p.total_length - 1), p.row_hi[ri]);
    float4 a=make_float4(0.f,0.f,0.f,0.f), c=a;
    if (contributors && lo <= hi) {
      const int64_t si = (int64_t(qt) * p.group + g) * 16384 + i;
      a=*reinterpret_cast<const float4*>(s.dq+si);
      c=*reinterpret_cast<const float4*>(s.dq+si+4);
      a.x*=p.scale; a.y*=p.scale; a.z*=p.scale; a.w*=p.scale;
      c.x*=p.scale; c.y*=p.scale; c.z*=p.scale; c.w*=p.scale;
    }
    union Pack { T v[8]; uint4 u; } packed;
    packed.v[0]=Round<T>(a.x); packed.v[1]=Round<T>(a.y);
    packed.v[2]=Round<T>(a.z); packed.v[3]=Round<T>(a.w);
    packed.v[4]=Round<T>(c.x); packed.v[5]=Round<T>(c.y);
    packed.v[6]=Round<T>(c.z); packed.v[7]=Round<T>(c.w);
    const int64_t oi = (ri * p.query_heads + int64_t(hk) * p.group + g) * 128 + i % 128;
    *reinterpret_cast<uint4*>(out+oi)=packed.u;
  }
}
// Scratch float4s are feature-group-major; transpose rounded values through
// shared memory so both scratch reads and production-output writes coalesce.
template <typename T>
__global__ void FinalizeAoS4(Params p, FusedCohortScratch s, int b, int hk) {
  const int qt = blockIdx.x, g = blockIdx.y;
  __shared__ int contributors;
  __shared__ uint2 rounded[128 * 32];
  if (threadIdx.x == 0) {
    contributors = 0;
    for (int kt = 0; kt < s.nkt; ++kt) {
      if (s.pairs[(int64_t(b) * s.nkt + kt) * s.nqt + qt] >= 0) {
        contributors = 1;
        break;
      }
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 32 * 128; i += blockDim.x) {
    const int feature_group = i / 128, local_row = i % 128;
    const int64_t row = int64_t(qt) * 128 + local_row;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
    if (contributors && row < p.q_length) {
      const int64_t ri = int64_t(b) * p.q_length + row;
      const int lo = max(0, p.row_lo[ri]);
      const int hi = min(int(p.total_length - 1), p.row_hi[ri]);
      if (lo <= hi) {
        const int64_t si = (int64_t(qt) * p.group + g) * 16384 + i * 4;
        a = *reinterpret_cast<const float4*>(s.dq + si);
        a.x *= p.scale; a.y *= p.scale;
        a.z *= p.scale; a.w *= p.scale;
      }
    }
    union Pack { T v[4]; uint2 u; } packed;
    packed.v[0] = Round<T>(a.x); packed.v[1] = Round<T>(a.y);
    packed.v[2] = Round<T>(a.z); packed.v[3] = Round<T>(a.w);
    rounded[local_row * 32 + (feature_group ^ (local_row & 15))] = packed.u;
  }
  __syncthreads();
  T* out = static_cast<T*>(p.dq);
  for (int i = threadIdx.x; i < 128 * 32; i += blockDim.x) {
    const int local_row = i / 32, feature_group = i % 32;
    const int64_t row = int64_t(qt) * 128 + local_row;
    if (row >= p.q_length) continue;
    const int64_t ri = int64_t(b) * p.q_length + row;
    const int64_t oi = (ri * p.query_heads + int64_t(hk) * p.group + g) * 128
        + feature_group * 4;
    *reinterpret_cast<uint2*>(out + oi) =
        rounded[local_row * 32 + (feature_group ^ (local_row & 15))];
  }
}
}  // namespace

cudaError_t LaunchH36ScanKv(const UmmaLaunchParams& launch, const FusedCohortScratch& s,
                            cudaStream_t stream) {
#if SCA_H36_FP16_DQ
  const Params& p = launch.params;
  if (!s.h36_partials || p.element != Element::kBFloat16) return cudaErrorInvalidValue;
  const dim3 grid(SCA_H39_KV_PARTS, unsigned(p.batch));
  H36ScanKv<<<grid, 256, 0, stream>>>(p, s);
  return cudaGetLastError();
#else
  (void)launch; (void)s; (void)stream; return cudaSuccess;
#endif
}

cudaError_t LaunchH36TileScales(const UmmaLaunchParams& launch, const FusedCohortScratch& s,
                                cudaStream_t stream) {
#if SCA_H36_FP16_DQ
  const Params& p = launch.params;
  if (!s.h36_scales || !s.h36_partials || !p.dy || !p.delta || !p.row_lo || !p.row_hi ||
      p.element != Element::kBFloat16 || p.qk_dim != 128 || p.value_dim != 128 ||
      p.group <= 0 || p.kv_heads <= 0 || p.query_heads != p.group * p.kv_heads)
    return cudaErrorInvalidValue;
  const dim3 grid(unsigned(s.nqt), unsigned(p.batch));
  H36ScanTileAndChoose<<<grid, 256, 0, stream>>>(p, s);
  return cudaGetLastError();
#else
  (void)launch; (void)s; (void)stream; return cudaSuccess;
#endif
}

cudaError_t LaunchH36Scales(const UmmaLaunchParams& launch, const FusedCohortScratch& s,
                            cudaStream_t stream) {
#if SCA_H36_FP16_DQ
  cudaError_t e = LaunchH36ScanKv(launch, s, stream);
  if (e != cudaSuccess) return e;
  return LaunchH36TileScales(launch, s, stream);
#else
  (void)launch; (void)s; (void)stream; return cudaSuccess;
#endif
}

cudaError_t LaunchFusedCohortMetadata(const UmmaLaunchParams& launch,
                                    const FusedCohortScratch& s,
                                    cudaStream_t stream) {
  const Params& p = launch.params;
  if (!Valid(p, s)) return cudaErrorInvalidValue;
#if (SCA_H14_ADAPTIVE || SCA_H36_RUNTIME_STRIPES) && !SCA_H14_PERSIST
  if (s.stripes == 1)
    BuildPairs<1><<<dim3(s.nqt, unsigned(p.batch)), 128, size_t(s.nkt) * sizeof(int), stream>>>(p, s);
  else if (s.stripes == 2)
    BuildPairs<2><<<dim3(s.nqt, unsigned(p.batch)), 128, size_t(s.nkt) * sizeof(int), stream>>>(p, s);
  else
#endif
    BuildPairs<SCA_H6_STRIPES><<<dim3(s.nqt, unsigned(p.batch)), 128,
               size_t(s.nkt) * sizeof(int), stream>>>(p, s);
  cudaError_t e=cudaGetLastError();
  if(e!=cudaSuccess) return e;
  if(s.ranges) {
    const int64_t n = (int64_t(p.batch) * s.nkt > int64_t(s.nqt))
        ? int64_t(p.batch) * s.nkt : int64_t(s.nqt);
    BuildKtRanges<<<unsigned((n + 127) / 128), 128, 0, stream>>>(s, int(p.batch));
  }
  return cudaGetLastError();
}

cudaError_t LaunchFusedCohortInit(const UmmaLaunchParams& launch,
                                const FusedCohortScratch& s,
                                cudaStream_t stream) {
  const Params& p = launch.params;
  if (!Valid(p, s)) return cudaErrorInvalidValue;
  const int64_t slots = SCA_H14_PERSIST ? SCA_H14_SLOTS : 1;
  const int64_t turn_count = int64_t(s.nqt) * p.group * FusedStripeCount(s) * slots;
  const int64_t ep_per_slot = int64_t(s.nqt) * p.group;
  const int64_t epoch_count = ep_per_slot * slots;
  const int64_t max_cnt = turn_count > epoch_count ? turn_count : epoch_count;
  const int64_t init_count = (SCA_H6_SKIP_CLEAR || SCA_H14_PERSIST)
      ? max_cnt : turn_count * 4096;
  InitCohort<<<unsigned((init_count + 255) / 256), 256, 0, stream>>>(s, turn_count, ep_per_slot, epoch_count);
  return cudaGetLastError();
}

template<int Stripes>
cudaError_t LaunchFusedCohortFinalizeT(const UmmaLaunchParams& launch,
                                    const FusedCohortScratch& s,
                                    int b, int hk, cudaStream_t stream) {
  const Params& p = launch.params;
  if (!Valid(p, s) || !p.dq || b < 0 || b >= p.batch || hk < 0 || hk >= p.kv_heads)
    return cudaErrorInvalidValue;
  const int* masks = SCA_H6_SKIP_CLEAR ? s.ranges + int64_t(p.batch) * s.nkt * 2 : nullptr;
#if SCA_H36_FP16_DQ
  if(!s.h36_scales || p.element!=Element::kBFloat16) return cudaErrorInvalidValue;
  H36Finalize<Stripes><<<unsigned(int64_t(s.nqt)*p.group),256,0,stream>>>(p,s,b,hk,masks);
  return cudaGetLastError();
#else
#if XATTN_FUSED_AOS4
  const unsigned grid = unsigned(int64_t(s.nqt) * p.group);
  if (p.element == Element::kBFloat16)
    h6::FinalizeReduceDqAoS4<__nv_bfloat16,Stripes><<<grid, 256, 0, stream>>>(p, s.dq, b, hk, masks);
  else
    h6::FinalizeReduceDqAoS4<__half,Stripes><<<grid, 256, 0, stream>>>(p, s.dq, b, hk, masks);
#else
  const unsigned grid = unsigned((int64_t(s.nqt) * p.group * 4096 + 255) / 256);
  if (p.element == Element::kBFloat16)
    h6::FinalizeReduceDqKernel<__nv_bfloat16,Stripes><<<grid, 256, 0, stream>>>(p, s.dq, b, hk, masks);
  else
    h6::FinalizeReduceDqKernel<__half,Stripes><<<grid, 256, 0, stream>>>(p, s.dq, b, hk, masks);
#endif
  return cudaGetLastError();
#endif
}

cudaError_t LaunchFusedCohortFinalize(const UmmaLaunchParams& launch,
                                    const FusedCohortScratch& s,
                                    int b, int hk, cudaStream_t stream) {
#if (SCA_H14_ADAPTIVE || SCA_H36_RUNTIME_STRIPES) && !SCA_H14_PERSIST
  if (s.stripes == 1) return LaunchFusedCohortFinalizeT<1>(launch, s, b, hk, stream);
  if (s.stripes == 2) return LaunchFusedCohortFinalizeT<2>(launch, s, b, hk, stream);
#endif
  return LaunchFusedCohortFinalizeT<SCA_H6_STRIPES>(launch, s, b, hk, stream);
}

}  // namespace xattn::ops::flash_sca_native::umma
