#include "flash_sca/native/fused_cohort.h"
#include "flash_sca/native/h6_striped.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cstring>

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
__device__ __forceinline__ unsigned H36AbsBf16U4WithNf(const uint4& x, unsigned& nf) {
  nf |= (((x.x & 0x7f807f80u) + 0x00800080u) |
         ((x.y & 0x7f807f80u) + 0x00800080u) |
         ((x.z & 0x7f807f80u) + 0x00800080u) |
         ((x.w & 0x7f807f80u) + 0x00800080u)) & 0x80008000u;
  return H36AbsBf16U4(x);
}
__device__ __forceinline__ unsigned H36WarpMax(unsigned v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ unsigned H36WarpOr(unsigned v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ unsigned H36Sub16Max(unsigned v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}
__device__ __forceinline__ unsigned H36Sub16Or(unsigned v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) v |= __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ int H36ComputeShift(unsigned mv, unsigned mk, unsigned bdo, unsigned mdl) {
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
  return shift;
}

// Per-(b, kt) KV max-abs + non-finite bit scan: stores [B, Hkv, nkt, 2] where each entry is
// (max_finite_bf16_abs << 16) | has_nonfinite_bit. Enables exact per-segment KV magnitude bounds
// without cross-BOS leakage and provides O(1) non-finite K detection to K2CoreBody.
__global__ void __launch_bounds__(256) H36ScanKv(Params p, FusedCohortScratch s) {
  const int kt = blockIdx.x;
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int Hkv = p.kv_heads;
  const int64_t kb = int64_t(kt) * 128;
  const bool is_prev = (p.prev_length > 0 && kb < p.prev_length);
  const Operand& op_v = is_prev ? p.prev_v : p.v;
  const Operand& op_k = is_prev ? p.prev_k : p.k;
  const int64_t local_row0 = is_prev ? kb : (kb - p.prev_length);
  const int64_t seq_len = is_prev ? p.prev_length : p.k_length;
  const int rows_in_tile = static_cast<int>(min(int64_t(128), max(int64_t(0), seq_len - local_row0)));

  auto is_contig_kv = [&](const Operand& op) {
    return (Hkv <= 1 || op.head_stride == 128) &&
           (seq_len <= 1 || op.row_stride == int64_t(Hkv) * 128) &&
           (p.batch <= 1 || op.batch_stride == seq_len * Hkv * 128);
  };
  const bool kv_contig = (rows_in_tile > 0) && is_contig_kv(op_v) && is_contig_kv(op_k);
  const bool kv_aligned = (rows_in_tile > 0) &&
      ((reinterpret_cast<uintptr_t>(op_v.ptr) & 15u) == 0) &&
      ((reinterpret_cast<uintptr_t>(op_k.ptr) & 15u) == 0);

  if (Hkv <= 16 && kv_aligned && kv_contig) {
    const int rows_per_blk = 16 / Hkv;
    const int active_sw = rows_per_blk * Hkv;
    const int sw = t >> 4;
    const int col_u4 = t & 15;
    unsigned mv = 0, mk = 0, nfv = 0, nfk = 0;
    if (sw < active_sw) {
      const int hk = sw % Hkv;
      const int r_init = sw / Hkv;
      const int64_t row_stride_u4 = int64_t(Hkv) * 16;
      const int64_t base_u4 = (int64_t(b) * seq_len + local_row0) * row_stride_u4 + hk * 16 + col_u4;
      const uint4* __restrict__ v_ptr = static_cast<const uint4*>(op_v.ptr) + base_u4;
      const uint4* __restrict__ k_ptr = static_cast<const uint4*>(op_k.ptr) + base_u4;
      int r = r_init;
      for (; r + rows_per_blk < rows_in_tile; r += rows_per_blk * 2) {
        const uint4 va = __ldg(v_ptr + int64_t(r) * row_stride_u4);
        const uint4 vb = __ldg(v_ptr + int64_t(r + rows_per_blk) * row_stride_u4);
        mv = max(mv, max(H36AbsBf16U4WithNf(va, nfv), H36AbsBf16U4WithNf(vb, nfv)));
        const uint4 ka = __ldg(k_ptr + int64_t(r) * row_stride_u4);
        const uint4 kb_u4 = __ldg(k_ptr + int64_t(r + rows_per_blk) * row_stride_u4);
        mk = max(mk, max(H36AbsBf16U4WithNf(ka, nfk), H36AbsBf16U4WithNf(kb_u4, nfk)));
      }
      if (r < rows_in_tile) {
        mv = max(mv, H36AbsBf16U4WithNf(__ldg(v_ptr + int64_t(r) * row_stride_u4), nfv));
        mk = max(mk, H36AbsBf16U4WithNf(__ldg(k_ptr + int64_t(r) * row_stride_u4), nfk));
      }
    }
    mv = H36Sub16Max(mv);
    mk = H36Sub16Max(mk);
    nfv = H36Sub16Or(nfv);
    nfk = H36Sub16Or(nfk);
    __shared__ unsigned sm_v[16], sm_k[16], sm_nfv[16], sm_nfk[16];
    if (col_u4 == 0) {
      sm_v[sw] = (sw < active_sw) ? mv : 0u;
      sm_k[sw] = (sw < active_sw) ? mk : 0u;
      sm_nfv[sw] = (sw < active_sw) ? nfv : 0u;
      sm_nfk[sw] = (sw < active_sw) ? nfk : 0u;
    }
    __syncthreads();
    if (t < Hkv) {
      unsigned bv = 0, bk = 0, bnfv = 0, bnfk = 0;
      for (int g = t; g < active_sw; g += Hkv) {
        bv = max(bv, sm_v[g]);
        bk = max(bk, sm_k[g]);
        bnfv |= sm_nfv[g];
        bnfk |= sm_nfk[g];
      }
      const int64_t out = ((int64_t(b) * Hkv + t) * s.nkt + kt) * 2;
      s.h36_partials[out + 0] = (bv << 16) | (bnfv != 0u ? 1u : 0u);
      s.h36_partials[out + 1] = (bk << 16) | (bnfk != 0u ? 1u : 0u);
    }
  } else {
    const int row_lane = t >> 4, col_u4 = t & 15;
    __shared__ unsigned sm_v[8], sm_k[8], sm_nfv[8], sm_nfk[8];
    for (int hk = 0; hk < Hkv; ++hk) {
      unsigned mv = 0, mk = 0, nfv = 0, nfk = 0;
      auto scan_hk = [&](const Operand& op, unsigned& acc, unsigned& nf) {
        if (rows_in_tile <= 0) return;
        const auto* sc = static_cast<const unsigned short*>(op.ptr);
        const bool aligned = (reinterpret_cast<uintptr_t>(op.ptr) & 15u) == 0 &&
                             (p.batch <= 1 || (op.batch_stride & 7) == 0) &&
                             (seq_len <= 1 || (op.row_stride & 7) == 0) &&
                             (Hkv <= 1 || (op.head_stride & 7) == 0);
        if (aligned) {
          for (int r = row_lane; r < rows_in_tile; r += 16) {
            const int64_t off = int64_t(b) * op.batch_stride + (local_row0 + r) * op.row_stride +
                                int64_t(hk) * op.head_stride + col_u4 * 8;
            acc = max(acc, H36AbsBf16U4WithNf(__ldg(reinterpret_cast<const uint4*>(sc + off)), nf));
          }
        } else {
          for (int r = row_lane; r < rows_in_tile; r += 16) {
            const int64_t elem_off = int64_t(b) * op.batch_stride + (local_row0 + r) * op.row_stride +
                                     int64_t(hk) * op.head_stride + col_u4 * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const unsigned raw = sc[elem_off + e];
              if ((raw & 0x7f80u) == 0x7f80u) nf |= 1u;
              else acc = max(acc, raw & 0x7fffu);
            }
          }
        }
      };
      scan_hk(op_v, mv, nfv);
      scan_hk(op_k, mk, nfk);
      mv = H36WarpMax(mv);
      mk = H36WarpMax(mk);
      nfv = H36WarpOr(nfv);
      nfk = H36WarpOr(nfk);
      if ((t & 31) == 0) {
        sm_v[t >> 5] = mv;
        sm_k[t >> 5] = mk;
        sm_nfv[t >> 5] = nfv;
        sm_nfk[t >> 5] = nfk;
      }
      __syncthreads();
      if (t == 0) {
        unsigned bv = 0, bk = 0, bnfv = 0, bnfk = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          bv = max(bv, sm_v[w]);
          bk = max(bk, sm_k[w]);
          bnfv |= sm_nfv[w];
          bnfk |= sm_nfk[w];
        }
        const int64_t out = ((int64_t(b) * Hkv + hk) * s.nkt + kt) * 2;
        s.h36_partials[out + 0] = (bv << 16) | (bnfv != 0u ? 1u : 0u);
        s.h36_partials[out + 1] = (bk << 16) | (bnfk != 0u ? 1u : 0u);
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

  // Exact per-row [row_lo[r], row_hi[r]] KV magnitude bounds so neither future causal keys,
  // out-of-window past keys, prior-segment keys, nor another row's dO/delta can alter row r's
  // FP16-dQ shift. Interior aligned 128-key tiles read O(1) precomputed h36_partials; unique
  // partial boundary tiles are scanned once per tile into SMEM and reduced via prefix/suffix/subrange.
  __shared__ uint8_t live[128];
  __shared__ int row_lo_s[128], row_hi_s[128];
  __shared__ int16_t row_full_id[128], row_l_pid[128], row_r_pid[128];
  __shared__ int u_flo[128], u_fhi[128];
  __shared__ int u_pkt[256];
  __shared__ uint8_t u_pkt_min[256], u_pkt_max[256];
  __shared__ int sm_nfull, sm_npkt;
  __shared__ unsigned sm_any_live, sm_all_live;
  __shared__ uint16_t row_kv_v[16][128], row_kv_k[16][128];
  __shared__ uint16_t pkt_v[16][128], pkt_k[16][128];
  __shared__ uint16_t scan_v[16][128], scan_k[16][128];
  __shared__ int8_t sm_sh[16][128];

  if (t == 0) {
    sm_any_live = 0u;
    sm_all_live = 1u;
  }
  __syncthreads();

  if (t < 128) {
    const int64_t row = r0 + t;
    int lo = 1, hi = 0;
    uint8_t ok = 0;
    if (row < p.q_length) {
      const int64_t ri = int64_t(b) * p.q_length + row;
      lo = max(0, p.row_lo[ri]);
      hi = min(int(p.total_length - 1), p.row_hi[ri]);
      ok = (lo <= hi) ? 1 : 0;
    }
    row_lo_s[t] = lo;
    row_hi_s[t] = hi;
    live[t] = ok;
    if (ok) atomicOr(&sm_any_live, 1u);
    else atomicAnd(&sm_all_live, 0u);
  }
  __syncthreads();

  const int64_t tile_hq_base = (int64_t(b) * s.nqt + qt) * Hq;
  if (sm_any_live == 0u) {
    for (int hq = t; hq < Hq; hq += 256) s.h36_do_nf[tile_hq_base + hq] = 0;
    const uint32_t zero_u32 = 0u;
    for (int i = t; i < Hq * 32; i += 256) {
      std::memcpy(s.h36_shifts + tile_hq_base * 128 + i * 4, &zero_u32, sizeof(zero_u32));
    }
    return;
  }

  if (t == 0) {
    int nfull = 0;
    int npkt = 0;
    auto add_pkt = [&](int kt, int a, int b_off) -> int16_t {
      for (int i = npkt - 1; i >= 0; --i) {
        if (u_pkt[i] == kt) {
          if (a < u_pkt_min[i]) u_pkt_min[i] = static_cast<uint8_t>(a);
          if (b_off > u_pkt_max[i]) u_pkt_max[i] = static_cast<uint8_t>(b_off);
          return static_cast<int16_t>(i);
        }
      }
      const int id = npkt++;
      u_pkt[id] = kt;
      u_pkt_min[id] = static_cast<uint8_t>(a);
      u_pkt_max[id] = static_cast<uint8_t>(b_off);
      return static_cast<int16_t>(id);
    };
    for (int r = 0; r < 128; ++r) {
      row_full_id[r] = -1;
      row_l_pid[r] = -1;
      row_r_pid[r] = -1;
      if (!live[r]) continue;
      const int lo = row_lo_s[r];
      const int hi = row_hi_s[r];
      const int kt_lo = lo >> 7;
      const int kt_hi = hi >> 7;
      const int flo = ((lo & 127) == 0) ? kt_lo : (kt_lo + 1);
      const int fhi = ((hi & 127) == 127) ? kt_hi : (kt_hi - 1);
      if (flo <= fhi) {
        int fid = -1;
        for (int i = nfull - 1; i >= 0; --i) {
          if (u_flo[i] == flo && u_fhi[i] == fhi) {
            fid = i;
            break;
          }
        }
        if (fid < 0) {
          fid = nfull++;
          u_flo[fid] = flo;
          u_fhi[fid] = fhi;
        }
        row_full_id[r] = static_cast<int16_t>(fid);
      }
      if (kt_lo == kt_hi) {
        if (flo > fhi) {
          row_l_pid[r] = add_pkt(kt_lo, lo & 127, hi & 127);
        }
      } else {
        if ((lo & 127) != 0) row_l_pid[r] = add_pkt(kt_lo, lo & 127, 127);
        if ((hi & 127) != 127) row_r_pid[r] = add_pkt(kt_hi, 0, hi & 127);
      }
    }
    sm_nfull = nfull;
    sm_npkt = npkt;
  }
  __syncthreads();

  const int nfull = sm_nfull;
  const int npkt = sm_npkt;
  const bool dy_aligned = (reinterpret_cast<uintptr_t>(p.dy) & 15u) == 0;
  const auto* __restrict__ dy_vec = static_cast<const uint4*>(p.dy);
  const auto* dy_sc = static_cast<const unsigned short*>(p.dy);
  const int col_u4 = t & 15;
  const int dh = t >> 4;
  const int64_t row_stride_u4 = int64_t(Hq) * 16;
  const bool fast_all_live = dy_aligned && (sm_all_live != 0u) && (r0 + 128 <= p.q_length);

  for (int hk0 = 0; hk0 < Hkv; hk0 += 16) {
    const int count_hk = min(16, Hkv - hk0);
    const int hk = hk0 + dh;
    const bool valid_hk = hk < Hkv;

    // 1. Reduce each unique interior full-tile interval [u_flo, u_fhi] in parallel across 16 lanes.
    if (nfull > 0) {
      const int64_t kv_base = valid_hk ? ((int64_t(b) * Hkv + hk) * s.nkt * 2) : 0;
      for (int fid = 0; fid < nfull; ++fid) {
        unsigned mv = 0u, mk = 0u;
        if (valid_hk) {
          const int flo = u_flo[fid];
          const int fhi = u_fhi[fid];
          for (int kt = flo + col_u4; kt <= fhi; kt += 16) {
            mv = max(mv, s.h36_partials[kv_base + int64_t(kt) * 2 + 0] >> 16);
            mk = max(mk, s.h36_partials[kv_base + int64_t(kt) * 2 + 1] >> 16);
          }
        }
        mv = H36Sub16Max(mv);
        mk = H36Sub16Max(mk);
        if (col_u4 == 0 && valid_hk) {
          scan_v[dh][fid] = static_cast<uint16_t>(mv);
          scan_k[dh][fid] = static_cast<uint16_t>(mk);
        }
      }
      __syncthreads();
    }
    for (int idx = t; idx < count_hk * 128; idx += 256) {
      const int d = idx >> 7;
      const int r = idx & 127;
      const int fid = static_cast<int>(row_full_id[r]);
      row_kv_v[d][r] = (fid >= 0) ? scan_v[d][fid] : uint16_t(0);
      row_kv_k[d][r] = (fid >= 0) ? scan_k[d][fid] : uint16_t(0);
    }
    __syncthreads();

    // 2. Scan each unique partial 128-key boundary tile once and fold exact per-row ranges.
    for (int pid = 0; pid < npkt; ++pid) {
      const int p_kt = u_pkt[pid];
      const int p_min = static_cast<int>(u_pkt_min[pid]);
      const int p_max = static_cast<int>(u_pkt_max[pid]);
      const int64_t kb = int64_t(p_kt) * 128;
      const bool is_prev = (p.prev_length > 0 && kb < p.prev_length);
      const Operand& op_v = is_prev ? p.prev_v : p.v;
      const Operand& op_k = is_prev ? p.prev_k : p.k;
      const int64_t local_row0 = is_prev ? kb : (kb - p.prev_length);
      const auto* sv = static_cast<const unsigned short*>(op_v.ptr);
      const auto* sk = static_cast<const unsigned short*>(op_k.ptr);
      const int64_t b_off_v = valid_hk ? (int64_t(b) * op_v.batch_stride + int64_t(hk) * op_v.head_stride + col_u4 * 8) : 0;
      const int64_t b_off_k = valid_hk ? (int64_t(b) * op_k.batch_stride + int64_t(hk) * op_k.head_stride + col_u4 * 8) : 0;
      const bool aligned_kv =
          ((reinterpret_cast<uintptr_t>(op_v.ptr) & 15u) == 0) &&
          ((reinterpret_cast<uintptr_t>(op_k.ptr) & 15u) == 0) &&
          ((op_v.batch_stride & 7) == 0) && ((op_v.row_stride & 7) == 0) && ((op_v.head_stride & 7) == 0) &&
          ((op_k.batch_stride & 7) == 0) && ((op_k.row_stride & 7) == 0) && ((op_k.head_stride & 7) == 0);

      for (int k_off = p_min; k_off <= p_max; ++k_off) {
        unsigned mv = 0u, mk = 0u;
        if (valid_hk) {
          const int64_t lr = local_row0 + k_off;
          const int64_t ov = b_off_v + lr * op_v.row_stride;
          const int64_t ok = b_off_k + lr * op_k.row_stride;
          if (aligned_kv) {
            mv = H36AbsBf16U4(__ldg(reinterpret_cast<const uint4*>(sv + ov)));
            mk = H36AbsBf16U4(__ldg(reinterpret_cast<const uint4*>(sk + ok)));
          } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              mv = max(mv, H36FiniteAbsBf16(sv[ov + e]));
              mk = max(mk, H36FiniteAbsBf16(sk[ok + e]));
            }
          }
        }
        mv = H36Sub16Max(mv);
        mk = H36Sub16Max(mk);
        if (col_u4 == 0 && valid_hk) {
          pkt_v[dh][k_off] = static_cast<uint16_t>(mv);
          pkt_k[dh][k_off] = static_cast<uint16_t>(mk);
        }
      }
      __syncthreads();

      if (p_min == 0) {
        if (t < count_hk) {
          unsigned rv = 0u, rk = 0u;
          for (int k = 0; k <= p_max; ++k) {
            rv = max(rv, static_cast<unsigned>(pkt_v[t][k]));
            rk = max(rk, static_cast<unsigned>(pkt_k[t][k]));
            scan_v[t][k] = static_cast<uint16_t>(rv);
            scan_k[t][k] = static_cast<uint16_t>(rk);
          }
        }
        __syncthreads();
        for (int idx = t; idx < count_hk * 128; idx += 256) {
          const int d = idx >> 7;
          const int r = idx & 127;
          if (row_r_pid[r] == pid) {
            const int hi_off = row_hi_s[r] & 127;
            row_kv_v[d][r] = max(row_kv_v[d][r], scan_v[d][hi_off]);
            row_kv_k[d][r] = max(row_kv_k[d][r], scan_k[d][hi_off]);
          }
          if (row_l_pid[r] == pid && (row_lo_s[r] & 127) == 0) {
            const int hi_off = row_hi_s[r] & 127;
            row_kv_v[d][r] = max(row_kv_v[d][r], scan_v[d][hi_off]);
            row_kv_k[d][r] = max(row_kv_k[d][r], scan_k[d][hi_off]);
          }
        }
        __syncthreads();
      }

      if (p_max == 127) {
        if (t < count_hk) {
          unsigned rv = 0u, rk = 0u;
          for (int k = 127; k >= p_min; --k) {
            rv = max(rv, static_cast<unsigned>(pkt_v[t][k]));
            rk = max(rk, static_cast<unsigned>(pkt_k[t][k]));
            scan_v[t][k] = static_cast<uint16_t>(rv);
            scan_k[t][k] = static_cast<uint16_t>(rk);
          }
        }
        __syncthreads();
      }

      for (int idx = t; idx < count_hk * 128; idx += 256) {
        const int d = idx >> 7;
        const int r = idx & 127;
        if (row_l_pid[r] == pid && (row_lo_s[r] & 127) != 0) {
          const int a = row_lo_s[r] & 127;
          const int b_off = ((row_lo_s[r] >> 7) == (row_hi_s[r] >> 7)) ? (row_hi_s[r] & 127) : 127;
          if (b_off == 127) {
            row_kv_v[d][r] = max(row_kv_v[d][r], scan_v[d][a]);
            row_kv_k[d][r] = max(row_kv_k[d][r], scan_k[d][a]);
          } else {
            unsigned rv = static_cast<unsigned>(row_kv_v[d][r]);
            unsigned rk = static_cast<unsigned>(row_kv_k[d][r]);
            for (int k = a; k <= b_off; ++k) {
              rv = max(rv, static_cast<unsigned>(pkt_v[d][k]));
              rk = max(rk, static_cast<unsigned>(pkt_k[d][k]));
            }
            row_kv_v[d][r] = static_cast<uint16_t>(rv);
            row_kv_k[d][r] = static_cast<uint16_t>(rk);
          }
        }
      }
      __syncthreads();
    }

    // 3. Scan dO and delta per query head belonging to [hk0, hk0 + count_hk) and emit exact per-row shifts.
    const int G = static_cast<int>(p.group);
    const int hq_start = hk0 * G;
    const int hq_end = min(Hq, (hk0 + count_hk) * G);
    for (int h0 = hq_start; h0 < hq_end; h0 += 16) {
      const int hq = h0 + dh;
      const int count_h = min(16, hq_end - h0);
      const bool valid_h = hq < hq_end;
      const int d_hk = valid_h ? (hq / G - hk0) : 0;
      const float* dl = valid_h ? (p.delta + (int64_t(b) * Hq + hq) * p.q_length + r0) : nullptr;
      unsigned nfdo = 0u;
      if (fast_all_live) {
        const uint4* __restrict__ base =
            dy_vec + (int64_t(b) * p.q_length + r0) * row_stride_u4 + int64_t(hq) * 16 + col_u4;
        for (int r = 0; r < 128; r += 2) {
          unsigned mag0 = 0u, mag1 = 0u;
          if (valid_h) {
            const uint4* p0 = base + int64_t(r) * row_stride_u4;
            const uint4 a0 = __ldg(p0);
            const uint4 b0 = __ldg(p0 + row_stride_u4);
            mag0 = H36AbsBf16U4WithNf(a0, nfdo);
            mag1 = H36AbsBf16U4WithNf(b0, nfdo);
          }
          mag0 = H36Sub16Max(mag0);
          mag1 = H36Sub16Max(mag1);
          if (col_u4 == 0 && valid_h) {
            const unsigned kv_v0 = static_cast<unsigned>(row_kv_v[d_hk][r]) << 16;
            const unsigned kv_k0 = static_cast<unsigned>(row_kv_k[d_hk][r]) << 16;
            const unsigned kv_v1 = static_cast<unsigned>(row_kv_v[d_hk][r + 1]) << 16;
            const unsigned kv_k1 = static_cast<unsigned>(row_kv_k[d_hk][r + 1]) << 16;
            sm_sh[dh][r] = static_cast<int8_t>(
                H36ComputeShift(kv_v0, kv_k0, mag0 << 16, H36FiniteAbsF32(dl[r])));
            sm_sh[dh][r + 1] = static_cast<int8_t>(
                H36ComputeShift(kv_v1, kv_k1, mag1 << 16, H36FiniteAbsF32(dl[r + 1])));
          }
        }
      } else {
        for (int r = 0; r < 128; ++r) {
          unsigned mag = 0u;
          const bool in_q = (r0 + r) < p.q_length;
          if (valid_h && in_q) {
            const int64_t idx = ((int64_t(b) * p.q_length + r0 + r) * Hq + hq) * 16 + col_u4;
            if (dy_aligned) {
              mag = H36AbsBf16U4WithNf(__ldg(dy_vec + idx), nfdo);
            } else {
#pragma unroll
              for (int e = 0; e < 8; ++e) {
                const unsigned raw = dy_sc[idx * 8 + e];
                if ((raw & 0x7f80u) == 0x7f80u) nfdo |= 1u;
                else mag = max(mag, raw & 0x7fffu);
              }
            }
          }
          mag = H36Sub16Max(mag);
          if (col_u4 == 0 && valid_h) {
            const unsigned kv_v = static_cast<unsigned>(row_kv_v[d_hk][r]) << 16;
            const unsigned kv_k = static_cast<unsigned>(row_kv_k[d_hk][r]) << 16;
            sm_sh[dh][r] = (live[r] != 0)
                ? static_cast<int8_t>(H36ComputeShift(kv_v, kv_k, mag << 16, H36FiniteAbsF32(dl[r])))
                : int8_t(0);
          }
        }
      }
      nfdo = H36Sub16Or(nfdo);
      if (col_u4 == 0 && valid_h) {
        s.h36_do_nf[tile_hq_base + hq] = (nfdo != 0u) ? 1 : 0;
      }
      __syncthreads();
      for (int w = t; w < count_h * 32; w += 256) {
        const int lh = w >> 5;
        const int c4 = w & 31;
        const int base_r = c4 << 2;
        const uint32_t packed =
            static_cast<uint32_t>(static_cast<uint8_t>(sm_sh[lh][base_r + 0])) |
            (static_cast<uint32_t>(static_cast<uint8_t>(sm_sh[lh][base_r + 1])) << 8) |
            (static_cast<uint32_t>(static_cast<uint8_t>(sm_sh[lh][base_r + 2])) << 16) |
            (static_cast<uint32_t>(static_cast<uint8_t>(sm_sh[lh][base_r + 3])) << 24);
        std::memcpy(s.h36_shifts + (tile_hq_base + h0 + lh) * 128 + base_r, &packed, sizeof(packed));
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ float H36ApplyScale(float x, float fwd_scale, float base_scale, int sh) {
  if (__builtin_expect(isfinite(fwd_scale) && (fwd_scale != 0.f || base_scale == 0.f), 1)) {
    return x * fwd_scale;
  }
  return static_cast<float>(static_cast<double>(x) * ldexp(static_cast<double>(base_scale), -sh));
}

__device__ __forceinline__ uint2 H36SumPack4(const uint2& v0, const uint2& v1,
                                             int present, float fwd_scale,
                                             float base_scale, int sh) {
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
  lo.x = H36ApplyScale(lo.x, fwd_scale, base_scale, sh);
  lo.y = H36ApplyScale(lo.y, fwd_scale, base_scale, sh);
  hi.x = H36ApplyScale(hi.x, fwd_scale, base_scale, sh);
  hi.y = H36ApplyScale(hi.y, fwd_scale, base_scale, sh);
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
  __shared__ int8_t row_sh[128];
  __shared__ float row_fwd[128];
  __shared__ uint2 rounded[128 * 32];

  if (tid < 128) {
    const int64_t row = int64_t(qt) * 128 + tid;
    uint8_t ok = 0;
    if (row < p.q_length) {
      const int64_t ri = int64_t(b) * p.q_length + row;
      ok = (max(0, p.row_lo[ri]) <= min(int(p.total_length - 1), p.row_hi[ri])) ? 1 : 0;
    }
    live[tid] = ok;
    const int sh = static_cast<int>(
        s.h36_shifts[((int64_t(b) * s.nqt + qt) * p.query_heads + int64_t(hk) * p.group + g) * 128 + tid]);
    row_sh[tid] = static_cast<int8_t>(sh);
    row_fwd[tid] = p.scale * __uint_as_float(static_cast<uint32_t>(127 - sh) << 23);
  }
  __syncthreads();

  const int present = masks ? masks[int64_t(b) * s.nqt + qt] : ((1 << Stripes) - 1);

  static_assert(XATTN_FUSED_AOS4 == 1, "H36Finalize requires AoS4 FP16 tile layout");
  const int64_t tile_stride_u4 = int64_t(s.nqt) * p.group * 2048;
  const int64_t tile_base_u4 = (int64_t(qt) * p.group + g) * 2048;
  const auto* dq_u4 = reinterpret_cast<const uint4*>(s.dq);

  // lr0 and lr1 depend only on (tid & 63) so hoist live, row_sh and row_fwd loads out of the loop.
  const int lr_fixed = (tid & 63) << 1;
  const bool live_lo = live[lr_fixed] != 0;
  const bool live_hi = live[lr_fixed + 1] != 0;
  const bool any_row = live_lo || live_hi;
  const int sh_lo = static_cast<int>(row_sh[lr_fixed]);
  const int sh_hi = static_cast<int>(row_sh[lr_fixed + 1]);
  const float sf_lo = row_fwd[lr_fixed];
  const float sf_hi = row_fwd[lr_fixed + 1];

  // Process 2 uint4s (4 rows x 4 features) per iteration so all stripes' LDG.128 loads
  // overlap in flight before FP32 reduction and BF16 packing.
  for (int base = tid; base < 2048; base += 512) {
    const int k0 = base;
    const int k1 = base + 256;
    const int fg0 = k0 >> 6;
    const int fg1 = k1 >> 6;

    uint4 raw0[Stripes] = {}, raw1[Stripes] = {};
#pragma unroll
    for (int st = 0; st < Stripes; ++st) {
      if (present & (1 << st)) {
        const int64_t sbase = int64_t(st) * tile_stride_u4 + tile_base_u4;
        if (any_row) {
          raw0[st] = dq_u4[sbase + k0];
          raw1[st] = dq_u4[sbase + k1];
        }
      }
    }

    auto reduce_pair = [&](const uint4 (&raw)[Stripes], int fg, int lr) {
      if constexpr (Stripes == 2) {
        const uint2 a0 = (present & 1) ? make_uint2(raw[0].x, raw[0].y) : make_uint2(0u, 0u);
        const uint2 b0 = (present & 2) ? make_uint2(raw[1].x, raw[1].y) : make_uint2(0u, 0u);
        const uint2 a1 = (present & 1) ? make_uint2(raw[0].z, raw[0].w) : make_uint2(0u, 0u);
        const uint2 b1 = (present & 2) ? make_uint2(raw[1].z, raw[1].w) : make_uint2(0u, 0u);
        const uint2 p0 = live_lo ? H36SumPack4(a0, b0, present, sf_lo, p.scale, sh_lo)
                                 : make_uint2(0, 0);
        const uint2 p1 = live_hi ? H36SumPack4(a1, b1, present, sf_hi, p.scale, sh_hi)
                                 : make_uint2(0, 0);
        rounded[lr * 32 + (fg ^ (lr & 15))] = p0;
        rounded[(lr + 1) * 32 + (fg ^ ((lr + 1) & 15))] = p1;
      } else {
        auto sum_one = [&](bool is_live, bool hi_half, float fwd_scale, int sh) -> uint2 {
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
          lo.x = H36ApplyScale(lo.x, fwd_scale, p.scale, sh);
          lo.y = H36ApplyScale(lo.y, fwd_scale, p.scale, sh);
          hi.x = H36ApplyScale(hi.x, fwd_scale, p.scale, sh);
          hi.y = H36ApplyScale(hi.y, fwd_scale, p.scale, sh);
          const __nv_bfloat162 r0 = __float22bfloat162_rn(lo);
          const __nv_bfloat162 r1 = __float22bfloat162_rn(hi);
          return make_uint2(*reinterpret_cast<const unsigned*>(&r0),
                            *reinterpret_cast<const unsigned*>(&r1));
        };
        rounded[lr * 32 + (fg ^ (lr & 15))] = sum_one(live_lo, false, sf_lo, sh_lo);
        rounded[(lr + 1) * 32 + (fg ^ ((lr + 1) & 15))] = sum_one(live_hi, true, sf_hi, sh_hi);
      }
    };
    reduce_pair(raw0, fg0, lr_fixed);
    reduce_pair(raw1, fg1, lr_fixed);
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
      p.group > 0 && p.group <= 65535 &&
      p.kv_heads > 0 && p.query_heads > 0 &&
      p.kv_heads <= INT_MAX / p.group &&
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
#if SCA_H36_FP16_DQ
bool H36MetaValid(const Params& p, const FusedCohortScratch& s) {
  return p.element == Element::kBFloat16 && p.qk_dim == 128 && p.value_dim == 128 &&
         p.batch > 0 && p.batch <= 65535 &&
         p.group > 0 && p.group <= 64 &&
         p.kv_heads > 0 && p.kv_heads <= 256 &&
         p.query_heads > 0 && p.query_heads <= 256 &&
         p.query_heads == p.group * p.kv_heads &&
         p.q_length > 0 && p.q_length <= INT_MAX && (p.q_length % 128) == 0 &&
         p.total_length > 0 && p.total_length <= INT_MAX && (p.total_length % 128) == 0 &&
         p.k_length > 0 && p.k_length <= p.total_length && (p.k_length % 128) == 0 &&
         p.prev_length >= 0 && p.prev_length <= p.total_length && (p.prev_length % 128) == 0 &&
         p.prev_length == p.total_length - p.k_length &&
         s.nqt == p.q_length / 128 && s.nkt == p.total_length / 128 &&
         s.nqt > 0 && s.nkt > 0;
}
#endif

}  // namespace

cudaError_t LaunchH36ScanKv(const UmmaLaunchParams& launch, const FusedCohortScratch& s,
                            cudaStream_t stream) {
#if SCA_H36_FP16_DQ
  const Params& p = launch.params;
  if (!H36MetaValid(p, s) || !s.h36_partials || !p.k.ptr || !p.v.ptr ||
      (p.prev_length > 0 && (!p.prev_k.ptr || !p.prev_v.ptr))) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(unsigned(s.nkt), unsigned(p.batch));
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
  if (!H36MetaValid(p, s) || !s.h36_shifts || !s.h36_partials || !s.h36_do_nf ||
      !p.dy || !p.delta || !p.row_lo || !p.row_hi || !p.k.ptr || !p.v.ptr ||
      (p.prev_length > 0 && (!p.prev_k.ptr || !p.prev_v.ptr))) {
    return cudaErrorInvalidValue;
  }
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
  if (!H36MetaValid(p, s) || !s.h36_shifts) return cudaErrorInvalidValue;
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
