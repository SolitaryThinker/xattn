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

__device__ __forceinline__ int H36FastIlogb(unsigned bits) {
  return (bits >= 0x00800000u) ? (static_cast<int>(bits >> 23) - 127) : (-118 - __clz(bits));
}

__device__ __forceinline__ int H36ComputeShift(unsigned mv, unsigned mk, unsigned bdo, unsigned mdl) {
  auto finite_pos = [](unsigned bits) -> bool {
    return bits != 0u && bits < 0x7f800000u;
  };
  int shift = 0;
  if (finite_pos(mk) && ((finite_pos(bdo) && finite_pos(mv)) || finite_pos(mdl))) {
    constexpr int kMissing = -10000;
    const int dot = (finite_pos(bdo) && finite_pos(mv))
        ? (H36FastIlogb(bdo) + H36FastIlogb(mv) + 9)
        : kMissing;
    const int delta = finite_pos(mdl) ? (H36FastIlogb(mdl) + 1) : kMissing;
    const int bound = max(dot, delta) + H36FastIlogb(mk) + 2;
    const int raw_shift = 10 - bound;
    shift = max(-120, min(120, raw_shift));
  }
  return shift;
}

// Fused missing-Delta (flags & 1 == 0) arithmetic. DeltaVectorKernel<E,16,true>
// (the seed kernel dispatched for aligned bf16 Dv=128 when fast_256 does not
// apply, e.g. live Hq=48) evaluates each row with 16 lanes of one uint4 (8 BF16)
// each: per-lane fma.rn.f32x2 accumulation over the four BF162 pairs in the
// fixed order acc0 = fma(ap[0],sp[0]) then ap[1], acc1 = fma(ap[2],sp[2]) then
// ap[3], sum=(acc0.x+acc0.y)+(acc1.x+acc1.y), then an xor tree over 8,4,2,1.
// H36ScanTileAndChoose streams heads on half-warps of 16 lanes, so the same
// per-lane sum and xor tree gives the identical reduction. The host fuses only
// when BackwardDeltaOnlyImpl would dispatch that exact DeltaVectorKernel
// (bf16, Dv==128, 16B-aligned dy/saved, not the 32B-aligned fast_256 path);
// every other shape stays on baseline mode 0.
__device__ __forceinline__ float2 H36DeltaFma2(float2 a, float2 b, float2 c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__) >= 1000 && (__CUDA_ARCH__) < 1200
  unsigned long long pa = *reinterpret_cast<unsigned long long*>(&a);
  unsigned long long pb = *reinterpret_cast<unsigned long long*>(&b);
  unsigned long long pc = *reinterpret_cast<unsigned long long*>(&c);
  unsigned long long pr;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(pr) : "l"(pa), "l"(pb), "l"(pc));
  return *reinterpret_cast<float2*>(&pr);
#else
  return make_float2(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y));
#endif
}

__device__ __forceinline__ float H36DeltaDotU4(const uint4& au, const uint4& su) {
  const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&au);
  const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&su);
  float2 acc0 =
      H36DeltaFma2(__bfloat1622float2(ap[0]), __bfloat1622float2(sp[0]), make_float2(0.f, 0.f));
  float2 acc1 =
      H36DeltaFma2(__bfloat1622float2(ap[2]), __bfloat1622float2(sp[2]), make_float2(0.f, 0.f));
  acc0 = H36DeltaFma2(__bfloat1622float2(ap[1]), __bfloat1622float2(sp[1]), acc0);
  acc1 = H36DeltaFma2(__bfloat1622float2(ap[3]), __bfloat1622float2(sp[3]), acc1);
  return (acc0.x + acc0.y) + (acc1.x + acc1.y);
}

__device__ __forceinline__ float H36DeltaHalfWarpSum(const uint4& dy, const uint4& o) {
  float sum = H36DeltaDotU4(dy, o);
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  return sum;
}

#include "flash_sca/native/h36_stream_scan.cuh"

// Per-(b, kt) KV max-abs + non-finite bit scan: stores [B, Hkv, nkt, 2] where each entry is
// (max_finite_bf16_abs << 16) | has_nonfinite_bit, plus packed per-row [B, Hkv, total_length]
// (max_finite_bf16_abs_v << 16) | max_finite_bf16_abs_k (fits in L2 so H36ScanTileAndChoose
// never re-reads K/V from HBM). Also flags s.h36_any_special if any V/K is non-finite or |K| >= 2^50.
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

  __shared__ uint32_t sm_row_vk[16][128];

  if (Hkv <= 16 && kv_aligned && kv_contig) {
    const int rows_per_blk = 16 / Hkv;
    const int active_sw = rows_per_blk * Hkv;
    const int sw = t >> 4;
    const int col_u4 = t & 15;
    const bool sw_ok = sw < active_sw;
    const int hk = sw_ok ? (sw % Hkv) : 0;
    const int r_init = sw_ok ? (sw / Hkv) : 0;
    const int64_t row_stride_u4 = int64_t(Hkv) * 16;
    const int64_t base_u4 = (int64_t(b) * seq_len + local_row0) * row_stride_u4 + hk * 16 + col_u4;
    const uint4* __restrict__ v_ptr = static_cast<const uint4*>(op_v.ptr) + base_u4;
    const uint4* __restrict__ k_ptr = static_cast<const uint4*>(op_k.ptr) + base_u4;
    unsigned mv = 0u, mk = 0u, nfv = 0u, nfk = 0u;
    for (int r_base = 0; r_base < 128; r_base += rows_per_blk * 2) {
      const int ra = r_base + r_init;
      const int rb = ra + rows_per_blk;
      unsigned rva = 0u, rvb = 0u, rka = 0u, rkb = 0u;
      if (sw_ok && ra < rows_in_tile) {
        rva = H36AbsBf16U4WithNf(__ldg(v_ptr + int64_t(ra) * row_stride_u4), nfv);
        rka = H36AbsBf16U4WithNf(__ldg(k_ptr + int64_t(ra) * row_stride_u4), nfk);
      }
      if (sw_ok && rb < rows_in_tile) {
        rvb = H36AbsBf16U4WithNf(__ldg(v_ptr + int64_t(rb) * row_stride_u4), nfv);
        rkb = H36AbsBf16U4WithNf(__ldg(k_ptr + int64_t(rb) * row_stride_u4), nfk);
      }
      mv = max(mv, max(rva, rvb));
      mk = max(mk, max(rka, rkb));
      rva = H36Sub16Max(rva);
      rvb = H36Sub16Max(rvb);
      rka = H36Sub16Max(rka);
      rkb = H36Sub16Max(rkb);
      if (col_u4 == 0 && sw_ok) {
        if (ra < 128) sm_row_vk[hk][ra] = (rva << 16) | rka;
        if (rb < 128) sm_row_vk[hk][rb] = (rvb << 16) | rkb;
      }
    }
    mv = H36Sub16Max(mv);
    mk = H36Sub16Max(mk);
    nfv = H36Sub16Or(nfv);
    nfk = H36Sub16Or(nfk);
    __shared__ unsigned sm_v[16], sm_k[16], sm_nfv[16], sm_nfk[16];
    if (col_u4 == 0) {
      sm_v[sw] = sw_ok ? mv : 0u;
      sm_k[sw] = sw_ok ? mk : 0u;
      sm_nfv[sw] = sw_ok ? nfv : 0u;
      sm_nfk[sw] = sw_ok ? nfk : 0u;
    }
    __syncthreads();
    for (int idx = t; idx < Hkv * 32; idx += 256) {
      const int h = idx >> 5;
      const int u = idx & 31;
      const int64_t dst_u4 = ((int64_t(b) * Hkv + h) * p.total_length + kb) >> 2;
      reinterpret_cast<uint4*>(s.h36_row_kv)[dst_u4 + u] =
          reinterpret_cast<const uint4*>(sm_row_vk[h])[u];
    }
    if (t < Hkv) {
      unsigned bv = 0u, bk = 0u, bnfv = 0u, bnfk = 0u;
      for (int g = t; g < active_sw; g += Hkv) {
        bv = max(bv, sm_v[g]);
        bk = max(bk, sm_k[g]);
        bnfv |= sm_nfv[g];
        bnfk |= sm_nfk[g];
      }
      const int64_t out = ((int64_t(b) * Hkv + t) * s.nkt + kt) * 2;
      s.h36_partials[out + 0] = (bv << 16) | (bnfv != 0u ? 1u : 0u);
      s.h36_partials[out + 1] = (bk << 16) | (bnfk != 0u ? 1u : 0u);
      if (bnfv != 0u || bnfk != 0u || bk >= 0x5880u) {
        atomicOr(s.h36_any_special, 1u);
      }
    }
  } else {
    const int row_lane = t >> 4, col_u4 = t & 15;
    __shared__ unsigned sm_v[8], sm_k[8], sm_nfv[8], sm_nfk[8];
    const auto* sv_sc = static_cast<const unsigned short*>(op_v.ptr);
    const auto* sk_sc = static_cast<const unsigned short*>(op_k.ptr);
    const bool aligned_v = (reinterpret_cast<uintptr_t>(op_v.ptr) & 15u) == 0 &&
                           (p.batch <= 1 || (op_v.batch_stride & 7) == 0) &&
                           (seq_len <= 1 || (op_v.row_stride & 7) == 0) &&
                           (Hkv <= 1 || (op_v.head_stride & 7) == 0);
    const bool aligned_k = (reinterpret_cast<uintptr_t>(op_k.ptr) & 15u) == 0 &&
                           (p.batch <= 1 || (op_k.batch_stride & 7) == 0) &&
                           (seq_len <= 1 || (op_k.row_stride & 7) == 0) &&
                           (Hkv <= 1 || (op_k.head_stride & 7) == 0);
    for (int hk = 0; hk < Hkv; ++hk) {
      unsigned mv = 0u, mk = 0u, nfv = 0u, nfk = 0u;
      for (int r_base = 0; r_base < 128; r_base += 16) {
        const int r = r_base + row_lane;
        unsigned rv = 0u, rk = 0u;
        if (r < rows_in_tile) {
          const int64_t ov = int64_t(b) * op_v.batch_stride + (local_row0 + r) * op_v.row_stride +
                             int64_t(hk) * op_v.head_stride + col_u4 * 8;
          if (aligned_v) {
            rv = H36AbsBf16U4WithNf(__ldg(reinterpret_cast<const uint4*>(sv_sc + ov)), nfv);
          } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const unsigned raw = sv_sc[ov + e];
              if ((raw & 0x7f80u) == 0x7f80u) nfv |= 1u;
              else rv = max(rv, raw & 0x7fffu);
            }
          }
          const int64_t ok = int64_t(b) * op_k.batch_stride + (local_row0 + r) * op_k.row_stride +
                             int64_t(hk) * op_k.head_stride + col_u4 * 8;
          if (aligned_k) {
            rk = H36AbsBf16U4WithNf(__ldg(reinterpret_cast<const uint4*>(sk_sc + ok)), nfk);
          } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const unsigned raw = sk_sc[ok + e];
              if ((raw & 0x7f80u) == 0x7f80u) nfk |= 1u;
              else rk = max(rk, raw & 0x7fffu);
            }
          }
        }
        mv = max(mv, rv);
        mk = max(mk, rk);
        rv = H36Sub16Max(rv);
        rk = H36Sub16Max(rk);
        if (col_u4 == 0) sm_row_vk[0][r] = (rv << 16) | rk;
      }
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
      if (t < 32) {
        const int64_t dst_u4 = ((int64_t(b) * Hkv + hk) * p.total_length + kb) >> 2;
        reinterpret_cast<uint4*>(s.h36_row_kv)[dst_u4 + t] =
            reinterpret_cast<const uint4*>(sm_row_vk[0])[t];
      }
      if (t == 0) {
        unsigned bv = 0u, bk = 0u, bnfv = 0u, bnfk = 0u;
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
        if (bnfv != 0u || bnfk != 0u || bk >= 0x5880u) {
          atomicOr(s.h36_any_special, 1u);
        }
      }
      __syncthreads();
    }
  }
}

// Fast streaming scan of Q (overlapped behind BuildKtRanges + H36ScanKv on meta_stream):
// flags s.h36_any_special if any BF16 element of Q is non-finite or has |Q| >= 2^50 (0x5880).
__device__ __forceinline__ unsigned H36QSpecialMask2(unsigned w) {
  return ((w & 0x7fff7fffu) + 0x27802780u) & 0x80008000u;
}

__global__ void __launch_bounds__(256) H36ScanQ(Params p, FusedCohortScratch s) {
  const Operand& op = p.q;
  const int64_t B = p.batch;
  const int64_t L = p.q_length;
  const int64_t Hq = p.query_heads;
  const bool contig = (Hq <= 1 || op.head_stride == 128) &&
                      (L <= 1 || op.row_stride == Hq * 128) &&
                      (B <= 1 || op.batch_stride == L * Hq * 128);
  const int64_t total_elems = B * L * Hq * 128;
  const bool aligned16 = (reinterpret_cast<uintptr_t>(op.ptr) & 15u) == 0u;
  unsigned sp = 0u;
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
      sp |= H36QSpecialMask2(a.x) | H36QSpecialMask2(a.y) | H36QSpecialMask2(a.z) | H36QSpecialMask2(a.w) |
            H36QSpecialMask2(b.x) | H36QSpecialMask2(b.y) | H36QSpecialMask2(b.z) | H36QSpecialMask2(b.w) |
            H36QSpecialMask2(c.x) | H36QSpecialMask2(c.y) | H36QSpecialMask2(c.z) | H36QSpecialMask2(c.w) |
            H36QSpecialMask2(d.x) | H36QSpecialMask2(d.y) | H36QSpecialMask2(d.z) | H36QSpecialMask2(d.w);
    }
    for (; i < n4; i += stride) {
      const uint4 a = __ldg(ptr + i);
      sp |= H36QSpecialMask2(a.x) | H36QSpecialMask2(a.y) | H36QSpecialMask2(a.z) | H36QSpecialMask2(a.w);
    }
  } else {
    const auto* __restrict__ ptr = static_cast<const uint16_t*>(op.ptr);
    const int64_t n_rows = B * L * Hq;
    for (int64_t row_idx = blockIdx.x; row_idx < n_rows; row_idx += gridDim.x) {
      const int64_t b_i = row_idx / (L * Hq);
      const int64_t rem = row_idx % (L * Hq);
      const int64_t r_i = rem / Hq;
      const int64_t h_i = rem % Hq;
      const uint16_t* row_p =
          ptr + b_i * op.batch_stride + r_i * op.row_stride + h_i * op.head_stride;
      for (int d = threadIdx.x; d < 128; d += blockDim.x) {
        sp |= H36QSpecialMask2(static_cast<unsigned>(row_p[d]));
      }
    }
  }
  if (__any_sync(0xffffffffu, sp != 0u) && (threadIdx.x & 31) == 0) {
    atomicOr(s.h36_any_special, 1u);
  }
}

__device__ __forceinline__ void H36WarpPrefixMax128(
    const uint16_t* src, uint16_t* dst, int p_max, int lane) {
  const int base = lane << 2;
  unsigned x0 = (base + 0 <= p_max) ? static_cast<unsigned>(src[base + 0]) : 0u;
  unsigned x1 = (base + 1 <= p_max) ? static_cast<unsigned>(src[base + 1]) : 0u;
  unsigned x2 = (base + 2 <= p_max) ? static_cast<unsigned>(src[base + 2]) : 0u;
  unsigned x3 = (base + 3 <= p_max) ? static_cast<unsigned>(src[base + 3]) : 0u;
  x1 = max(x0, x1);
  x2 = max(x1, x2);
  x3 = max(x2, x3);
  unsigned wmax = x3;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const unsigned prev = __shfl_up_sync(0xffffffffu, wmax, off);
    if (lane >= off) wmax = max(wmax, prev);
  }
  const unsigned shfl_prev = __shfl_up_sync(0xffffffffu, wmax, 1);
  const unsigned carry = (lane > 0) ? shfl_prev : 0u;
  dst[base + 0] = static_cast<uint16_t>(max(carry, x0));
  dst[base + 1] = static_cast<uint16_t>(max(carry, x1));
  dst[base + 2] = static_cast<uint16_t>(max(carry, x2));
  dst[base + 3] = static_cast<uint16_t>(max(carry, x3));
}

__device__ __forceinline__ void H36WarpSuffixMax128(
    const uint16_t* src, uint16_t* dst, int p_min, int lane) {
  const int base = lane << 2;
  unsigned x0 = (base + 0 >= p_min) ? static_cast<unsigned>(src[base + 0]) : 0u;
  unsigned x1 = (base + 1 >= p_min) ? static_cast<unsigned>(src[base + 1]) : 0u;
  unsigned x2 = (base + 2 >= p_min) ? static_cast<unsigned>(src[base + 2]) : 0u;
  unsigned x3 = (base + 3 >= p_min) ? static_cast<unsigned>(src[base + 3]) : 0u;
  x2 = max(x2, x3);
  x1 = max(x1, x2);
  x0 = max(x0, x1);
  unsigned wmax = x0;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const unsigned next = __shfl_down_sync(0xffffffffu, wmax, off);
    if (lane + off < 32) wmax = max(wmax, next);
  }
  const unsigned shfl_next = __shfl_down_sync(0xffffffffu, wmax, 1);
  const unsigned carry = (lane < 31) ? shfl_next : 0u;
  dst[base + 0] = static_cast<uint16_t>(max(carry, x0));
  dst[base + 1] = static_cast<uint16_t>(max(carry, x1));
  dst[base + 2] = static_cast<uint16_t>(max(carry, x2));
  dst[base + 3] = static_cast<uint16_t>(max(carry, x3));
}

struct H36ScanSmem {
  uint8_t live[128];
  int row_lo_s[128], row_hi_s[128];
  int16_t row_full_id[128], row_l_pid[128], row_r_pid[128];
  int u_flo[128], u_fhi[128];
  int u_pkt[256];
  uint8_t u_pkt_min[256], u_pkt_max[256];
  int sm_nfull, sm_npkt, sm_split;
  unsigned sm_any_live, sm_all_live, sm_two_seg_causal;
  unsigned sm_nfdo_sw[16];
  uint16_t row_kv_v[8][128], row_kv_k[8][128];
  union {
    struct {
      uint16_t pkt_v[8][128];
      uint16_t pkt_k[8][128];
      uint16_t scan_tmp[8][128];
    } kv;
    struct {
      uint16_t do_mag[32][128];
#if SCA_H36_FUSE_DELTA
      float delta[32][128];
#endif
    } d;
  } work;
};

__device__ __noinline__ void H36ScanGeneralKv(
    const Params& p, const FusedCohortScratch& s, int b, int hk0, int count_hk,
    int nfull, int npkt, H36ScanSmem* sm) {
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int sw = t >> 4;
  const int col_u4 = t & 15;
  const int Hkv = p.kv_heads;
  if (nfull > 0) {
    const bool valid_hk_sw = sw < count_hk;
    const int64_t kv_base = valid_hk_sw ? ((int64_t(b) * Hkv + (hk0 + sw)) * s.nkt * 2) : 0;
    for (int fid = 0; fid < nfull; ++fid) {
      unsigned mv = 0u, mk = 0u;
      if (valid_hk_sw) {
        const int flo = sm->u_flo[fid];
        const int fhi = sm->u_fhi[fid];
        for (int kt = flo + col_u4; kt <= fhi; kt += 16) {
          mv = max(mv, s.h36_partials[kv_base + int64_t(kt) * 2 + 0] >> 16);
          mk = max(mk, s.h36_partials[kv_base + int64_t(kt) * 2 + 1] >> 16);
        }
      }
      mv = H36Sub16Max(mv);
      mk = H36Sub16Max(mk);
      if (col_u4 == 0 && valid_hk_sw) {
        sm->work.kv.pkt_v[sw][fid] = static_cast<uint16_t>(mv);
        sm->work.kv.pkt_k[sw][fid] = static_cast<uint16_t>(mk);
      }
    }
    __syncthreads();
  }
  for (int idx = t; idx < count_hk * 128; idx += 256) {
    const int d = idx >> 7;
    const int r = idx & 127;
    const int fid = static_cast<int>(sm->row_full_id[r]);
    sm->row_kv_v[d][r] = (fid >= 0) ? sm->work.kv.pkt_v[d][fid] : uint16_t(0);
    sm->row_kv_k[d][r] = (fid >= 0) ? sm->work.kv.pkt_k[d][fid] : uint16_t(0);
  }
  __syncthreads();

  for (int pid = 0; pid < npkt; ++pid) {
    const int p_kt = sm->u_pkt[pid];
    const int p_min = static_cast<int>(sm->u_pkt_min[pid]);
    const int p_max = static_cast<int>(sm->u_pkt_max[pid]);
    if (warp < count_hk) {
      const int64_t row_kv_hk_u4 = (int64_t(b) * Hkv + (hk0 + warp)) * (p.total_length >> 2);
      const uint4 dv =
          __ldg(reinterpret_cast<const uint4*>(s.h36_row_kv) + row_kv_hk_u4 + int64_t(p_kt) * 32 + lane);
      const int base = lane << 2;
      sm->work.kv.pkt_v[warp][base + 0] = static_cast<uint16_t>(dv.x >> 16);
      sm->work.kv.pkt_v[warp][base + 1] = static_cast<uint16_t>(dv.y >> 16);
      sm->work.kv.pkt_v[warp][base + 2] = static_cast<uint16_t>(dv.z >> 16);
      sm->work.kv.pkt_v[warp][base + 3] = static_cast<uint16_t>(dv.w >> 16);
      sm->work.kv.pkt_k[warp][base + 0] = static_cast<uint16_t>(dv.x & 0xffffu);
      sm->work.kv.pkt_k[warp][base + 1] = static_cast<uint16_t>(dv.y & 0xffffu);
      sm->work.kv.pkt_k[warp][base + 2] = static_cast<uint16_t>(dv.z & 0xffffu);
      sm->work.kv.pkt_k[warp][base + 3] = static_cast<uint16_t>(dv.w & 0xffffu);
    }
    __syncthreads();

    if (p_min == 0) {
      if (warp < count_hk) H36WarpPrefixMax128(sm->work.kv.pkt_v[warp], sm->work.kv.scan_tmp[warp], p_max, lane);
      __syncthreads();
      for (int idx = t; idx < count_hk * 128; idx += 256) {
        const int d = idx >> 7;
        const int r = idx & 127;
        if (sm->row_r_pid[r] == pid || (sm->row_l_pid[r] == pid && (sm->row_lo_s[r] & 127) == 0)) {
          sm->row_kv_v[d][r] = max(sm->row_kv_v[d][r], sm->work.kv.scan_tmp[d][sm->row_hi_s[r] & 127]);
        }
      }
      __syncthreads();
      if (warp < count_hk) H36WarpPrefixMax128(sm->work.kv.pkt_k[warp], sm->work.kv.scan_tmp[warp], p_max, lane);
      __syncthreads();
      for (int idx = t; idx < count_hk * 128; idx += 256) {
        const int d = idx >> 7;
        const int r = idx & 127;
        if (sm->row_r_pid[r] == pid || (sm->row_l_pid[r] == pid && (sm->row_lo_s[r] & 127) == 0)) {
          sm->row_kv_k[d][r] = max(sm->row_kv_k[d][r], sm->work.kv.scan_tmp[d][sm->row_hi_s[r] & 127]);
        }
      }
      __syncthreads();
    }

    if (p_max == 127) {
      if (warp < count_hk) H36WarpSuffixMax128(sm->work.kv.pkt_v[warp], sm->work.kv.scan_tmp[warp], p_min, lane);
      __syncthreads();
      for (int idx = t; idx < count_hk * 128; idx += 256) {
        const int d = idx >> 7;
        const int r = idx & 127;
        if (sm->row_l_pid[r] == pid && (sm->row_lo_s[r] & 127) != 0) {
          const int b_off = ((sm->row_lo_s[r] >> 7) == (sm->row_hi_s[r] >> 7)) ? (sm->row_hi_s[r] & 127) : 127;
          if (b_off == 127) {
            sm->row_kv_v[d][r] = max(sm->row_kv_v[d][r], sm->work.kv.scan_tmp[d][sm->row_lo_s[r] & 127]);
          }
        }
      }
      __syncthreads();
      if (warp < count_hk) H36WarpSuffixMax128(sm->work.kv.pkt_k[warp], sm->work.kv.scan_tmp[warp], p_min, lane);
      __syncthreads();
      for (int idx = t; idx < count_hk * 128; idx += 256) {
        const int d = idx >> 7;
        const int r = idx & 127;
        if (sm->row_l_pid[r] == pid && (sm->row_lo_s[r] & 127) != 0) {
          const int b_off = ((sm->row_lo_s[r] >> 7) == (sm->row_hi_s[r] >> 7)) ? (sm->row_hi_s[r] & 127) : 127;
          if (b_off == 127) {
            sm->row_kv_k[d][r] = max(sm->row_kv_k[d][r], sm->work.kv.scan_tmp[d][sm->row_lo_s[r] & 127]);
          }
        }
      }
      __syncthreads();
    }

    for (int idx = t; idx < count_hk * 128; idx += 256) {
      const int d = idx >> 7;
      const int r = idx & 127;
      if (sm->row_l_pid[r] == pid && (sm->row_lo_s[r] & 127) != 0) {
        const int a = sm->row_lo_s[r] & 127;
        const int b_off = ((sm->row_lo_s[r] >> 7) == (sm->row_hi_s[r] >> 7)) ? (sm->row_hi_s[r] & 127) : 127;
        if (b_off != 127) {
          unsigned rv = static_cast<unsigned>(sm->row_kv_v[d][r]);
          unsigned rk = static_cast<unsigned>(sm->row_kv_k[d][r]);
          for (int k = a; k <= b_off; ++k) {
            rv = max(rv, static_cast<unsigned>(sm->work.kv.pkt_v[d][k]));
            rk = max(rk, static_cast<unsigned>(sm->work.kv.pkt_k[d][k]));
          }
          sm->row_kv_v[d][r] = static_cast<uint16_t>(rv);
          sm->row_kv_k[d][r] = static_cast<uint16_t>(rk);
        }
      }
    }
    __syncthreads();
  }
}

__device__ __noinline__ void H36BuildGeneralPlan(H36ScanSmem* sm) {
  if (threadIdx.x == 0) {
    int nf = 0;
    int np = 0;
    auto add_pkt = [&](int kt, int a, int b_off) -> int16_t {
      for (int i = np - 1; i >= 0; --i) {
        if (sm->u_pkt[i] == kt) {
          if (a < sm->u_pkt_min[i]) sm->u_pkt_min[i] = static_cast<uint8_t>(a);
          if (b_off > sm->u_pkt_max[i]) sm->u_pkt_max[i] = static_cast<uint8_t>(b_off);
          return static_cast<int16_t>(i);
        }
      }
      const int id = np++;
      sm->u_pkt[id] = kt;
      sm->u_pkt_min[id] = static_cast<uint8_t>(a);
      sm->u_pkt_max[id] = static_cast<uint8_t>(b_off);
      return static_cast<int16_t>(id);
    };
    for (int r = 0; r < 128; ++r) {
      sm->row_full_id[r] = -1;
      sm->row_l_pid[r] = -1;
      sm->row_r_pid[r] = -1;
      if (!sm->live[r]) continue;
      const int lo = sm->row_lo_s[r];
      const int hi = sm->row_hi_s[r];
      const int kt_lo = lo >> 7;
      const int kt_hi = hi >> 7;
      const int flo = ((lo & 127) == 0) ? kt_lo : (kt_lo + 1);
      const int fhi = ((hi & 127) == 127) ? kt_hi : (kt_hi - 1);
      if (flo <= fhi) {
        int fid = -1;
        for (int i = nf - 1; i >= 0; --i) {
          if (sm->u_flo[i] == flo && sm->u_fhi[i] == fhi) {
            fid = i;
            break;
          }
        }
        if (fid < 0) {
          fid = nf++;
          sm->u_flo[fid] = flo;
          sm->u_fhi[fid] = fhi;
        }
        sm->row_full_id[r] = static_cast<int16_t>(fid);
      }
      if (kt_lo == kt_hi) {
        if (flo > fhi) {
          sm->row_l_pid[r] = add_pkt(kt_lo, lo & 127, hi & 127);
        }
      } else {
        if ((lo & 127) != 0) sm->row_l_pid[r] = add_pkt(kt_lo, lo & 127, 127);
        if ((hi & 127) != 127) sm->row_r_pid[r] = add_pkt(kt_hi, 0, hi & 127);
      }
    }
    sm->sm_nfull = nf;
    sm->sm_npkt = np;
  }
  __syncthreads();
}

__device__ __noinline__ void H36ScanGeneralDo(
    const Params& p, const FusedCohortScratch& s, int b, int64_t r0, int64_t tile_hq_base,
    int h0, int count_h, int dst_h_off, bool dy_aligned, H36ScanSmem* sm) {
  const int t = threadIdx.x;
  const int sw = t >> 4;
  const int col_u4 = t & 15;
  const int Hq = p.query_heads;
  const auto* __restrict__ dy_vec = static_cast<const uint4*>(p.dy);
  const auto* dy_sc = static_cast<const unsigned short*>(p.dy);
  const int hq = h0 + sw;
  const bool valid_h = sw < count_h;
  unsigned nfdo = 0u;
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
      sm->work.d.do_mag[dst_h_off + sw][r] = static_cast<uint16_t>(mag);
    }
  }
  nfdo = H36Sub16Or(nfdo);
  if (col_u4 == 0 && valid_h) {
    s.h36_do_nf[tile_hq_base + hq] = (nfdo != 0u) ? 1 : 0;
    if (nfdo != 0u) atomicOr(s.h36_any_special, 1u);
  }
  __syncthreads();
}

#if SCA_H36_FUSE_DELTA
// Fused Delta for the non-vectorized H36ScanTileAndChoose paths (mixed live rows,
// partial tail tiles, unaligned dO, or head chunks not a multiple of 16). Covers
// every head in the chunk and every row (rows beyond q_length resolve to 0 and
// are skipped by the coalesced store). Uses the same 16-lane uint4 dot and
// 8,4,2,1 xor tree as DeltaVectorKernel<E,16,true>.
__device__ __noinline__ void H36DeltaGeneralChunk(
    const Params& p, int b, int64_t r0, int h0, int count_h, H36ScanSmem* sm) {
  const int t = threadIdx.x;
  const int sw = t >> 4;
  const int col = t & 15;
  const int Hq = p.query_heads;
  const auto* __restrict__ dy_vec = static_cast<const uint4*>(p.dy);
  const auto* __restrict__ o_vec = static_cast<const uint4*>(p.saved);
  const auto* dy_sc = static_cast<const unsigned short*>(p.dy);
  const auto* o_sc = static_cast<const unsigned short*>(p.saved);
  const bool aligned = !p.saved_fp32 &&
      ((reinterpret_cast<uintptr_t>(p.dy) & 15u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(p.saved) & 15u) == 0u);
  const int npass = (count_h > 16) ? 2 : 1;
  for (int pass = 0; pass < npass; ++pass) {
    const int lh = sw + pass * 16;
    const bool active = lh < count_h;
    const int hq = h0 + lh;
    for (int r = 0; r < 128; ++r) {
      uint4 a = make_uint4(0u, 0u, 0u, 0u);
      uint4 s = make_uint4(0u, 0u, 0u, 0u);
      if (active && ((r0 + r) < p.q_length)) {
        if (aligned) {
          const int64_t idx = ((int64_t(b) * p.q_length + r0 + r) * Hq + hq) * 16 + col;
          a = __ldg(dy_vec + idx);
          s = __ldg(o_vec + idx);
        } else {
          const int64_t base =
              (((int64_t(b) * p.q_length + r0 + r) * Hq + hq) * 128) + col * 8;
          a.x = unsigned(dy_sc[base + 0]) | (unsigned(dy_sc[base + 1]) << 16);
          a.y = unsigned(dy_sc[base + 2]) | (unsigned(dy_sc[base + 3]) << 16);
          a.z = unsigned(dy_sc[base + 4]) | (unsigned(dy_sc[base + 5]) << 16);
          a.w = unsigned(dy_sc[base + 6]) | (unsigned(dy_sc[base + 7]) << 16);
          s.x = unsigned(o_sc[base + 0]) | (unsigned(o_sc[base + 1]) << 16);
          s.y = unsigned(o_sc[base + 2]) | (unsigned(o_sc[base + 3]) << 16);
          s.z = unsigned(o_sc[base + 4]) | (unsigned(o_sc[base + 5]) << 16);
          s.w = unsigned(o_sc[base + 6]) | (unsigned(o_sc[base + 7]) << 16);
        }
      }
      const float sum = H36DeltaHalfWarpSum(a, s);
      if (active && col == 0) sm->work.d.delta[lh][r] = sum;
    }
  }
}
#endif

// On complete 16-head chunks let each half-warp stream one head, several
// rows ahead. Do not mix the two heads in the reduction: independent flags
// and finite maxima are part of the H36 per-row isolation contract.
#ifndef SCA_H36_DO_ILP
#define SCA_H36_DO_ILP 4
#endif
#ifndef SCA_H36_DO_PACKED
#define SCA_H36_DO_PACKED 1
#endif
#if SCA_H36_STREAM_DO
__device__ __forceinline__ unsigned H36DoAbsMax2(unsigned x, unsigned y) {
  unsigned r;
  // No FTZ; non-finites must win, including NaNs. Sign ignored below.
  asm("max.NaN.xorsign.abs.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(y));
  return r;
}

__device__ __forceinline__ unsigned H36DoMagnitude(uint4 x, unsigned& nf) {
#if SCA_H36_DO_PACKED
  const unsigned m = H36DoAbsMax2(H36DoAbsMax2(x.x, x.y), H36DoAbsMax2(x.z, x.w)) & 0x7fff7fffu;
  const unsigned a = max(m & 0xffffu, m >> 16);
  if (a < 0x7f80u) return a;
  // As in the general path, report non-finites, but use the maximum
  // over just the finite entries (possibly zero) to choose the shift.
  nf = 1u;
  return H36AbsBf16U4(x);
#else
  return H36AbsBf16U4WithNf(x, nf);
#endif
}

template<int ILP, bool kDelta>
__device__ __forceinline__ void H36StreamDo16(const uint4* __restrict__ base,
    const uint4* __restrict__ obase, int64_t stride, int h, int64_t tile_hq_base, int off,
    const FusedCohortScratch& s, H36ScanSmem& sm) {
  static_assert(ILP >= 1 && 128 % ILP == 0);
  const int t = threadIdx.x;
  const int sw = t >> 4;
  unsigned nf = 0;
  for (int r = 0; r < 128; r += ILP) {
    uint4 x[ILP];
#pragma unroll
    for (int i = 0; i < ILP; ++i) x[i] = __ldg(base + int64_t(r+i) * stride + t);
    if constexpr (kDelta) {
#if SCA_H36_FUSE_DELTA
      uint4 y[ILP];
#pragma unroll
      for (int i = 0; i < ILP; ++i) y[i] = __ldg(obase + int64_t(r+i) * stride + t);
#pragma unroll
      for (int i = 0; i < ILP; ++i) {
        const float dsum = H36DeltaHalfWarpSum(x[i], y[i]);
        if (!(t & 15)) sm.work.d.delta[off+sw][r+i] = dsum;
      }
#endif
    }
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      const unsigned a = H36DoMagnitude(x[i], nf);
      const unsigned lo = __reduce_max_sync(0xffffffffu, (sw & 1) ? 0u : a);
      const unsigned hi = __reduce_max_sync(0xffffffffu, (sw & 1) ? a : 0u);
      if (!(t & 15)) sm.work.d.do_mag[off+sw][r+i] = uint16_t((sw & 1) ? hi : lo);
    }
  }
  const unsigned any = __ballot_sync(0xffffffffu, nf != 0);
  if (!(t & 15)) {
    const bool special = ((any >> (t & 16)) & 0xffffu) != 0;
    s.h36_do_nf[tile_hq_base + h + sw] = special;
    if (special) atomicOr(s.h36_any_special, 1u);
  }
}

#if SCA_H36_FUSE_DELTA
// Masked/tail variant of H36StreamDo16 for whole 16-head streams whose query
// tile is mixed-live or clipped by q_length. Rows inside the tile use the same
// 16-lane dO magnitude and exact missing-Delta reduction as the general path;
// rows past q_length read as zero (matching H36ScanGeneralDo and
// H36DeltaGeneralChunk) and never set the non-finite flag.
template<int ILP>
__device__ __forceinline__ void H36StreamDo16Tail(
    const uint4* __restrict__ base, const uint4* __restrict__ obase, int64_t stride,
    int h, int64_t tile_hq_base, int off, int rows_valid,
    const FusedCohortScratch& s, H36ScanSmem& sm) {
  static_assert(ILP >= 1 && 128 % ILP == 0);
  const int t = threadIdx.x;
  const int sw = t >> 4;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  unsigned nf = 0;
  for (int r = 0; r < 128; r += ILP) {
    uint4 x[ILP];
    uint4 y[ILP];
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      const int rr = r + i;
      if (rr < rows_valid) {
        x[i] = __ldg(base + int64_t(rr) * stride + t);
        y[i] = __ldg(obase + int64_t(rr) * stride + t);
      } else {
        x[i] = zero4;
        y[i] = zero4;
      }
    }
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      const float dsum = H36DeltaHalfWarpSum(x[i], y[i]);
      if (!(t & 15)) sm.work.d.delta[off+sw][r+i] = dsum;
    }
#pragma unroll
    for (int i = 0; i < ILP; ++i) {
      const unsigned a = H36DoMagnitude(x[i], nf);
      const unsigned lo = __reduce_max_sync(0xffffffffu, (sw & 1) ? 0u : a);
      const unsigned hi = __reduce_max_sync(0xffffffffu, (sw & 1) ? a : 0u);
      if (!(t & 15)) sm.work.d.do_mag[off+sw][r+i] = uint16_t((sw & 1) ? hi : lo);
    }
  }
  const unsigned any = __ballot_sync(0xffffffffu, nf != 0);
  if (!(t & 15)) {
    const bool special = ((any >> (t & 16)) & 0xffffu) != 0;
    s.h36_do_nf[tile_hq_base + h + sw] = special;
    if (special) atomicOr(s.h36_any_special, 1u);
  }
}
#endif
#endif

__global__ void __launch_bounds__(256, 5) H36ScanTileAndChoose(
    const __grid_constant__ Params p, const __grid_constant__ FusedCohortScratch s,
    int fuse_delta) {
  constexpr int kHkChunk = kH36KvChunk;
  const int qt = blockIdx.x;
  const int b = blockIdx.y;
  const int t = threadIdx.x;
  const int warp = t >> 5;
  const int lane = t & 31;
  const int Hq = p.query_heads;
  const int Hkv = p.kv_heads;
  const int64_t r0 = int64_t(qt) * 128;

  __shared__ H36ScanSmem sm;

  if (t == 0) {
    sm.sm_any_live = 0u;
    sm.sm_all_live = 1u;
    sm.sm_two_seg_causal = 1u;
    sm.sm_split = 128;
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
    sm.row_lo_s[t] = lo;
    sm.row_hi_s[t] = hi;
    sm.live[t] = ok;
    if (ok) atomicOr(&sm.sm_any_live, 1u);
    else atomicAnd(&sm.sm_all_live, 0u);
  }
  __syncthreads();

  if (sm.sm_any_live == 0u) {
    const int64_t tile_hq_base = (int64_t(b) * s.nqt + qt) * Hq;
    for (int hq = t; hq < Hq; hq += 256) s.h36_do_nf[tile_hq_base + hq] = 0;
    const uint32_t zero_u32 = 0u;
    for (int i = t; i < Hq * 32; i += 256) {
      std::memcpy(s.h36_shifts + tile_hq_base * 128 + i * 4, &zero_u32, sizeof(zero_u32));
    }
#if SCA_H36_FUSE_DELTA
    // All-dead query tile: its rows are masked/zeroed downstream, but still write
    // p.delta for every row so no row is left uninitialized for K2Core's loads.
    if (fuse_delta != 0 && p.delta_source == DeltaSource::kCompute) {
      const int rows_valid = static_cast<int>(min(int64_t(128), p.q_length - r0));
      for (int idx = t; idx < Hq * 128; idx += 256) {
        const int hq = idx >> 7;
        const int r = idx & 127;
        if (r < rows_valid) {
          p.delta[(int64_t(b) * Hq + hq) * p.q_length + r0 + r] = 0.f;
        }
      }
    }
#endif
    return;
  }

  const int lo0 = sm.row_lo_s[0];
  const int lo1 = sm.row_lo_s[127];
  const int hi0 = sm.row_hi_s[0];
  if (t < 128) {
    if (sm.row_lo_s[t] != lo0) atomicMin(&sm.sm_split, t);
  }
  __syncthreads();
  const int split = sm.sm_split;
  if (t < 128) {
    const int expected_lo = (t < split) ? lo0 : lo1;
    const bool ok2 = (sm.sm_all_live != 0u) && ((hi0 & 127) == 0) &&
                     (sm.row_lo_s[t] == expected_lo) && (sm.row_hi_s[t] == hi0 + t);
    if (!ok2) atomicAnd(&sm.sm_two_seg_causal, 0u);
  }
  __syncthreads();

  if (sm.sm_two_seg_causal == 0u) {
    H36BuildGeneralPlan(&sm);
  }

  const int col_u4 = t & 15;
  const int sw = t >> 4;
  const int G = static_cast<int>(p.group);
#if SCA_H36_FUSE_DELTA
  // Missing Delta (computed here) vs supplied Delta (read from p.delta; O is never read).
  const bool compute_delta = (fuse_delta != 0) && (p.delta_source == DeltaSource::kCompute);
#else
  const bool compute_delta = false;
  (void)fuse_delta;
  (void)compute_delta;
#endif

  for (int hk0 = 0; hk0 < Hkv; hk0 += kHkChunk) {
    const int count_hk = min(kHkChunk, Hkv - hk0);

    if (sm.sm_two_seg_causal != 0u) {
      const int diag_kt = hi0 >> 7;
      if (warp < count_hk) {
        const int hk = hk0 + warp;
        const int64_t kv_base = (int64_t(b) * Hkv + hk) * s.nkt * 2;
        const int64_t row_kv_hk_u4 = (int64_t(b) * Hkv + hk) * (p.total_length >> 2);
        const uint4* __restrict__ rkv_u4 = reinterpret_cast<const uint4*>(s.h36_row_kv) + row_kv_hk_u4;
        const int base = lane << 2;

        auto scan_floor = [&](int lo_val, unsigned& fv_out, unsigned& fk_out) {
          const int lkt = lo_val >> 7;
          const int lrem = lo_val & 127;
          const int flo = (lrem != 0 && lkt < diag_kt) ? (lkt + 1) : lkt;
          const int fhi = diag_kt - 1;
          unsigned fv = 0u, fk = 0u;
          if (flo <= fhi) {
            for (int kt = flo + lane; kt <= fhi; kt += 32) {
              fv = max(fv, s.h36_partials[kv_base + int64_t(kt) * 2 + 0] >> 16);
              fk = max(fk, s.h36_partials[kv_base + int64_t(kt) * 2 + 1] >> 16);
            }
          }
          if (lrem != 0 && lkt < diag_kt) {
            const uint4 lv = __ldg(rkv_u4 + int64_t(lkt) * 32 + lane);
            if (base + 0 >= lrem) { fv = max(fv, lv.x >> 16); fk = max(fk, lv.x & 0xffffu); }
            if (base + 1 >= lrem) { fv = max(fv, lv.y >> 16); fk = max(fk, lv.y & 0xffffu); }
            if (base + 2 >= lrem) { fv = max(fv, lv.z >> 16); fk = max(fk, lv.z & 0xffffu); }
            if (base + 3 >= lrem) { fv = max(fv, lv.w >> 16); fk = max(fk, lv.w & 0xffffu); }
          }
          fv_out = H36WarpMax(fv);
          fk_out = H36WarpMax(fk);
        };

        auto warp_prefix_store = [&](unsigned x0, unsigned x1, unsigned x2, unsigned x3,
                                     unsigned floor_v, uint16_t* dst, int r_lo, int r_hi) {
          x1 = max(x0, x1);
          x2 = max(x1, x2);
          x3 = max(x2, x3);
          unsigned wmax = x3;
#pragma unroll
          for (int off = 1; off < 32; off <<= 1) {
            const unsigned prev = __shfl_up_sync(0xffffffffu, wmax, off);
            if (lane >= off) wmax = max(wmax, prev);
          }
          const unsigned shfl_prev = __shfl_up_sync(0xffffffffu, wmax, 1);
          const unsigned carry = max(floor_v, (lane > 0) ? shfl_prev : 0u);
          if (base + 0 >= r_lo && base + 0 < r_hi) dst[base + 0] = static_cast<uint16_t>(max(carry, x0));
          if (base + 1 >= r_lo && base + 1 < r_hi) dst[base + 1] = static_cast<uint16_t>(max(carry, x1));
          if (base + 2 >= r_lo && base + 2 < r_hi) dst[base + 2] = static_cast<uint16_t>(max(carry, x2));
          if (base + 3 >= r_lo && base + 3 < r_hi) dst[base + 3] = static_cast<uint16_t>(max(carry, x3));
        };

        unsigned fv_a = 0u, fk_a = 0u;
        scan_floor(lo0, fv_a, fk_a);
        const uint4 dv = __ldg(rkv_u4 + int64_t(diag_kt) * 32 + lane);
        const unsigned dv_v0 = dv.x >> 16, dv_v1 = dv.y >> 16, dv_v2 = dv.z >> 16, dv_v3 = dv.w >> 16;
        const unsigned dv_k0 = dv.x & 0xffffu, dv_k1 = dv.y & 0xffffu, dv_k2 = dv.z & 0xffffu, dv_k3 = dv.w & 0xffffu;
        warp_prefix_store(dv_v0, dv_v1, dv_v2, dv_v3, fv_a, sm.row_kv_v[warp], 0, split);
        warp_prefix_store(dv_k0, dv_k1, dv_k2, dv_k3, fk_a, sm.row_kv_k[warp], 0, split);

        if (split < 128) {
          if ((lo1 >> 7) < diag_kt) {
            unsigned fv_b = 0u, fk_b = 0u;
            scan_floor(lo1, fv_b, fk_b);
            warp_prefix_store(dv_v0, dv_v1, dv_v2, dv_v3, fv_b, sm.row_kv_v[warp], split, 128);
            warp_prefix_store(dv_k0, dv_k1, dv_k2, dv_k3, fk_b, sm.row_kv_k[warp], split, 128);
          } else {
            const int lrem1 = lo1 & 127;
            warp_prefix_store((base + 0 >= lrem1) ? dv_v0 : 0u, (base + 1 >= lrem1) ? dv_v1 : 0u,
                              (base + 2 >= lrem1) ? dv_v2 : 0u, (base + 3 >= lrem1) ? dv_v3 : 0u,
                              0u, sm.row_kv_v[warp], split, 128);
            warp_prefix_store((base + 0 >= lrem1) ? dv_k0 : 0u, (base + 1 >= lrem1) ? dv_k1 : 0u,
                              (base + 2 >= lrem1) ? dv_k2 : 0u, (base + 3 >= lrem1) ? dv_k3 : 0u,
                              0u, sm.row_kv_k[warp], split, 128);
          }
        }
      }
      __syncthreads();
    } else {
      H36ScanGeneralKv(p, s, b, hk0, count_hk, sm.sm_nfull, sm.sm_npkt, &sm);
    }

    // 3. Scan dO in single-pass streaming chunks of up to 32 heads into sm.work.d.do_mag,
    //    then coalesce delta+lse loads + 256-way parallel shifts.
    const int hq_start = hk0 * G;
    const int hq_end = min(Hq, (hk0 + count_hk) * G);
    const int64_t tile_hq_base = (int64_t(b) * s.nqt + qt) * Hq;
    const bool dy_aligned = (reinterpret_cast<uintptr_t>(p.dy) & 15u) == 0;
    for (int h0 = hq_start; h0 < hq_end; h0 += 32) {
      const int count_h = min(32, hq_end - h0);
#if SCA_H36_FUSE_DELTA
      const bool o_aligned = ((reinterpret_cast<uintptr_t>(p.saved) & 15u) == 0u);
      const bool fast_do = dy_aligned && (sm.sm_all_live != 0u) &&
                           (r0 + 128 <= p.q_length) && (!compute_delta || o_aligned);
#if SCA_H36_STREAM_DO
      const bool whole16 = ((count_h & 15) == 0);
      // Mixed-live or partial-tail whole 16-head chunks fuse the exact delta
      // reduction into the same streamed dO pass instead of falling back to
      // H36ScanGeneralDo + H36DeltaGeneralChunk.
      const bool masked_do = compute_delta && !fast_do && dy_aligned && o_aligned && whole16;
      const bool streamed_do = (fast_do && whole16) || masked_do;
#else
      const bool masked_do = false;
      const bool streamed_do = false;
#endif
      if (fast_do) {
#else
      const bool masked_do = false;
      if (dy_aligned && (sm.sm_all_live != 0u) && (r0 + 128 <= p.q_length)) {
#endif
        const auto* __restrict__ dy_vec = static_cast<const uint4*>(p.dy);
        const int64_t row_stride_u4 = int64_t(Hq) * 16;
#if SCA_H36_STREAM_DO
        if ((count_h & 15) == 0) {
          for (int off = 0; off < count_h; off += 16) {
            const uint4* base = dy_vec + (int64_t(b) * p.q_length + r0) * row_stride_u4 + int64_t(h0+off)*16;
#if SCA_H36_FUSE_DELTA && SCA_H36_STREAM_DO
            if (compute_delta) {
              const auto* __restrict__ o_vec = static_cast<const uint4*>(p.saved);
              const uint4* obase =
                  o_vec + (int64_t(b) * p.q_length + r0) * row_stride_u4 + int64_t(h0+off)*16;
              H36StreamDo16<SCA_H36_DO_ILP, true>(base, obase, row_stride_u4, h0+off,
                                                  tile_hq_base, off, s, sm);
            } else
#endif
              H36StreamDo16<SCA_H36_DO_ILP, false>(base, nullptr, row_stride_u4, h0+off,
                                                   tile_hq_base, off, s, sm);
          }
          __syncthreads();
        } else
#endif
        if (count_h > 16) {
          // Single contiguous pass across all count_h <= 32 heads (exact 26245e7 HBM streaming pattern).
          const bool has1 = (16 + sw) < count_h;
          const uint4* __restrict__ base =
              dy_vec + (int64_t(b) * p.q_length + r0) * row_stride_u4 + int64_t(h0 + sw) * 16 + col_u4;
          unsigned nfdo0 = 0u, nfdo1 = 0u;
          for (int r = 0; r < 128; r += 2) {
            const uint4* p0 = base + int64_t(r) * row_stride_u4;
            const uint4* p1 = p0 + row_stride_u4;
            const uint4 a0 = __ldg(p0);
            const uint4 b0 = __ldg(p1);
            unsigned r1a = 0u, r1b = 0u;
            if (has1) {
              const uint4 a1 = __ldg(p0 + 256);
              const uint4 b1 = __ldg(p1 + 256);
              r1a = H36AbsBf16U4WithNf(a1, nfdo1);
              r1b = H36AbsBf16U4WithNf(b1, nfdo1);
            }
            const unsigned m0a = H36Sub16Max(H36AbsBf16U4WithNf(a0, nfdo0));
            const unsigned m0b = H36Sub16Max(H36AbsBf16U4WithNf(b0, nfdo0));
            const unsigned m1a = H36Sub16Max(r1a);
            const unsigned m1b = H36Sub16Max(r1b);
            if (col_u4 == 0) {
              sm.work.d.do_mag[sw][r] = static_cast<uint16_t>(m0a);
              sm.work.d.do_mag[sw][r + 1] = static_cast<uint16_t>(m0b);
              if (has1) {
                sm.work.d.do_mag[16 + sw][r] = static_cast<uint16_t>(m1a);
                sm.work.d.do_mag[16 + sw][r + 1] = static_cast<uint16_t>(m1b);
              }
            }
          }
          nfdo0 = H36Sub16Or(nfdo0);
          nfdo1 = H36Sub16Or(nfdo1);
          if (col_u4 == 0) {
            s.h36_do_nf[tile_hq_base + h0 + sw] = (nfdo0 != 0u) ? 1 : 0;
            if (has1) s.h36_do_nf[tile_hq_base + h0 + 16 + sw] = (nfdo1 != 0u) ? 1 : 0;
            if ((nfdo0 | (has1 ? nfdo1 : 0u)) != 0u) atomicOr(s.h36_any_special, 1u);
          }
          __syncthreads();
        } else {
          const int rps_h = 16 / count_h;
          const int active_sw_h = rps_h * count_h;
          const bool sw_ok = sw < active_sw_h;
          const int lh_sw = sw_ok ? (sw % count_h) : 0;
          const int r_off_h = sw_ok ? (sw / count_h) : 0;
          const int hq_sw = h0 + lh_sw;
          const uint4* __restrict__ base =
              dy_vec + (int64_t(b) * p.q_length + r0) * row_stride_u4 + int64_t(hq_sw) * 16 + col_u4;
          unsigned nfdo = 0u;
          int r_base = 0;
          for (; r_base + rps_h < 128; r_base += rps_h * 2) {
            const int rr0 = r_base + r_off_h;
            const int rr1 = rr0 + rps_h;
            unsigned mag0 = 0u, mag1 = 0u;
            if (sw_ok && rr0 < 128) mag0 = H36AbsBf16U4WithNf(__ldg(base + int64_t(rr0) * row_stride_u4), nfdo);
            if (sw_ok && rr1 < 128) mag1 = H36AbsBf16U4WithNf(__ldg(base + int64_t(rr1) * row_stride_u4), nfdo);
            mag0 = H36Sub16Max(mag0);
            mag1 = H36Sub16Max(mag1);
            if (col_u4 == 0 && sw_ok) {
              if (rr0 < 128) sm.work.d.do_mag[lh_sw][rr0] = static_cast<uint16_t>(mag0);
              if (rr1 < 128) sm.work.d.do_mag[lh_sw][rr1] = static_cast<uint16_t>(mag1);
            }
          }
          for (; r_base < 128; r_base += rps_h) {
            const int rr0 = r_base + r_off_h;
            unsigned mag0 = 0u;
            if (sw_ok && rr0 < 128) mag0 = H36AbsBf16U4WithNf(__ldg(base + int64_t(rr0) * row_stride_u4), nfdo);
            mag0 = H36Sub16Max(mag0);
            if (col_u4 == 0 && sw_ok && rr0 < 128) {
              sm.work.d.do_mag[lh_sw][rr0] = static_cast<uint16_t>(mag0);
            }
          }
          nfdo = H36Sub16Or(nfdo);
          if (col_u4 == 0) sm.sm_nfdo_sw[sw] = sw_ok ? nfdo : 0u;
          __syncthreads();
          if (t < count_h) {
            unsigned comb = 0u;
            for (int g = t; g < active_sw_h; g += count_h) comb |= sm.sm_nfdo_sw[g];
            s.h36_do_nf[tile_hq_base + h0 + t] = (comb != 0u) ? 1 : 0;
            if (comb != 0u) atomicOr(s.h36_any_special, 1u);
          }
        }
      } else if (masked_do) {
#if SCA_H36_FUSE_DELTA && SCA_H36_STREAM_DO
        const auto* __restrict__ dy_vec = static_cast<const uint4*>(p.dy);
        const auto* __restrict__ o_vec = static_cast<const uint4*>(p.saved);
        const int64_t row_stride_u4 = int64_t(Hq) * 16;
        const int rows_valid = static_cast<int>(min(int64_t(128), p.q_length - r0));
        const int64_t row_base_u4 = (int64_t(b) * p.q_length + r0) * row_stride_u4;
        for (int off = 0; off < count_h; off += 16) {
          const uint4* base = dy_vec + row_base_u4 + int64_t(h0 + off) * 16;
          const uint4* obase = o_vec + row_base_u4 + int64_t(h0 + off) * 16;
          if (rows_valid == 128) {
            H36StreamDo16<SCA_H36_DO_ILP, true>(base, obase, row_stride_u4, h0 + off,
                                                tile_hq_base, off, s, sm);
          } else {
            H36StreamDo16Tail<SCA_H36_DO_ILP>(base, obase, row_stride_u4, h0 + off,
                                              tile_hq_base, off, rows_valid, s, sm);
          }
        }
        __syncthreads();
#endif
      } else {
        for (int sub = 0; sub < count_h; sub += 16) {
          H36ScanGeneralDo(p, s, b, r0, tile_hq_base, h0 + sub, min(16, count_h - sub),
                           sub, dy_aligned, &sm);
        }
      }
#if SCA_H36_FUSE_DELTA
      if (compute_delta && !streamed_do) {
        H36DeltaGeneralChunk(p, b, r0, h0, count_h, &sm);
        __syncthreads();
      }
      if (compute_delta) {
        const int rows_valid = static_cast<int>(min(int64_t(128), p.q_length - r0));
        for (int idx = t; idx < count_h * 128; idx += 256) {
          const int lh = idx >> 7;
          const int r = idx & 127;
          if (r < rows_valid) {
            p.delta[(int64_t(b) * Hq + h0 + lh) * p.q_length + r0 + r] =
                sm.work.d.delta[lh][r];
          }
        }
      }
#endif

      // 256-way parallel coalesced delta+lse read + fast shift + shuffle-packed 32-bit global write.
      const int r_loc = t & 127;
      const int half_h = t >> 7;
      unsigned sp_lse = 0u;
      for (int lh0 = 0; lh0 < count_h; lh0 += 2) {
        const int lh = lh0 + half_h;
        if (lh < count_h) {
          const int hq = h0 + lh;
          const int d_hk = hq / G - hk0;
          int sh = 0;
          if (sm.live[r_loc] != 0) {
            const int64_t lix = (int64_t(b) * Hq + hq) * p.q_length + r0 + r_loc;
#if SCA_H36_FUSE_DELTA
            float dval;
            if (compute_delta) {
              dval = sm.work.d.delta[lh][r_loc];
            } else {
              dval = p.delta[lix];
            }
#else
            const float dval = p.delta[lix];
#endif
            const float lval = (p.lse_in != nullptr) ? p.lse_in[lix] : INFINITY;
            if ((__float_as_uint(lval) & 0x7fffffffu) >= 0x7b800000u) sp_lse = 1u;
            const unsigned kv_v = static_cast<unsigned>(sm.row_kv_v[d_hk][r_loc]) << 16;
            const unsigned kv_k = static_cast<unsigned>(sm.row_kv_k[d_hk][r_loc]) << 16;
            const unsigned bdo = static_cast<unsigned>(sm.work.d.do_mag[lh][r_loc]) << 16;
            sh = H36ComputeShift(kv_v, kv_k, bdo, H36FiniteAbsF32(dval));
          }
          const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(sh)));
          const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 1);
          const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 2);
          const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 3);
          if ((r_loc & 3) == 0) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            std::memcpy(s.h36_shifts + (tile_hq_base + hq) * 128 + r_loc, &packed, sizeof(packed));
          }
        }
      }
      if (__any_sync(0xffffffffu, sp_lse != 0u) && (lane == 0)) {
        atomicOr(s.h36_any_special, 1u);
      }
      __syncthreads();
    }
  }
}

__device__ __forceinline__ uint2 H36SumPack4Fast(const uint2& v0, const uint2& v1,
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

template <int Stripes>
__device__ __noinline__ void H36FinalizeColdLoop(
    const uint4* dq_u4, int64_t tile_stride_u4, int64_t tile_base_u4,
    int tid, int present, int lr_fixed, bool live_lo, bool live_hi, bool any_row,
    float base_scale, int sh_lo, int sh_hi, float sf_lo, float sf_hi, uint2* rounded) {
  const bool fast_lo = isfinite(sf_lo) && (sf_lo != 0.f || base_scale == 0.f);
  const bool fast_hi = isfinite(sf_hi) && (sf_hi != 0.f || base_scale == 0.f);
  const double ds_lo = fast_lo ? 0.0 : ldexp(static_cast<double>(base_scale), -sh_lo);
  const double ds_hi = fast_hi ? 0.0 : ldexp(static_cast<double>(base_scale), -sh_hi);
  for (int k = tid; k < 2048; k += 256) {
    const int fg = k >> 6;
    float2 lo0 = make_float2(0.f, 0.f), hi0 = make_float2(0.f, 0.f);
    float2 lo1 = make_float2(0.f, 0.f), hi1 = make_float2(0.f, 0.f);
    if (any_row) {
#pragma unroll 1
      for (int st = 0; st < Stripes; ++st) {
        if (present & (1 << st)) {
          const uint4 raw = dq_u4[int64_t(st) * tile_stride_u4 + tile_base_u4 + k];
          if (live_lo) {
            const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            lo0.x += a0.x; lo0.y += a0.y; hi0.x += a1.x; hi0.y += a1.y;
          }
          if (live_hi) {
            const float2 b0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 b1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            lo1.x += b0.x; lo1.y += b0.y; hi1.x += b1.x; hi1.y += b1.y;
          }
        }
      }
    }
    uint2 p0 = make_uint2(0u, 0u), p1 = make_uint2(0u, 0u);
    if (live_lo) {
      lo0.x = fast_lo ? (lo0.x * sf_lo) : static_cast<float>(static_cast<double>(lo0.x) * ds_lo);
      lo0.y = fast_lo ? (lo0.y * sf_lo) : static_cast<float>(static_cast<double>(lo0.y) * ds_lo);
      hi0.x = fast_lo ? (hi0.x * sf_lo) : static_cast<float>(static_cast<double>(hi0.x) * ds_lo);
      hi0.y = fast_lo ? (hi0.y * sf_lo) : static_cast<float>(static_cast<double>(hi0.y) * ds_lo);
      const __nv_bfloat162 r0 = __float22bfloat162_rn(lo0);
      const __nv_bfloat162 r1 = __float22bfloat162_rn(hi0);
      p0 = make_uint2(*reinterpret_cast<const unsigned*>(&r0),
                      *reinterpret_cast<const unsigned*>(&r1));
    }
    if (live_hi) {
      lo1.x = fast_hi ? (lo1.x * sf_hi) : static_cast<float>(static_cast<double>(lo1.x) * ds_hi);
      lo1.y = fast_hi ? (lo1.y * sf_hi) : static_cast<float>(static_cast<double>(lo1.y) * ds_hi);
      hi1.x = fast_hi ? (hi1.x * sf_hi) : static_cast<float>(static_cast<double>(hi1.x) * ds_hi);
      hi1.y = fast_hi ? (hi1.y * sf_hi) : static_cast<float>(static_cast<double>(hi1.y) * ds_hi);
      const __nv_bfloat162 r0 = __float22bfloat162_rn(lo1);
      const __nv_bfloat162 r1 = __float22bfloat162_rn(hi1);
      p1 = make_uint2(*reinterpret_cast<const unsigned*>(&r0),
                      *reinterpret_cast<const unsigned*>(&r1));
    }
    rounded[lr_fixed * 32 + (fg ^ (lr_fixed & 15))] = p0;
    rounded[(lr_fixed + 1) * 32 + (fg ^ ((lr_fixed + 1) & 15))] = p1;
  }
}

template<int Stripes>
__global__ __launch_bounds__(256, 5) void H36Finalize(Params p, FusedCohortScratch s, int b, int hk, const int* masks) {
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

  // lr0 and lr1 depend only on (tid & 63) so hoist live, row_fwd and scale validity out of the loop.
  const int lr_fixed = (tid & 63) << 1;
  const bool live_lo = live[lr_fixed] != 0;
  const bool live_hi = live[lr_fixed + 1] != 0;
  const bool any_row = live_lo || live_hi;
  const float sf_lo = row_fwd[lr_fixed];
  const float sf_hi = row_fwd[lr_fixed + 1];
  const bool fast_lo = !live_lo || (isfinite(sf_lo) && (sf_lo != 0.f || p.scale == 0.f));
  const bool fast_hi = !live_hi || (isfinite(sf_hi) && (sf_hi != 0.f || p.scale == 0.f));
  const bool fast_scales = fast_lo && fast_hi;

  if (__builtin_expect(fast_scales, 1)) {
    // Pure FP32 fast path (zero FP64/ldexp instructions).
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
          const uint2 p0 = live_lo ? H36SumPack4Fast(a0, b0, present, sf_lo) : make_uint2(0u, 0u);
          const uint2 p1 = live_hi ? H36SumPack4Fast(a1, b1, present, sf_hi) : make_uint2(0u, 0u);
          rounded[lr * 32 + (fg ^ (lr & 15))] = p0;
          rounded[(lr + 1) * 32 + (fg ^ ((lr + 1) & 15))] = p1;
        } else {
          auto sum_one = [&](bool is_live, bool hi_half, float fwd_scale) -> uint2 {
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
          rounded[lr * 32 + (fg ^ (lr & 15))] = sum_one(live_lo, false, sf_lo);
          rounded[(lr + 1) * 32 + (fg ^ ((lr + 1) & 15))] = sum_one(live_hi, true, sf_hi);
        }
      };
      reduce_pair(raw0, fg0, lr_fixed);
      reduce_pair(raw1, fg1, lr_fixed);
    }
  } else {
    const int sh_lo = static_cast<int>(row_sh[lr_fixed]);
    const int sh_hi = static_cast<int>(row_sh[lr_fixed + 1]);
    H36FinalizeColdLoop<Stripes>(dq_u4, tile_stride_u4, tile_base_u4, tid, present,
                                 lr_fixed, live_lo, live_hi, any_row, p.scale,
                                 sh_lo, sh_hi, sf_lo, sf_hi, rounded);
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

__global__ void BuildKtRanges(FusedCohortScratch s, int batch, int group) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < batch * s.nkt) {
    int first = s.nqt, last = -1, live = 0;
    for (int qt = 0; qt < s.nqt; ++qt) if (s.pairs[int64_t(i) * s.nqt + qt] >= 0) {
      first = min(first, qt);
      last = qt;
      ++live;
    }
    s.ranges[2 * i] = first;
    s.ranges[2 * i + 1] = last;
#if SCA_K2_ROUND_META
    // Count admitted signs, not the closed interval: holes are legal.
    if (s.round_counts()) s.round_counts()[i] = live * group;
#endif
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
  if (!H36MetaValid(p, s) || !s.h36_partials || !s.h36_row_kv || !s.h36_any_special ||
      !p.k.ptr || !p.v.ptr || (p.prev_length > 0 && (!p.prev_k.ptr || !p.prev_v.ptr))) {
    return cudaErrorInvalidValue;
  }
#if SCA_H36_STREAM_KV
  auto flat = [&](const Operand& op, int64_t len) {
    return H36Contiguous(op, p.batch, len, p.kv_heads);
  };
  if (p.kv_heads == 8 && flat(p.k, p.k_length) && flat(p.v, p.k_length) &&
      (!p.prev_length || (flat(p.prev_k, p.prev_length) && flat(p.prev_v, p.prev_length)))) {
    constexpr int warps = 8, depth = 4;
    H36ScanKvStream<warps, depth><<<dim3(unsigned(s.nkt) * 8, unsigned(p.batch)),
                                     warps * 32, 0, stream>>>(p, s);
    return cudaGetLastError();
  }
#endif
  const dim3 grid(unsigned(s.nkt), unsigned(p.batch));
  H36ScanKv<<<grid, 256, 0, stream>>>(p, s);
  return cudaGetLastError();
#else
  (void)launch; (void)s; (void)stream; return cudaSuccess;
#endif
}

cudaError_t LaunchH36ScanQ(const UmmaLaunchParams& launch, const FusedCohortScratch& s,
                           cudaStream_t stream) {
#if SCA_H36_FP16_DQ
  const Params& p = launch.params;
  if (!H36MetaValid(p, s) || !s.h36_any_special || !p.q.ptr) {
    return cudaErrorInvalidValue;
  }
  const int64_t total_elems = p.batch * p.q_length * p.query_heads * 128;
#if SCA_H36_STREAM_Q
  constexpr int depth = 8;
  constexpr int tile = depth * 256 * 8;
  if (total_elems % tile == 0 && total_elems / tile <= INT_MAX &&
      H36Contiguous(p.q, p.batch, p.q_length, p.query_heads)) {
    H36ScanQStream<depth><<<unsigned(total_elems / tile), 256, 0, stream>>>(
        static_cast<const uint4*>(p.q.ptr), s.h36_any_special);
    return cudaGetLastError();
  }
#endif
  const int64_t need_blocks = (total_elems + 8191) / 8192;
  const unsigned blocks = static_cast<unsigned>(
      need_blocks < 1 ? 1 : (need_blocks > 592 ? 592 : need_blocks));
  H36ScanQ<<<blocks, 256, 0, stream>>>(p, s);
  return cudaGetLastError();
#else
  (void)launch; (void)s; (void)stream; return cudaSuccess;
#endif
}

cudaError_t LaunchH36TileScales(const UmmaLaunchParams& launch, const FusedCohortScratch& s,
                                cudaStream_t stream, bool fuse_delta) {
#if SCA_H36_FP16_DQ
  const Params& p = launch.params;
  if (!H36MetaValid(p, s) || !s.h36_shifts || !s.h36_partials || !s.h36_do_nf ||
      !s.h36_row_kv || !s.h36_any_special ||
      !p.dy || !p.delta || !p.row_lo || !p.row_hi || !p.k.ptr || !p.v.ptr ||
      (p.prev_length > 0 && (!p.prev_k.ptr || !p.prev_v.ptr)) ||
      (fuse_delta && p.saved_fp32)) {
    return cudaErrorInvalidValue;
  }
  const dim3 grid(unsigned(s.nqt), unsigned(p.batch));
  H36ScanTileAndChoose<<<grid, 256, 0, stream>>>(p, s, fuse_delta ? 1 : 0);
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
#if SCA_K2_ROUND_META
  if (s.round_counts() && s.nqt > INT_MAX / p.group) return cudaErrorInvalidValue;
#endif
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
    BuildKtRanges<<<unsigned((n + 127) / 128), 128, 0, stream>>>(s, int(p.batch), int(p.group));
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
