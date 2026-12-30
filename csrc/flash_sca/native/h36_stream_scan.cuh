// Contiguous scans. Included inside sca_bwd_fused_meta.cu's private namespace.
#pragma once
#ifndef SCA_H36_STREAM_KV
#define SCA_H36_STREAM_KV 1
#endif
#ifndef SCA_H36_STREAM_Q
#define SCA_H36_STREAM_Q 1
#endif

// PTX 9.7.4 max: magnitudes (including subnormals) are exact, signed
// according to xor of the arguments. Axes of the pair stay independent.
// .NaN makes non-finite detection sticky (abs bits >= 0x7f80).
__device__ __forceinline__ unsigned H36AbsMax2(unsigned x, unsigned y) {
  unsigned m;
  asm("max.NaN.xorsign.abs.bf16x2 %0, %1, %2;" : "=r"(m) : "r"(x), "r"(y));
  return m;
}
__device__ __forceinline__ unsigned H36PairMagnitude(unsigned v) {
  const unsigned a = v & 0x7fff7fffu;
  return max(a & 0xffffu, a >> 16);
}
__device__ __forceinline__ unsigned H36ScanWordPair(uint2 x, unsigned& nf, unsigned bit) {
  const unsigned m = H36PairMagnitude(H36AbsMax2(x.x, x.y));
  if (m < 0x7f80u) return m;
  nf |= bit;
  // Keep every finite neighbor even in mixed finite / nonfinite packs.
  return max(H36AbsBf16Word(x.x), H36AbsBf16Word(x.y));
}

// One CTA per head and key tile; a warp streams a sequence of 256-byte
// rows. This makes the full warp the natural unit for a row max redux.
// Launch contract: exactly 8 contiguous KV heads, D=Dv=128 BF16, on both
// planes. H36MetaValid requires 128-multiple prev and current lengths: no
// tile straddles the two planes and all 128 rows of every tile are valid.
// Relaxing either condition requires changing both the pitch and tail logic.
template<int Warps, int Depth>
__global__ void __launch_bounds__(Warps * 32) H36ScanKvStream(Params p, FusedCohortScratch s) {
  static_assert(Warps >= 4 && Warps <= 32 && Depth > 0 && 128 % (Warps * Depth) == 0);
  constexpr unsigned mask = 0xffffffffu;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int b = blockIdx.y, kt = blockIdx.x / 8, hk = blockIdx.x % 8;
  const int64_t kb = int64_t(kt) * 128;
  const bool prev = kb < p.prev_length;
  const int64_t local = prev ? kb : kb - p.prev_length;
  const int64_t len = prev ? p.prev_length : p.k_length;
  constexpr int pitch = 8 * 32;
  const int64_t off = (int64_t(b) * len + local + warp) * pitch + hk * 32 + lane;
  const auto* k = static_cast<const uint2*>(prev ? p.prev_k.ptr : p.k.ptr) + off;
  const auto* v = static_cast<const uint2*>(prev ? p.prev_v.ptr : p.v.ptr) + off;
  __shared__ unsigned row[128], flags[Warps];
  unsigned nf = 0;
#pragma unroll 1
  for (int r = 0; r < 128; r += Warps * Depth) {
    uint2 a[Depth], c[Depth];
#pragma unroll
    for (int i = 0; i < Depth; ++i) {
      a[i] = __ldg(k + (r + i * Warps) * pitch);
      c[i] = __ldg(v + (r + i * Warps) * pitch);
    }
#pragma unroll
    for (int i = 0; i < Depth; ++i) {
      const unsigned mk = __reduce_max_sync(mask, H36ScanWordPair(a[i], nf, 2u));
      const unsigned mv = __reduce_max_sync(mask, H36ScanWordPair(c[i], nf, 1u));
      if (lane == 0) row[r + i * Warps + warp] = (mv << 16) | mk;
    }
  }
  nf = __reduce_or_sync(mask, nf);
  if (lane == 0) flags[warp] = nf;
  __syncthreads();
  const int64_t idx = (int64_t(b) * 8 + hk) * s.nkt + kt;
  if (threadIdx.x < 128) s.h36_row_kv[idx * 128 + threadIdx.x] = row[threadIdx.x];
  if (warp == 0) {
    unsigned mk = 0, mv = 0;
#pragma unroll
    for (int i = 0; i < 128; i += 32) {
      const unsigned pair = row[i + lane];
      mk = max(mk, pair & 0xffffu);
      mv = max(mv, pair >> 16);
    }
    mk = __reduce_max_sync(mask, mk);
    mv = __reduce_max_sync(mask, mv);
    const unsigned all_nf = __reduce_or_sync(mask, lane < Warps ? flags[lane] : 0u);
    if (lane == 0) {
      s.h36_partials[idx * 2] = (mv << 16) | (all_nf & 1u);
      s.h36_partials[idx * 2 + 1] = (mk << 16) | (all_nf >> 1);
      if (all_nf || mk >= 0x5880u) atomicOr(s.h36_any_special, 1u);
    }
  }
}

// No grid-stride back-edge or tail checks. Only dispatched on whole blocks.
template<int Depth>
__global__ void __launch_bounds__(256) H36ScanQStream(const uint4* q, unsigned* flag) {
  const int64_t start = int64_t(blockIdx.x) * Depth * 256 + threadIdx.x;
  uint4 words[Depth];
#pragma unroll
  for (int i = 0; i < Depth; ++i) words[i] = __ldg(q + start + i * 256);
  unsigned m = 0;
#pragma unroll
  for (int i = 0; i < Depth; ++i) {
    const uint4 a = words[i];
    m = H36AbsMax2(m, H36AbsMax2(H36AbsMax2(a.x, a.y), H36AbsMax2(a.z, a.w)));
  }
  if (__any_sync(0xffffffffu, H36PairMagnitude(m) >= 0x5880u) && !(threadIdx.x & 31)) {
    atomicOr(flag, 1u);
  }
}

bool H36Contiguous(const Operand& op, int64_t batch, int64_t len, int64_t heads) {
  return (reinterpret_cast<uintptr_t>(op.ptr) & 15u) == 0u &&
      (heads <= 1 || op.head_stride == 128) &&
      (len <= 1 || op.row_stride == heads * 128) &&
      (batch <= 1 || op.batch_stride == len * heads * 128);
}
