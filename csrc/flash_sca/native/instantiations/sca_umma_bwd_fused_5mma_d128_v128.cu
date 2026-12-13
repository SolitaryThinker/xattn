// Native Blackwell (sm_103a) non-deterministic single-kernel fused 5-MMA FlashSCA backward
// instantiation for bucket (D, Dv) = (128, 128), BF16 and FP16.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "flash_sca/native/umma_bwd_fused_5mma.cuh"

namespace xattn::ops::flash_sca_native::umma {

template bool CanLaunchUmmaBackwardFused5Mma<__nv_bfloat16>(const UmmaLaunchParams&);
template bool CanLaunchUmmaBackwardFused5Mma<__half>(const UmmaLaunchParams&);

template bool LaunchUmmaBackwardFused5Mma<__nv_bfloat16>(const UmmaLaunchParams&, cudaStream_t);
template bool LaunchUmmaBackwardFused5Mma<__half>(const UmmaLaunchParams&, cudaStream_t);

void LaunchDqAccumFinalize(const Params& p, cudaStream_t stream) {
  switch (p.element) {
    case Element::kBFloat16:
      fused5mma::LaunchDqAccumFinalizeT<__nv_bfloat16>(p, stream);
      return;
    case Element::kHalf:
      fused5mma::LaunchDqAccumFinalizeT<__half>(p, stream);
      return;
    default:
      throw std::runtime_error("flash_sca fused 5mma: invalid finalize element type");
  }
}

}  // namespace xattn::ops::flash_sca_native::umma
