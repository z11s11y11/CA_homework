// CUTLASS 2.x device GEMM for FP16 Tensor Core, fully parameterised at compile
// time so that one sweep can cover many tile shapes.
//
// All configuration comes from -D macros (see configs.tsv / scan.sh):
//   CFG_TB_M, CFG_TB_N, CFG_TB_K       threadblock tile
//   CFG_WARP_M, CFG_WARP_N, CFG_WARP_K warp tile
//   CFG_STAGES                         cp.async pipeline depth
//   CFG_SWIZZLE                        0 Identity<> 1 Horizontal 2 Identity<2>
//                                      3 Identity<3> 4 Vertical
//   CFG_ACC                            0 half_t accumulator, 1 float accumulator
//
// Row-major C[M,N] = A[M,K] * B[K,N] is computed through the column-major
// transpose view C^T[N,M] = B^T[N,K] * A^T[K,M], exactly like the existing
// cutlass/ and cublas/ implementations, so no data movement is required.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "cutlass/cutlass.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle.h"
#include "cutlass/layout/matrix.h"

#if !defined(CFG_TB_M) || !defined(CFG_TB_N) || !defined(CFG_TB_K) || \
    !defined(CFG_WARP_M) || !defined(CFG_WARP_N) || !defined(CFG_WARP_K) || \
    !defined(CFG_STAGES) || !defined(CFG_SWIZZLE) || !defined(CFG_ACC)
#error "scan configuration macros are not defined"
#endif

namespace {

using Element = cutlass::half_t;
using Layout = cutlass::layout::ColumnMajor;

#if CFG_ACC == 0
using ElementAccumulator = cutlass::half_t;
using Epilogue =
    cutlass::epilogue::thread::LinearCombination<Element, 8, Element, Element>;
#elif CFG_ACC == 1
using ElementAccumulator = float;
using Epilogue =
    cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>;
#else
#error "CFG_ACC must be 0 (half) or 1 (float)"
#endif

#if CFG_SWIZZLE == 0
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
#elif CFG_SWIZZLE == 1
using Swizzle = cutlass::gemm::threadblock::GemmHorizontalThreadblockSwizzle;
#elif CFG_SWIZZLE == 2
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<2>;
#elif CFG_SWIZZLE == 3
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<3>;
#elif CFG_SWIZZLE == 4
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>;
#elif CFG_SWIZZLE == 5
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<5>;
#elif CFG_SWIZZLE == 6
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<6>;
#else
#error "CFG_SWIZZLE must be in [0,6]"
#endif

using CutlassGemm = cutlass::gemm::device::Gemm<
    Element, Layout,
    Element, Layout,
    Element, Layout,
    ElementAccumulator,
    cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<CFG_TB_M, CFG_TB_N, CFG_TB_K>,
    cutlass::gemm::GemmShape<CFG_WARP_M, CFG_WARP_N, CFG_WARP_K>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    Epilogue,
    Swizzle,
    CFG_STAGES>;

cudaError_t cuda_error_from_cutlass(cutlass::Status status) {
  if (status == cutlass::Status::kSuccess) return cudaSuccess;
  if (status == cutlass::Status::kErrorInvalidProblem ||
      status == cutlass::Status::kErrorMisalignedOperand) {
    return cudaErrorInvalidValue;
  }
  return cudaErrorUnknown;
}

}  // namespace

extern "C" cudaError_t fp16_gemm_tensor_core(
    const half* a, const half* b, half* c, int m, int n, int k,
    cudaStream_t stream) {
  if (a == nullptr || b == nullptr || c == nullptr ||
      m <= 0 || n <= 0 || k <= 0) {
    return cudaErrorInvalidValue;
  }

  static_assert(sizeof(half) == sizeof(Element),
                "CUDA and CUTLASS FP16 types must have the same size");
  const auto* cutlass_a = reinterpret_cast<const Element*>(b);
  const auto* cutlass_b = reinterpret_cast<const Element*>(a);
  auto* cutlass_c = reinterpret_cast<Element*>(c);

  const Element alpha = Element(1.0f);
  const Element beta = Element(0.0f);
  typename CutlassGemm::Arguments arguments(
      cutlass::gemm::GemmCoord(n, m, k),
      {cutlass_a, n},
      {cutlass_b, k},
      {cutlass_c, n},
      {cutlass_c, n},
      {alpha, beta});

  const cutlass::Status support = CutlassGemm::can_implement(arguments);
  if (support != cutlass::Status::kSuccess) {
    return cuda_error_from_cutlass(support);
  }

  CutlassGemm gemm;
  return cuda_error_from_cutlass(gemm(arguments, nullptr, stream));
}
