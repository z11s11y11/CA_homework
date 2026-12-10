// Benchmark driver for one CUTLASS scan configuration.  The framework
// (../FP16_GEMM_TensorCore_test.cuh) is used unmodified; only the default
// problem size and the human readable description come from the scan macros.

#define GEMM_DEFAULT_M 8064
#define GEMM_DEFAULT_N 10752
#define GEMM_DEFAULT_K 8192
#define GEMM_MIN_SM 80

#define SCAN_STRINGIFY_IMPL(text) #text
#define SCAN_STRINGIFY(text) SCAN_STRINGIFY_IMPL(text)
#define SCAN_WARP_TEXT \
  SCAN_STRINGIFY(CFG_WARP_M) "x" SCAN_STRINGIFY(CFG_WARP_N) "x" SCAN_STRINGIFY(CFG_WARP_K)

#if CFG_ACC == 0
#define SCAN_ACC_TEXT "FP16 accumulation"
#else
#define SCAN_ACC_TEXT "FP32 accumulation"
#endif

#define GEMM_DESCRIPTION                            \
  "CUTLASS scan tb" SCAN_STRINGIFY(CFG_TB_M) "x"    \
  SCAN_STRINGIFY(CFG_TB_N) "x" SCAN_STRINGIFY(CFG_TB_K) \
  " warp" SCAN_WARP_TEXT " stages" SCAN_STRINGIFY(CFG_STAGES) \
  " swizzle" SCAN_STRINGIFY(CFG_SWIZZLE) " " SCAN_ACC_TEXT

#include "../FP16_GEMM_TensorCore_test.cuh"
