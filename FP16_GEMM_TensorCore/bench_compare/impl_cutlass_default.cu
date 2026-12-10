// CUTLASS default configuration: 256x128x32 threadblock, 64x64x32 warp,
// 3 stages, GemmIdentityThreadblockSwizzle<>, FP16 accumulation.  This is the
// configuration that the pre-existing cutlass/ directory benchmarks.
#define fp16_gemm_tensor_core fp16_gemm_cutlass_default
#define CFG_TB_M 256
#define CFG_TB_N 128
#define CFG_TB_K 32
#define CFG_WARP_M 64
#define CFG_WARP_N 64
#define CFG_WARP_K 32
#define CFG_STAGES 3
#define CFG_SWIZZLE 0
#define CFG_ACC 0
#include "../cutlass_scan/FP16_GEMM_TensorCore.cu"
