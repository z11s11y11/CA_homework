// CUTLASS configuration selected by the cutlass_scan/ sweep.  The numbers come
// from best_config.h so that the documented result and the linked kernel can
// never drift apart.
#define fp16_gemm_tensor_core fp16_gemm_cutlass_best
#include "best_config.h"
#include "../cutlass_scan/FP16_GEMM_TensorCore.cu"
