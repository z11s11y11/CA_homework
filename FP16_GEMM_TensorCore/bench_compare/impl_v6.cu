// Links the v6 kernel (128x192 tile, supports both benchmark shapes) under a
// private symbol for the comparison driver.
#define fp16_gemm_tensor_core fp16_gemm_v6
#include "../v6/FP16_GEMM_TensorCore.cu"
