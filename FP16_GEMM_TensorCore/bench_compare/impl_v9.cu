// Links the v9 kernel under a private symbol for the comparison driver.
#define fp16_gemm_tensor_core fp16_gemm_v9
#include "../v9/FP16_GEMM_TensorCore.cu"
