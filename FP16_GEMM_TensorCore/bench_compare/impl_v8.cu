// Links the v8 kernel under a private symbol for the comparison driver.
#define fp16_gemm_tensor_core fp16_gemm_v8
#include "../v8/FP16_GEMM_TensorCore.cu"
