// Links the cuBLAS reference under a private symbol for the comparison driver.
#define fp16_gemm_tensor_core fp16_gemm_cublas
#include "../cublas/FP16_GEMM_TensorCore.cu"
