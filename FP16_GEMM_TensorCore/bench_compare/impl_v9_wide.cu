// v9 with the alternative geometry used for shapes that 192 does not divide
// (20480x2048x8192): 128x256x16 threadblock, 2x4 warps of 64x64, 4 stages,
// 6x6 grouped raster.  Same kernel source, different compile-time geometry.
#define fp16_gemm_tensor_core fp16_gemm_v9_wide
#define V9_CTA_M 128
#define V9_CTA_N 256
#define V9_CTA_K 16
#define V9_WARPS_M 2
#define V9_WARPS_N 4
#define V9_STAGES 4
#define V9_RASTER_GROUP 6
#define V9_RASTER_ORDER 1
#define V9_MIN_BLOCKS 2
#define V9_FRAG_BUFFERS 1
#include "../v9/FP16_GEMM_TensorCore.cu"
