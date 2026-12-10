// Benchmark driver for the selected v9 configuration.  The shared framework
// ../FP16_GEMM_TensorCore_test.cuh is used unmodified.

#define GEMM_DEFAULT_M 8064
#define GEMM_DEFAULT_N 10752
#define GEMM_DEFAULT_K 8192
#define GEMM_MIN_SM 80

#include "config.h"

#define V9_STRINGIFY_IMPL(text) #text
#define V9_STRINGIFY(text) V9_STRINGIFY_IMPL(text)
#define GEMM_DESCRIPTION                                     \
  "v9 " V9_STRINGIFY(V9_CTA_M) "x" V9_STRINGIFY(V9_CTA_N) "x" \
  V9_STRINGIFY(V9_CTA_K) " warps " V9_STRINGIFY(V9_WARPS_M) "x" \
  V9_STRINGIFY(V9_WARPS_N) " stages " V9_STRINGIFY(V9_STAGES) \
  " raster " V9_STRINGIFY(V9_RASTER_GROUP) "/" V9_STRINGIFY(V9_RASTER_ORDER) \
  " minb" V9_STRINGIFY(V9_MIN_BLOCKS) " (FP16 accumulation)"

#include "../FP16_GEMM_TensorCore_test.cuh"
