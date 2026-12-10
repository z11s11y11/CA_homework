#pragma once
// CUTLASS configuration selected by the cutlass_scan/ sweep:
// c214 = 128x256x32 threadblock, 64x64x32 warp, 4 stages,
// GemmIdentityThreadblockSwizzle<5>, FP16 accumulation -> 128.47 TFLOPS mean
// (min 128.07) on 8064x10752x8192.
// NOTE: with this problem shape CUTLASS caps the effective log_tile at 2
// (see GemmIdentityThreadblockSwizzle::get_log_tile), so <4>, <5> and <6>
// instantiate the same raster; <5> is the one measured best.
#define CFG_TB_M 128
#define CFG_TB_N 256
#define CFG_TB_K 32
#define CFG_WARP_M 64
#define CFG_WARP_N 64
#define CFG_WARP_K 32
#define CFG_STAGES 4
#define CFG_SWIZZLE 5
#define CFG_ACC 0
