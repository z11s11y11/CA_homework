// v9: generalised FP16 Tensor Core GEMM for SM 8.6 (RTX A6000).
//
// Starting point is v8 (192x192 CTA, 4 warps, 96x96 warp tile, K=16 per stage,
// 4 cp.async stages, resident B fragments, 118.14 TFLOPS).  v9 changes the
// decomposition:
//   * the CTA tile is a compile-time parameter (CTA_M, CTA_N, CTA_K),
//     so the pipeline can work on K=32 or K=64 per stage, halving the number
//     of __syncthreads() per K unit compared with v8's K=16;
//   * the warp grid is a parameter (2x4 / 3x2 / 2x2 / 3x4 ...), which allows
//     8-warp CTAs and therefore more warps per SM for latency hiding;
//   * the cp.async depth is a parameter (3..6 stages);
//   * the CTA rasterisation group (GROUP_M) is a parameter.
// The shared-memory layout is v8's XOR swizzle on 16x16 half tiles, which is
// what ldmatrix consumes, so no bank-conflict padding is needed.
//
//   C[M,N] = A[M,K] * B[K,N], all row-major, FP16 in / FP16 accumulate /
//   FP16 out.  Requires M % CTA_M == 0, N % CTA_N == 0, K % CTA_K == 0.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "config.h"

namespace {

constexpr int kCtaM = V9_CTA_M;
constexpr int kCtaN = V9_CTA_N;
constexpr int kCtaK = V9_CTA_K;
constexpr int kWarpsM = V9_WARPS_M;
constexpr int kWarpsN = V9_WARPS_N;
constexpr int kStages = V9_STAGES;
constexpr int kRasterGroup = V9_RASTER_GROUP;
constexpr int kRasterOrder = V9_RASTER_ORDER;
constexpr int kFragBuffers = V9_FRAG_BUFFERS;

constexpr int kWarpM = kCtaM / kWarpsM;
constexpr int kWarpN = kCtaN / kWarpsN;
constexpr int kThreads = kWarpsM * kWarpsN * 32;
constexpr int kMTiles = kWarpM / 16;      // 16-row A blocks per warp
constexpr int kNTiles = kWarpN / 8;       // n8 accumulator tiles per warp
constexpr int kNWarpBlocks = kWarpN / 16; // 16-column B blocks per warp
constexpr int kKBlocks = kCtaK / 16;   // 16x16 k blocks per stage
constexpr int kASmemElements = kCtaM * kCtaK;
constexpr int kBSmemElements = kCtaN * kCtaK;
constexpr int kTileElements = 16 * 16;
constexpr int kTileVectors = kTileElements / 8;
constexpr int kSharedBytes =
    (kASmemElements + kBSmemElements) * kStages * sizeof(half);
constexpr int kAVectors = kASmemElements / 8;
constexpr int kAVectorsPerRow = kCtaK / 8;
constexpr int kBVectors = kBSmemElements / 8;
constexpr int kBVectorsPerRow = kCtaN / 8;

static_assert(kCtaM % kWarpsM == 0 && kCtaN % kWarpsN == 0,
              "CTA tile must be divisible by the warp grid");
static_assert(kWarpM % 16 == 0, "warp M must be a multiple of 16");
static_assert(kWarpN % 16 == 0, "warp N must be a multiple of 16");
static_assert(kCtaK % 16 == 0, "CTA K must be a multiple of 16");
static_assert(kSharedBytes <= 99 * 1024, "shared memory over the SM 8.6 limit");
static_assert(kThreads <= 1024, "too many threads per CTA");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned int shared_address(const void* pointer) {
  return static_cast<unsigned int>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void cp_async_16(void* shared_destination,
                                            const void* global_source) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :
               : "r"(shared_address(shared_destination)), "l"(global_source)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;" : : : "memory");
}

template <int kPending>
__device__ __forceinline__ void cp_async_wait_group() {
  asm volatile("cp.async.wait_group %0;" : : "n"(kPending) : "memory");
}

// physical vector = logical ^ (row >> 2): 32 vectors of 16 B per 16x16 tile,
// the four ldmatrix lanes of a row group land in four different bank groups.
__device__ __forceinline__ half* tile_pointer(half* stage, int tile, int row,
                                              int vector) {
  const int physical = (row * 2 + vector) ^ (row >> 2);
  return stage + tile * kTileElements + physical * 8;
}

__device__ __forceinline__ void ldmatrix_a_x4(const half* pointer,
                                              unsigned int (&fragment)[4]) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]),
        "=r"(fragment[3])
      : "r"(shared_address(pointer))
      : "memory");
}

__device__ __forceinline__ void ldmatrix_b_x4_trans(
    const half* pointer, unsigned int (&fragment)[4]) {
  asm volatile(
      "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
      : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]),
        "=r"(fragment[3])
      : "r"(shared_address(pointer))
      : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    unsigned int (&accumulator)[2], const unsigned int (&a_fragment)[4],
    const unsigned int& b0, const unsigned int& b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
      "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
      : "+r"(accumulator[0]), "+r"(accumulator[1])
      : "r"(a_fragment[0]), "r"(a_fragment[1]), "r"(a_fragment[2]),
        "r"(a_fragment[3]), "r"(b0), "r"(b1));
}

// CTA rasterisation, following the shape of CUTLASS'
// GemmIdentityThreadblockSwizzle: the fast grid dimension walks (tile_m, tile_n)
// in blocks of kRasterGroup tiles, and inside a block either N (order 0) or M
// (order 1) advances fastest.  A block keeps only a few A/B panels live, which
// is what the 6 MiB L2 of the A6000 needs; a plain raster loses ~5% here.
// Tiles that fall outside a partially filled edge block exit immediately.
__device__ __forceinline__ bool raster_coordinates(int tiles_m, int tiles_n,
                                                  int* tile_m, int* tile_n) {
  constexpr int kG = kRasterGroup;
  if constexpr (kG <= 1) {
    if constexpr (kRasterOrder == 0) {
      *tile_m = static_cast<int>(blockIdx.x);
      *tile_n = static_cast<int>(blockIdx.y);
    } else {
      *tile_n = static_cast<int>(blockIdx.x);
      *tile_m = static_cast<int>(blockIdx.y);
    }
  } else {
    const int fast = static_cast<int>(blockIdx.x) / kG;
    const int slow =
        static_cast<int>(blockIdx.y) * kG + static_cast<int>(blockIdx.x) % kG;
    if constexpr (kRasterOrder == 0) {
      *tile_m = fast;
      *tile_n = slow;
    } else {
      *tile_n = fast;
      *tile_m = slow;
    }
  }
  return *tile_m < tiles_m && *tile_n < tiles_n;
}

// Issue one K stage of cp.async copies (A rows x K, B K rows x N).
__device__ __forceinline__ void prefetch_stage(half* shared_a, half* shared_b,
                                              const half* a, const half* b,
                                              int n, int k, int block_row,
                                              int block_col, int step,
                                              int tid) {
  half* const stage_a = shared_a + (step % kStages) * kASmemElements;
  half* const stage_b = shared_b + (step % kStages) * kBSmemElements;
  const int a_base = block_row * k + step * kCtaK;
  const int b_base = (step * kCtaK) * n + block_col;
#pragma unroll
  for (int copy = tid; copy < kAVectors; copy += kThreads) {
    const int row = copy / kAVectorsPerRow;
    const int column = (copy % kAVectorsPerRow) * 8;
    const int tile = (row >> 4) * kKBlocks + (column >> 4);
    cp_async_16(tile_pointer(stage_a, tile, row & 15, (column & 15) >> 3),
                a + a_base + row * k + column);
  }
#pragma unroll
  for (int copy = tid; copy < kBVectors; copy += kThreads) {
    const int row = copy / kBVectorsPerRow;
    const int column = (copy % kBVectorsPerRow) * 8;
    const int tile = (column >> 4) * kKBlocks + (row >> 4);
    cp_async_16(tile_pointer(stage_b, tile, row & 15, (column & 15) >> 3),
                b + b_base + row * n + column);
  }
}
#endif

__global__ __launch_bounds__(kThreads, V9_MIN_BLOCKS) void
fp16_gemm_v9_kernel(const half* __restrict__ a, const half* __restrict__ b,
                    half* __restrict__ c, int m, int n, int k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  extern __shared__ __align__(32) half shared_storage[];
  half* const shared_a = shared_storage;
  half* const shared_b = shared_storage + kStages * kASmemElements;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int warp_m = warp / kWarpsN;
  const int warp_n = warp % kWarpsN;

  int tile_m = 0;
  int tile_n = 0;
  if (!raster_coordinates(m / kCtaM, n / kCtaN, &tile_m, &tile_n)) return;
  const int block_row = tile_m * kCtaM;
  const int block_col = tile_n * kCtaN;

  // Fragments are double buffered so that the ldmatrix of K group kt+1 is
  // already in flight while the MMAs of group kt execute; without this the
  // tensor pipe idles during every ldmatrix latency.
  unsigned int a_fragments[kFragBuffers][kMTiles][4];
  unsigned int b_fragments[kFragBuffers][kNWarpBlocks][4];
  unsigned int accumulators[kMTiles][kNTiles][2] = {};

  const int k_steps = k / kCtaK;
  const int lane_id = tid % 32;

  // Load one K group (16 wide) of A and B fragments for this warp.
  auto load_fragments = [&](int buffer, const half* stage_a, const half* stage_b,
                            int lane, int kt) {
#pragma unroll
    for (int mt = 0; mt < kMTiles; ++mt) {
      const int a_tile = (warp_m * kMTiles + mt) * kKBlocks + kt;
      ldmatrix_a_x4(tile_pointer(const_cast<half*>(stage_a), a_tile, lane & 15,
                                 lane >> 4),
                    a_fragments[buffer][mt]);
    }
#pragma unroll
    for (int nb = 0; nb < kNWarpBlocks; ++nb) {
      const int b_tile = (warp_n * kNWarpBlocks + nb) * kKBlocks + kt;
      ldmatrix_b_x4_trans(tile_pointer(const_cast<half*>(stage_b), b_tile,
                                       lane & 15, lane >> 4),
                          b_fragments[buffer][nb]);
    }
  };

#pragma unroll
  for (int stage = 0; stage < kStages - 1; ++stage) {
    prefetch_stage(shared_a, shared_b, a, b, n, k, block_row, block_col, stage,
                   tid);
    cp_async_commit();
  }

  for (int step = 0; step < k_steps; ++step) {
    // Waiting for kStages-2 pending groups means the group of this step (and
    // every older one) has landed.  The barrier also guarantees that the slot
    // we are about to refill was fully consumed by every thread.
    cp_async_wait_group<kStages - 2>();
    __syncthreads();

    // The slot written here is the one consumed by the previous step, and the
    // barrier above guarantees every thread is done reading it.  Issuing the
    // copy before the MMA work gives it a full kStages-1 steps of lead time.
    const int future = step + kStages - 1;
    if (future < k_steps) {
      prefetch_stage(shared_a, shared_b, a, b, n, k, block_row, block_col,
                     future, tid);
    }
    cp_async_commit();

    const half* const stage_a =
        shared_a + (step % kStages) * kASmemElements;
    const half* const stage_b =
        shared_b + (step % kStages) * kBSmemElements;

    load_fragments(0, stage_a, stage_b, lane_id, 0);
#pragma unroll
    for (int kt = 0; kt < kKBlocks; ++kt) {
      if constexpr (kFragBuffers == 2) {
        if (kt + 1 < kKBlocks) {
          load_fragments((kt + 1) & 1, stage_a, stage_b, lane_id, kt + 1);
        }
      }
      const int buffer = (kFragBuffers == 2) ? (kt & 1) : 0;
#pragma unroll
      for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
        for (int nb = 0; nb < kNWarpBlocks; ++nb) {
          mma_m16n8k16_f16(accumulators[mt][nb * 2], a_fragments[buffer][mt],
                           b_fragments[buffer][nb][0],
                           b_fragments[buffer][nb][1]);
          mma_m16n8k16_f16(accumulators[mt][nb * 2 + 1],
                           a_fragments[buffer][mt],
                           b_fragments[buffer][nb][2],
                           b_fragments[buffer][nb][3]);
        }
      }
    }

  }

  const int lane_row = lane_id / 4;
  const int lane_column = (lane_id % 4) * 2;
#pragma unroll
  for (int mt = 0; mt < kMTiles; ++mt) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
      const int output_row = block_row + (warp_m * kMTiles + mt) * 16;
      const int output_column =
          block_col + (warp_n * kNTiles + nt) * 8 + lane_column;
      *reinterpret_cast<unsigned int*>(
          c + static_cast<size_t>(output_row + lane_row) * n + output_column) =
          accumulators[mt][nt][0];
      *reinterpret_cast<unsigned int*>(
          c + static_cast<size_t>(output_row + lane_row + 8) * n +
          output_column) = accumulators[mt][nt][1];
    }
  }
#endif
}

cudaError_t configure_kernel() {
  static const cudaError_t configuration_error = [] {
    cudaError_t error = cudaFuncSetAttribute(
        fp16_gemm_v9_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
        kSharedBytes);
    if (error != cudaSuccess) return error;
    return cudaFuncSetAttribute(
        fp16_gemm_v9_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
  }();
  return configuration_error;
}

}  // namespace

extern "C" cudaError_t fp16_gemm_tensor_core(const half* a, const half* b,
                                             half* c, int m, int n, int k,
                                             cudaStream_t stream) {
  if (a == nullptr || b == nullptr || c == nullptr || m <= 0 || n <= 0 ||
      k <= 0 || m % kCtaM != 0 || n % kCtaN != 0 || k % kCtaK != 0 ||
      k / kCtaK < kStages - 1) {
    return cudaErrorInvalidValue;
  }
  const cudaError_t error = configure_kernel();
  if (error != cudaSuccess) return error;
  const int tiles_m = m / kCtaM;
  const int tiles_n = n / kCtaN;
  dim3 grid;
  if constexpr (kRasterGroup <= 1) {
    grid = (kRasterOrder == 0) ? dim3(tiles_m, tiles_n) : dim3(tiles_n, tiles_m);
  } else {
    constexpr int kG = kRasterGroup;
    grid = (kRasterOrder == 0)
               ? dim3(tiles_m * kG, (tiles_n + kG - 1) / kG)
               : dim3(tiles_n * kG, (tiles_m + kG - 1) / kG);
  }
  fp16_gemm_v9_kernel<<<grid, kThreads, kSharedBytes, stream>>>(a, b, c, m, n, k);
  return cudaPeekAtLastError();
}
