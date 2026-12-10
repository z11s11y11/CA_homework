// v2_shared.cu -- 加入共享内存分块 (shared memory tiling)
// BLOCK 32x32, BK=16。每个线程仍算一个 C 元素,
// 但一个 tile 的 A/B 数据只从全局内存读一次, 供 block 内 1024 个线程复用。
#include "gemm_common.h"

#define BM 32
#define BN 32
#define BK 16

__global__ void gemm_shared(const float* __restrict__ A,
                            const float* __restrict__ B,
                            float* __restrict__ C,
                            int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BN + tx;

    const int row = blockIdx.y * BM + ty;
    const int col = blockIdx.x * BN + tx;

    const int a_row0 = blockIdx.y * BM;
    const int b_col0 = blockIdx.x * BN;

    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += BK) {
        // 协作装载 A tile (BM x BK) 与 B tile (BK x BN) 到共享内存
        if (tid < BM * BK) {
            const int r = tid / BK;
            const int c = tid % BK;
            As[r][c] = A[(size_t)(a_row0 + r) * K + k0 + c];
        }
        if (tid < BK * BN) {
            const int r = tid / BN;
            const int c = tid % BN;
            Bs[r][c] = B[(size_t)(k0 + r) * N + b_col0 + c];
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) C[(size_t)row * N + col] = sum;
}

static void launch(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BN, BM);  // 32 x 32 = 1024 threads
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_shared<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char** argv) {
    int M, N, K;
    parse_dims(argc, argv, M, N, K);
    return run_bench("v2_shared",
                     "shared-memory tiling, BM=BN=32 BK=16, 1 thread / 1 C element",
                     M, N, K, launch, 2, 5);
}
