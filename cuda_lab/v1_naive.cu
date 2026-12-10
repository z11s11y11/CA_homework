// v1_naive.cu -- Baseline: 每线程计算一个 C 元素, 16x16 block, 直接访问全局内存
// 无共享内存、无分块、无向量化。
#include "gemm_common.h"

#define BM 16
#define BN 16

__global__ void gemm_naive(const float* __restrict__ A,
                           const float* __restrict__ B,
                           float* __restrict__ C,
                           int M, int N, int K) {
    const int row = blockIdx.y * BM + threadIdx.y;
    const int col = blockIdx.x * BN + threadIdx.x;
    if (row >= M || col >= N) return;

    const float* a = A + (size_t)row * K;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += a[k] * B[(size_t)k * N + col];
    }
    C[(size_t)row * N + col] = sum;
}

static void launch(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(BN, BM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_naive<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char** argv) {
    int M, N, K;
    parse_dims(argc, argv, M, N, K);
    return run_bench("v1_naive",
                     "baseline: 1 thread / 1 C element, 16x16 block, global memory only",
                     M, N, K, launch, 2, 5);
}
