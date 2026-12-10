// v3_blocktile.cu -- 在 v2 基础上加入寄存器分块 / 线程级 tile (register blocking)
// block tile = 128x128, BK=16, block = 16x16 = 256 threads,
// 每个线程计算 8x8 = 64 个 C 元素, 用 64 个寄存器累加。
// 效果: 每个线程从共享内存只读入 8+8 个 float 就可做 64 次 FMA,
//       共享内存访存/计算比从 v2 的 2:1 降到 1:4, 同时减少循环与同步开销。
#include "gemm_common.h"

#define BM 128
#define BN 128
#define BK 16
#define TM 8   // 每线程负责的行数
#define TN 8   // 每线程负责的列数
#define THREADS 256

__global__ __launch_bounds__(THREADS) void gemm_blocktile(
        const float* __restrict__ A,
        const float* __restrict__ B,
        float* __restrict__ C,
        int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tid = threadIdx.y * 16 + threadIdx.x;   // 0..255

    const int a_row0 = blockIdx.y * BM;
    const int b_col0 = blockIdx.x * BN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A tile: 128x16 = 2048 elements, 每线程 8 个
#pragma unroll
        for (int t = 0; t < (BM * BK) / THREADS; ++t) {
            const int idx = tid + t * THREADS;
            const int r = idx / BK;
            const int c = idx % BK;
            As[r][c] = A[(size_t)(a_row0 + r) * K + k0 + c];
        }
        // B tile: 16x128 = 2048 elements, 每线程 8 个
#pragma unroll
        for (int t = 0; t < (BK * BN) / THREADS; ++t) {
            const int idx = tid + t * THREADS;
            const int r = idx / BN;
            const int c = idx % BN;
            Bs[r][c] = B[(size_t)(k0 + r) * N + b_col0 + c];
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[threadIdx.y * TM + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][threadIdx.x * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = a_row0 + threadIdx.y * TM + i;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = b_col0 + threadIdx.x * TN + j;
            if (row < M && col < N) C[(size_t)row * N + col] = acc[i][j];
        }
    }
}

static void launch(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    gemm_blocktile<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char** argv) {
    int M, N, K;
    parse_dims(argc, argv, M, N, K);
    if (M % BM || N % BN || K % BK) {
        fprintf(stderr, "v3 requires M%%%d==0, N%%%d==0, K%%%d==0\n", BM, BN, BK);
        return 1;
    }
    return run_bench("v3_blocktile",
                     "v2 + register blocking: block tile 128x128, 8x8 per thread, 256 threads",
                     M, N, K, launch, 2, 5);
}
