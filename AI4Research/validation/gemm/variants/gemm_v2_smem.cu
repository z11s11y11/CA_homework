// GEMM stage 2: coalesced global loads + shared-memory tiling (catalog #1,#2).
// 32x32 output tile per block, one output per thread, BK=32 k-step.
// Requires M%32==0, N%32==0, K%32==0 for the fast path used in validation.
#include "../harness.hpp"

#define BM 32
#define BN 32
#define BK 32

__global__ void gemm_v2_smem(const float *__restrict__ A,
                             const float *__restrict__ B,
                             float *__restrict__ C,
                             int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * BM + ty;
    const int col = blockIdx.x * BN + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        As[ty][tx] = A[row * K + k0 + tx];          // coalesced along tx
        Bs[ty][tx] = B[(k0 + ty) * N + col];        // coalesced along tx
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k)
            acc += As[ty][k] * Bs[k][tx];           // As broadcast, Bs conflict-free
        __syncthreads();
    }
    if (row < M && col < N) C[row * N + col] = acc;
}

static void gemm_launch(const float *A, const float *B, float *C,
                        int M, int N, int K) {
    dim3 block(BN, BM);                 // 32x32 = 1024 threads
    dim3 grid(N / BN, M / BM);
    gemm_v2_smem<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char **argv) { return gemm_driver(argc, argv, gemm_launch); }
