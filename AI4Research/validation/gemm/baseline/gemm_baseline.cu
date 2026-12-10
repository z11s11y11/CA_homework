// GEMM baseline: one thread per output element, direct global loads.
// This is intentionally naive: B is read with stride N (uncoalesced per warp
// across the k loop), no data reuse, no shared memory.
#include "../harness.hpp"

__global__ void gemm_naive(const float *A, const float *B, float *C,
                           int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k)
        acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

static void gemm_launch(const float *A, const float *B, float *C,
                        int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    gemm_naive<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char **argv) { return gemm_driver(argc, argv, gemm_launch); }
