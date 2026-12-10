// GEMM stage 4: 128x128 block tile, 8x8 register tile per thread, float4
// vectorized global->shared loads (catalog #3,#4 + larger tile #9).
// 256 threads/block, BK=16.
#include "../harness.hpp"

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8

__global__ void __launch_bounds__(256)
gemm_v4_vec(const float *__restrict__ A, const float *__restrict__ B,
            float *__restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) float As[BM][BK + 4];   // 128x20 floats, row 80 B
    __shared__ __align__(16) float Bs[BK][BN + 4];   // 16x132 floats, row 528 B

    const int tid = threadIdx.y * 16 + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row0 = blockIdx.y * BM + ty * TM;
    const int col0 = blockIdx.x * BN + tx * TN;
    const int a_base = blockIdx.y * BM;
    const int b_base = blockIdx.x * BN;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        // A tile: 128*16 floats = 512 float4, 2 per thread
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            int idx = tid * 2 + q;
            int r = idx >> 2, kq = idx & 3;
            *reinterpret_cast<float4 *>(&As[r][kq * 4]) =
                *reinterpret_cast<const float4 *>(&A[(a_base + r) * K + k0 + kq * 4]);
        }
        // B tile: 16*128 floats = 512 float4, 2 per thread
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            int idx = tid * 2 + q;
            int k = idx >> 5, nq = idx & 31;
            *reinterpret_cast<float4 *>(&Bs[k][nq * 4]) =
                *reinterpret_cast<const float4 *>(&B[(k0 + k) * N + b_base + nq * 4]);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[ty * TM + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k][tx * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) C[(row0 + i) * N + col0 + j] = acc[i][j];
}

static void gemm_launch(const float *A, const float *B, float *C,
                        int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid(N / BN, M / BM);
    gemm_v4_vec<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char **argv) { return gemm_driver(argc, argv, gemm_launch); }
