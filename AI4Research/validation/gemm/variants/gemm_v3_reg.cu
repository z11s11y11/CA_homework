// GEMM stage 3: + register tiling 4x4 and float4 (128-bit) global->shared
// loads (catalog #3,#4).  64x64 block tile, 16x16 threads, BK=16.
#include "../harness.hpp"

#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4

__global__ void gemm_v3_reg(const float *__restrict__ A,
                            const float *__restrict__ B,
                            float *__restrict__ C,
                            int M, int N, int K) {
    __shared__ __align__(16) float As[BM][BK + 4];   // row stride 20 floats = 80 B
    __shared__ __align__(16) float Bs[BK][BN + 4];   // row stride 68 floats = 272 B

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
        // 64*16 floats = 256 float4 -> one float4 per thread
        {
            int r = tid >> 2, kq = tid & 3;
            *reinterpret_cast<float4 *>(&As[r][kq * 4]) =
                *reinterpret_cast<const float4 *>(&A[(a_base + r) * K + k0 + kq * 4]);
        }
        // 16*64 floats = 256 float4 -> one float4 per thread
        {
            int k = tid >> 4, nq = tid & 15;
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
    gemm_v3_reg<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char **argv) { return gemm_driver(argc, argv, gemm_launch); }
