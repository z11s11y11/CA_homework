// GEMM stage 5: stage-4 tiling + double-buffered async copy (cp.async,
// catalog #6): overlap the next A/B tile's global->shared transfer with the
// current tile's FMA work.  sm_80+ only.
#include <cuda_pipeline.h>
#include "../harness.hpp"

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8

__global__ void __launch_bounds__(256)
gemm_v5_async(const float *__restrict__ A, const float *__restrict__ B,
              float *__restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) float As[2][BM][BK + 4];
    __shared__ __align__(16) float Bs[2][BK][BN + 4];

    const int tid = threadIdx.y * 16 + threadIdx.x;
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row0 = blockIdx.y * BM + ty * TM;
    const int col0 = blockIdx.x * BN + tx * TN;
    const int a_base = blockIdx.y * BM;
    const int b_base = blockIdx.x * BN;

    auto load_tile = [&](int buf, int k0) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            int idx = tid * 2 + q;
            int r = idx >> 2, kq = idx & 3;
            __pipeline_memcpy_async(&As[buf][r][kq * 4],
                                    &A[(a_base + r) * K + k0 + kq * 4], 16);
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            int idx = tid * 2 + q;
            int k = idx >> 5, nq = idx & 31;
            __pipeline_memcpy_async(&Bs[buf][k][nq * 4],
                                    &B[(k0 + k) * N + b_base + nq * 4], 16);
        }
        __pipeline_commit();
    };

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    int buf = 0;
    load_tile(buf, 0);

    for (int k0 = 0; k0 < K; k0 += BK) {
        if (k0 + BK < K) {
            load_tile(buf ^ 1, k0 + BK);
            __pipeline_wait_prior(1);   // current buffer ready, next still in flight
        } else {
            __pipeline_wait_prior(0);
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[buf][ty * TM + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[buf][k][tx * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
        buf ^= 1;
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
    gemm_v5_async<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char **argv) { return gemm_driver(argc, argv, gemm_launch); }
