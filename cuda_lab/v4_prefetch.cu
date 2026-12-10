// v4_prefetch.cu -- 在 v3 基础上加入数据预取 (data prefetch / software pipelining)
//   (1) float4 向量化全局加载: 16B/线程/次, 减少访存指令数与内存事务数
//   (2) 共享内存双缓冲 (double buffering): 计算当前 tile 的同时,
//       把下一个 tile 的全局数据预取到寄存器, 计算结束后再写入共享内存另一块 buffer,
//       从而把全局访存延迟隐藏到计算之后 (compute / memory overlap)。
// block tile = 128x128, BK=16, 16x16=256 threads, 每线程 8x8 寄存器 tile。
#include "gemm_common.h"

#define BM 128
#define BN 128
#define BK 16
#define TM 8
#define TN 8
#define THREADS 256
#define A_F4_PER_ROW (BK / 4)    // 每行 4 个 float4
#define B_F4_PER_ROW (BN / 4)    // 每行 32 个 float4
#define A_F4_TOTAL (BM * A_F4_PER_ROW)   // 512
#define B_F4_TOTAL (BK * B_F4_PER_ROW)   // 512
#define F4_PER_THREAD (A_F4_TOTAL / THREADS)  // 2

__device__ __forceinline__ void load_tile_regs(
        const float* __restrict__ A, const float* __restrict__ B,
        int a_row0, int b_col0, int k0, int N, int K, int tid,
        float4 (&ra)[F4_PER_THREAD], float4 (&rb)[F4_PER_THREAD]) {
#pragma unroll
    for (int t = 0; t < F4_PER_THREAD; ++t) {
        const int idx = tid + t * THREADS;
        const int r  = idx / A_F4_PER_ROW;
        const int c4 = idx % A_F4_PER_ROW;
        ra[t] = *reinterpret_cast<const float4*>(A + (size_t)(a_row0 + r) * K + k0 + c4 * 4);
    }
#pragma unroll
    for (int t = 0; t < F4_PER_THREAD; ++t) {
        const int idx = tid + t * THREADS;
        const int r  = idx / B_F4_PER_ROW;
        const int c4 = idx % B_F4_PER_ROW;
        rb[t] = *reinterpret_cast<const float4*>(B + (size_t)(k0 + r) * N + b_col0 + c4 * 4);
    }
}

__device__ __forceinline__ void store_tile_smem(
        int buf, int tid,
        float (*As)[BM][BK], float (*Bs)[BK][BN],
        const float4 (&ra)[F4_PER_THREAD], const float4 (&rb)[F4_PER_THREAD]) {
#pragma unroll
    for (int t = 0; t < F4_PER_THREAD; ++t) {
        const int idx = tid + t * THREADS;
        const int r  = idx / A_F4_PER_ROW;
        const int c4 = idx % A_F4_PER_ROW;
        *reinterpret_cast<float4*>(&As[buf][r][c4 * 4]) = ra[t];
    }
#pragma unroll
    for (int t = 0; t < F4_PER_THREAD; ++t) {
        const int idx = tid + t * THREADS;
        const int r  = idx / B_F4_PER_ROW;
        const int c4 = idx % B_F4_PER_ROW;
        *reinterpret_cast<float4*>(&Bs[buf][r][c4 * 4]) = rb[t];
    }
}

__global__ __launch_bounds__(THREADS) void gemm_prefetch(
        const float* __restrict__ A,
        const float* __restrict__ B,
        float* __restrict__ C,
        int M, int N, int K) {
    __shared__ __align__(16) float As[2][BM][BK];
    __shared__ __align__(16) float Bs[2][BK][BN];

    const int tid = threadIdx.y * 16 + threadIdx.x;
    const int a_row0 = blockIdx.y * BM;
    const int b_col0 = blockIdx.x * BN;
    const int n_tiles = K / BK;

    float acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

    float4 ra[F4_PER_THREAD], rb[F4_PER_THREAD];

    // 预装载第 0 个 tile
    load_tile_regs(A, B, a_row0, b_col0, 0, N, K, tid, ra, rb);
    store_tile_smem(0, tid, As, Bs, ra, rb);
    __syncthreads();

    for (int t = 0; t < n_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const bool more = (t + 1 < n_tiles);

        // 软件流水: 先发起下一 tile 的全局加载 (LDG 进入寄存器), 与下面的计算重叠
        if (more) load_tile_regs(A, B, a_row0, b_col0, (t + 1) * BK, N, K, tid, ra, rb);

        // 用当前共享内存 tile 计算 (寄存器 tile 8x8)
#pragma unroll
        for (int k = 0; k < BK; ++k) {
            float a[TM], b[TN];
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[cur][threadIdx.y * TM + i][k];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[cur][k][threadIdx.x * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }

        if (more) {
            __syncthreads();                // 保证所有线程已读完 nxt buffer 的旧数据
            store_tile_smem(nxt, tid, As, Bs, ra, rb);
            __syncthreads();                // 保证写入对下一轮计算可见
        }
    }

#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int row = a_row0 + threadIdx.y * TM + i;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = b_col0 + threadIdx.x * TN + j;
            C[(size_t)row * N + col] = acc[i][j];
        }
    }
}

static void launch(const float* A, const float* B, float* C, int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid(N / BN, M / BM);
    gemm_prefetch<<<grid, block>>>(A, B, C, M, N, K);
}

int main(int argc, char** argv) {
    int M, N, K;
    parse_dims(argc, argv, M, N, K);
    if (M % BM || N % BN || K % BK) {
        fprintf(stderr, "v4 requires M%%%d==0, N%%%d==0, K%%%d==0\n", BM, BN, BK);
        return 1;
    }
    return run_bench("v4_prefetch",
                     "v3 + float4 vectorized loads + double-buffered shared-memory prefetch (software pipeline)",
                     M, N, K, launch, 2, 5);
}
