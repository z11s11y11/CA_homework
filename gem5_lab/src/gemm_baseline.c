/*
 * gemm_baseline.c —— Baseline：最朴素的三重循环 i-j-k。
 *
 *   for i        (M = 128)
 *     for j      (N = 128)
 *       for k    (K = 80)
 *         C[i][j] += A[i][k] * B[k][j]
 *
 * 访存特征：
 *  - A[i][k] 在内层循环 k 上连续，一行 A 只有 80*4=320B，可常驻 L1；
 *  - B[k][j] 在内层循环 k 上以 N*4=512B 的步长跨行访问，每次都要换一条
 *    cache line —— 这是最典型的「列访问 / stride-N」坏模式，也是本实验
 *    要优化的核心瓶颈；
 *  - C[i][j] 有寄存器累加，写回只发生一次。
 *
 * 编译：gcc -O2 -fno-tree-vectorize -static gemm_baseline.c -o gemm_baseline
 */
#include "gemm_common.h"

static void gemm_naive(const float *A, const float *B, float *C) {
    for (int i = 0; i < GEMM_M; ++i) {
        for (int j = 0; j < GEMM_N; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < GEMM_K; ++k) {
                acc += A[i * GEMM_K + k] * B[k * GEMM_N + j];
            }
            C[i * GEMM_N + j] = acc;
        }
    }
}

int main(void) {
    static float A[GEMM_M * GEMM_K];
    static float B[GEMM_K * GEMM_N];
    static float C[GEMM_M * GEMM_N];

    init_matrix(A, GEMM_M, GEMM_K, 12345u);
    init_matrix(B, GEMM_K, GEMM_N, 67890u);
    for (int i = 0; i < GEMM_M * GEMM_N; ++i) C[i] = 0.0f;

    gemm_naive(A, B, C);

    report("baseline_ijk", C);
    return 0;
}
