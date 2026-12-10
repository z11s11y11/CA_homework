/*
 * gemm_looporder.c —— 软件优化一：循环重排（i-k-j）+ 行累加器。
 *
 *   for i
 *     acc[N] = 0                    // N=128 个 float = 512B
 *     for k
 *       a = A[i][k]                 // 标量，随 k 连续
 *       for j
 *         acc[j] += a * B[k][j]     // B、acc 都随 j 连续
 *     C[i][:] = acc
 *
 * 与 baseline 相比的改动：
 *  - 把 k 提到次外层、j 放到最内层，使 B[k][j] 与 acc[j] 都是
 *    「按行连续访问」，每次 cache line 取回后被连续 16 个 j 复用；
 *  - A[i][k] 在 j 循环中被复用 N 次（寄存器级复用）；
 *  - 代价是 acc[N] 需要一整行累加器（512B，放 L1 甚至寄存器/栈），
 *    但对 128 列的规模完全可接受。
 *
 * 这一步只改循环顺序、不改数据布局，属于纯软件优化。
 *
 * 编译：gcc -O2 -fno-tree-vectorize -static gemm_looporder.c -o gemm_looporder
 */
#include "gemm_common.h"

static void gemm_ikj(const float *A, const float *B, float *C) {
    for (int i = 0; i < GEMM_M; ++i) {
        float acc[GEMM_N];
        for (int j = 0; j < GEMM_N; ++j) acc[j] = 0.0f;

        for (int k = 0; k < GEMM_K; ++k) {
            const float a = A[i * GEMM_K + k];
            const float *b_row = &B[k * GEMM_N];
            for (int j = 0; j < GEMM_N; ++j) {
                acc[j] += a * b_row[j];
            }
        }

        for (int j = 0; j < GEMM_N; ++j) C[i * GEMM_N + j] = acc[j];
    }
}

int main(void) {
    static float A[GEMM_M * GEMM_K];
    static float B[GEMM_K * GEMM_N];
    static float C[GEMM_M * GEMM_N];

    init_matrix(A, GEMM_M, GEMM_K, 12345u);
    init_matrix(B, GEMM_K, GEMM_N, 67890u);
    for (int i = 0; i < GEMM_M * GEMM_N; ++i) C[i] = 0.0f;

    gemm_ikj(A, B, C);

    report("looporder_ikj", C);
    return 0;
}
