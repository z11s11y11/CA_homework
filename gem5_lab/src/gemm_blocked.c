/*
 * gemm_blocked.c —— 软件优化二：数据重排（B 转置）+ 矩阵分块 + 寄存器分块。
 *
 * 三步改动：
 *  1. 数据排列：把 B(K x N) 转置成 BT(N x K)。于是「取 B 的一列」变成
 *     「取 BT 的一行」，天然连续；BT 总大小 80*128*4 = 40KB，转置本身
 *     只做一次，成本 O(K*N) 远小于 GEMM 的 O(M*N*K)。
 *  2. 矩阵分块：对 C 按 (TI x TJ) = (8 x 16) 分块，块内做 K 方向的完整
 *     累加。目的不是让数据「装进 L1」（40KB 本来就能装），而是缩短
 *     A/BT 的复用距离、提高寄存器/栈数组的复用率。
 *  3. 寄存器分块：每个 (i, jj) 组合维护 TJ=16 个累加器 acc[TJ]，
 *     一次 k 迭代做 16 次 FMA，共享同一个 A 元素和 16 个 BT 元素，
 *     把「每次乘加都要访存」变成「一次访存喂 16 次乘加」。
 *
 * 累加顺序仍然是 k 从 0 到 K-1，因此浮点结果与 baseline 逐位一致，
 * 便于正确性交叉验证。
 *
 * 编译：gcc -O2 -fno-tree-vectorize -static gemm_blocked.c -o gemm_blocked
 */
#include "gemm_common.h"

#define TI 8
#define TJ 16

static void transpose_b(const float *B, float *BT) {
    for (int k = 0; k < GEMM_K; ++k) {
        for (int j = 0; j < GEMM_N; ++j) {
            BT[j * GEMM_K + k] = B[k * GEMM_N + j];
        }
    }
}

static void gemm_blocked(const float *A, const float *BT, float *C) {
    for (int ii = 0; ii < GEMM_M; ii += TI) {
        const int iend = (ii + TI < GEMM_M) ? (ii + TI) : GEMM_M;
        for (int jj = 0; jj < GEMM_N; jj += TJ) {
            const int jend = (jj + TJ < GEMM_N) ? (jj + TJ) : GEMM_N;
            const int jcount = jend - jj;

            for (int i = ii; i < iend; ++i) {
                float acc[TJ];
                for (int j = 0; j < TJ; ++j) acc[j] = 0.0f;

                const float *a_row = &A[i * GEMM_K];
                for (int k = 0; k < GEMM_K; ++k) {
                    const float a = a_row[k];
                    const float *bt = &BT[jj * GEMM_K + k];
                    for (int j = 0; j < jcount; ++j) {
                        acc[j] += a * bt[j * GEMM_K];
                    }
                }

                for (int j = 0; j < jcount; ++j) {
                    C[i * GEMM_N + jj + j] = acc[j];
                }
            }
        }
    }
}

int main(void) {
    static float A[GEMM_M * GEMM_K];
    static float B[GEMM_K * GEMM_N];
    static float BT[GEMM_N * GEMM_K];
    static float C[GEMM_M * GEMM_N];

    init_matrix(A, GEMM_M, GEMM_K, 12345u);
    init_matrix(B, GEMM_K, GEMM_N, 67890u);
    for (int i = 0; i < GEMM_M * GEMM_N; ++i) C[i] = 0.0f;

    transpose_b(B, BT);
    gemm_blocked(A, BT, C);

    report("blocked_transpose_regtile", C);
    return 0;
}
