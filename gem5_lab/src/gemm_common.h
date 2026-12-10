/*
 * gemm_common.h —— GEMM(128,128,80, FP32) 各版本共用的数据生成与结果输出。
 *
 * 设计要点：
 *  1. 使用自实现的 LCG 而非 rand()，保证 x86 原生运行与 gem5 SE 模拟下
 *     得到完全一致的输入数据；
 *  2. 所有版本的累加顺序都沿 k 递增（见各 .c 文件），因此三种实现的
 *     浮点结果逐位相同，可直接用 checksum 交叉验证正确性；
 *  3. 程序只做「初始化 -> GEMM -> 打印结果」三件事，尽量把 gem5 统计窗口
 *     中与 GEMM 无关的开销压到最低。
 */
#ifndef GEMM_COMMON_H
#define GEMM_COMMON_H

#include <stdio.h>
#include <stdlib.h>

#define GEMM_M 128
#define GEMM_N 128
#define GEMM_K 80

/* 确定性伪随机数：线性同余，落在 [-1, 1) */
static inline float lcg_next(unsigned int *state) {
    *state = (*state * 1664525u) + 1013904223u;
    return ((float)((*state >> 8) & 0xFFFFu) / 65535.0f) * 2.0f - 1.0f;
}

static void init_matrix(float *a, int rows, int cols, unsigned int seed) {
    unsigned int s = seed;
    int n = rows * cols;
    for (int i = 0; i < n; ++i) {
        a[i] = lcg_next(&s);
    }
}

/* 与累加顺序无关的稳定校验和：逐元素转 double 后求和 */
static double checksum(const float *c, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += (double)c[i];
    }
    return s;
}

/* 统一的结果输出格式，供 collect.py / 校验脚本解析 */
static void report(const char *name, const float *c) {
    printf("GEMM %s M=%d N=%d K=%d\n", name, GEMM_M, GEMM_N, GEMM_K);
    printf("checksum %.12f\n", checksum(c, GEMM_M * GEMM_N));
    printf("c00 %.9f c11 %.9f clast %.9f\n", c[0], c[GEMM_N + 1],
           c[GEMM_M * GEMM_N - 1]);
    printf("DONE\n");
}

#endif /* GEMM_COMMON_H */
