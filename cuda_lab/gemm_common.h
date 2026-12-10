// gemm_common.h -- 通用矩阵乘法实验公共头文件
// 提供: 确定性伪随机矩阵生成 / CPU 参考实现 / 误差统计 / CUDA 错误检查 / 计时与基准驱动
#ifndef GEMM_COMMON_H
#define GEMM_COMMON_H

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#ifdef _OPENMP
#include <omp.h>
#endif

// ---------------------------------------------------------------------------
// CUDA 错误检查
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                        \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error: %s  at %s:%d\n",                      \
                    cudaGetErrorString(_e), __FILE__, __LINE__);               \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// 确定性伪随机数: 由元素下标直接决定取值 (splitmix64 哈希)
// 好处: 不依赖遍历顺序/线程数, 任何机器上按同一下标生成的值完全一致,
//       因此 CPU 与 GPU 端可以独立生成同一矩阵, 便于互验。
// 取值区间 [-1, 1)
// ---------------------------------------------------------------------------
static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

static inline float det_rand(long long idx, uint64_t seed) {
    uint64_t z = splitmix64((uint64_t)idx ^ (seed * 0xD1B54A32D192ED03ULL));
    // 取高 24 位 -> [0,1) -> [-1,1)
    return (float)((double)(z >> 40) * (1.0 / 16777216.0) * 2.0 - 1.0);
}

static inline void fill_matrix(float* p, size_t n, uint64_t seed) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long i = 0; i < (long long)n; ++i) p[i] = det_rand(i, seed);
}

// ---------------------------------------------------------------------------
// CPU 参考实现: 行列分块 + 双精度累加, OpenMP 并行 (仅用于正确性参考, 不参与计时)
// ---------------------------------------------------------------------------
static inline void cpu_gemm_ref(const float* A, const float* B, float* C,
                                int M, int N, int K) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < M; ++i) {
        std::vector<double> acc((size_t)N, 0.0);
        const float* a = A + (size_t)i * K;
        for (int k = 0; k < K; ++k) {
            const double av = (double)a[k];
            const float* b = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) acc[(size_t)j] += av * (double)b[j];
        }
        for (int j = 0; j < N; ++j) C[(size_t)i * N + j] = (float)acc[(size_t)j];
    }
}

// ---------------------------------------------------------------------------
// 误差统计
//   max_abs  : max |C - Cref|
//   max_rel  : max |C-Cref| / max(|Cref|, 1e-3)   (分母下限 1e-3, 避免除零)
//   rel_fro  : ||C-Cref||_F / ||Cref||_F          (整体相对误差, 主判据)
//   frac_bad : |C-Cref| > 1e-3 * max(|Cref|,1.0) 的元素比例
// ---------------------------------------------------------------------------
struct ErrStats {
    double max_abs;
    double max_rel;
    double rel_fro;
    double frac_bad;
    long long bad_cnt;
};

static inline ErrStats compare_matrix(const float* C, const float* Cref,
                                      size_t n, long long /*check_rows*/, int /*N*/) {
    ErrStats s;
    double max_abs = 0.0, max_rel = 0.0;
    double num = 0.0, den = 0.0, bad = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) \
    reduction(max : max_abs, max_rel) reduction(+ : num, den, bad)
#endif
    for (long long i = 0; i < (long long)n; ++i) {
        const double d  = (double)C[i] - (double)Cref[i];
        const double ad = fabs(d);
        const double ar = fabs((double)Cref[i]);
        const double rel = ad / (ar > 1e-3 ? ar : 1e-3);
        if (ad > max_abs) max_abs = ad;
        if (rel > max_rel) max_rel = rel;
        num += d * d;
        den += (double)Cref[i] * (double)Cref[i];
        if (ad > 1e-3 * (ar > 1.0 ? ar : 1.0)) bad += 1.0;
    }
    s.max_abs  = max_abs;
    s.max_rel  = max_rel;
    s.rel_fro  = sqrt(num / den);
    s.bad_cnt  = (long long)bad;
    s.frac_bad = bad / (double)n;
    return s;
}

// ---------------------------------------------------------------------------
// GPU 计时 (cudaEvent): 先 warmup 次, 再连测 iters 次, 报告平均值与最小值
// ---------------------------------------------------------------------------
typedef void (*LaunchFn)(const float*, const float*, float*, int, int, int);

struct BenchResult {
    double mean_ms;
    double min_ms;
    double max_ms;
    double gflops;      // 按 mean_ms 计算
    double gflops_min;  // 按 min_ms 计算
};

static inline BenchResult bench_kernel(LaunchFn fn, const float* dA,
                                       const float* dB, float* dC,
                                       int M, int N, int K,
                                       int warmup, int iters) {
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < warmup; ++i) fn(dA, dB, dC, M, N, K);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ts;
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(cudaEventRecord(ev0));
        fn(dA, dB, dC, M, N, K);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        ts.push_back((double)ms);
    }
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));

    BenchResult r;
    double sum = 0.0;
    r.min_ms = 1e30; r.max_ms = 0.0;
    for (double t : ts) { sum += t; if (t < r.min_ms) r.min_ms = t; if (t > r.max_ms) r.max_ms = t; }
    r.mean_ms = sum / (double)ts.size();
    const double flops = 2.0 * (double)M * (double)N * (double)K;
    r.gflops     = flops / (r.mean_ms * 1e6);
    r.gflops_min = flops / (r.min_ms * 1e6);
    return r;
}

// ---------------------------------------------------------------------------
// 统一驱动: 分配/生成矩阵 -> 参考结果 -> 计时 -> 误差比对 -> 打印
// ---------------------------------------------------------------------------
static inline int run_bench(const char* version,
                            const char* technique,
                            int M, int N, int K,
                            LaunchFn fn,
                            int warmup = 2, int iters = 5) {
    const size_t szA = (size_t)M * K;
    const size_t szB = (size_t)K * N;
    const size_t szC = (size_t)M * N;
    const double flops = 2.0 * (double)M * (double)N * (double)K;

    printf("==================================================================\n");
    printf("Version   : %s\n", version);
    printf("Technique : %s\n", technique);
    printf("Problem   : M=%d N=%d K=%d  (FP32)\n", M, N, K);
    printf("FLOPs     : 2*M*N*K = %.6e\n", flops);
    printf("Mem       : A=%.1f MiB  B=%.1f MiB  C=%.1f MiB\n",
           szA * 4.0 / 1048576.0, szB * 4.0 / 1048576.0, szC * 4.0 / 1048576.0);
    fflush(stdout);

    float* hA = (float*)malloc(szA * sizeof(float));
    float* hB = (float*)malloc(szB * sizeof(float));
    float* hC = (float*)malloc(szC * sizeof(float));
    float* hR = (float*)malloc(szC * sizeof(float));
    if (!hA || !hB || !hC || !hR) { fprintf(stderr, "host malloc failed\n"); return 1; }

    fill_matrix(hA, szA, 1);
    fill_matrix(hB, szB, 2);
    printf("Generating CPU reference (double accumulation, OpenMP)...\n");
    fflush(stdout);
    auto t0 = std::chrono::high_resolution_clock::now();
    cpu_gemm_ref(hA, hB, hR, M, N, K);
    auto t1 = std::chrono::high_resolution_clock::now();
    double ref_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("CPU reference done in %.1f ms (not part of GPU timing)\n", ref_ms);
    fflush(stdout);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, szA * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, szB * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, szC * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA, szA * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, szB * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC, 0, szC * sizeof(float)));
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("Warmup %d, then timed runs: %d (cudaEvent)\n", warmup, iters);
    fflush(stdout);
    BenchResult br = bench_kernel(fn, dA, dB, dC, M, N, K, warmup, iters);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hC, dC, szC * sizeof(float), cudaMemcpyDeviceToHost));
    ErrStats es = compare_matrix(hC, hR, szC, M, N);

    printf("---- RESULT %s ----\n", version);
    printf("mean_ms        : %.4f\n", br.mean_ms);
    printf("min_ms         : %.4f\n", br.min_ms);
    printf("max_ms         : %.4f\n", br.max_ms);
    printf("GFLOPS(mean)   : %.2f\n", br.gflops);
    printf("GFLOPS(min)    : %.2f\n", br.gflops_min);
    printf("max_abs_err    : %.6e\n", es.max_abs);
    printf("max_rel_err    : %.6e\n", es.max_rel);
    printf("rel_fro_err    : %.6e\n", es.rel_fro);
    printf("frac_bad(>1e-3): %.6e  (%lld elements)\n", es.frac_bad, es.bad_cnt);
    printf("correctness    : %s\n",
           (es.rel_fro < 1e-3 && es.max_abs < 1e-2) ? "PASS" : "FAIL");
    printf("---- END %s ----\n\n", version);
    fflush(stdout);

    free(hA); free(hB); free(hC); free(hR);
    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return (es.rel_fro < 1e-3 && es.max_abs < 1e-2) ? 0 : 2;
}

// 解析命令行: -m -n -k (默认 20480 2048 8192)
static inline void parse_dims(int argc, char** argv, int& M, int& N, int& K) {
    M = 20480; N = 2048; K = 8192;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) K = atoi(argv[++i]);
    }
}

#endif  // GEMM_COMMON_H
