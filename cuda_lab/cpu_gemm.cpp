// cpu_gemm.cpp -- CPU 端 GEMM 基线
//   naive_ijk : 教科书式三重循环 C[i][j] += A[i][k] * B[k][j], -O3 -march=native -fopenmp
//   opt_ikj   : 把 j 放到最内层 (i-k-j) 的版本, 便于向量化与顺序访存, 作为对照
// 计时: std::chrono 墙钟 (单次运行, 已足够长; 另外先跑一次小规模预热 CPU 频率)
#include "gemm_common.h"
#include <omp.h>

static void naive_ijk(const float* A, const float* B, float* C, int M, int N, int K) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* a = A + (size_t)i * K;
        float* c = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) {
            float s = 0.0f;
            for (int k = 0; k < K; ++k) s += a[k] * B[(size_t)k * N + j];
            c[j] = s;
        }
    }
}

static void opt_ikj(const float* A, const float* B, float* C, int M, int N, int K) {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        const float* a = A + (size_t)i * K;
        float* c = C + (size_t)i * N;
        for (int j = 0; j < N; ++j) c[j] = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float av = a[k];
            const float* b = B + (size_t)k * N;
            for (int j = 0; j < N; ++j) c[j] += av * b[j];
        }
    }
}

int main(int argc, char** argv) {
    int M = 20480, N = 2048, K = 8192;
    bool do_naive = true, do_ikj = true;
    int nthreads = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) M = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) N = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) K = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--skip-naive")) do_naive = false;
        else if (!strcmp(argv[i], "--only-naive")) do_ikj = false;
    }
    if (nthreads > 0) omp_set_num_threads(nthreads);
    const int nt = omp_get_max_threads();

    const size_t szA = (size_t)M * K, szB = (size_t)K * N, szC = (size_t)M * N;
    const double flops = 2.0 * (double)M * (double)N * (double)K;

    printf("==================================================================\n");
    printf("CPU GEMM baseline\n");
    printf("Problem   : M=%d N=%d K=%d (FP32)\n", M, N, K);
    printf("FLOPs     : %.6e\n", flops);
    printf("OpenMP    : %d threads\n", nt);
    printf("Compiler  : g++ -O3 -march=native -fopenmp\n");
    fflush(stdout);

    float* A = (float*)malloc(szA * sizeof(float));
    float* B = (float*)malloc(szB * sizeof(float));
    float* C = (float*)malloc(szC * sizeof(float));
    float* R = (float*)malloc(szC * sizeof(float));
    if (!A || !B || !C || !R) { fprintf(stderr, "malloc failed\n"); return 1; }
    fill_matrix(A, szA, 1);
    fill_matrix(B, szB, 2);

    // 小规模预热, 让 CPU 进入稳定频率 (不参与计时)
    {
        const int m0 = 256, n0 = 256, k0 = 256;
        std::vector<float> a0((size_t)m0 * k0), b0((size_t)k0 * n0), c0((size_t)m0 * n0);
        for (int t = 0; t < 3; ++t) naive_ijk(a0.data(), b0.data(), c0.data(), m0, n0, k0);
    }

    auto run = [&](const char* name, void (*fn)(const float*, const float*, float*, int, int, int)) {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn(A, B, C, M, N, K);
        auto t1 = std::chrono::high_resolution_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double g = flops / (ms * 1e6);
        printf("---- RESULT %s ----\n", name);
        printf("time_ms        : %.2f\n", ms);
        printf("GFLOPS         : %.4f\n", g);
        fflush(stdout);
        return ms;
    };

    if (do_naive) run("cpu_naive_ijk", naive_ijk);
    if (do_ikj)   run("cpu_opt_ikj", opt_ikj);

    // 用双精度参考检验 CPU 浮点结果
    printf("Generating double-precision reference for CPU accuracy check...\n");
    fflush(stdout);
    cpu_gemm_ref(A, B, R, M, N, K);
    ErrStats es = compare_matrix(C, R, szC, M, N);
    printf("---- RESULT cpu_accuracy ----\n");
    printf("max_abs_err    : %.6e\n", es.max_abs);
    printf("max_rel_err    : %.6e\n", es.max_rel);
    printf("rel_fro_err    : %.6e\n", es.rel_fro);
    printf("---- END ----\n\n");
    fflush(stdout);

    free(A); free(B); free(C); free(R);
    return 0;
}
