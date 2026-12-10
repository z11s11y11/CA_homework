// CPU reference for GEMM C = A x B (FP32 in, FP64 accumulate, FP32 out).
// Inputs are generated with the same deterministic RNG as the CUDA variants.
// Build: g++ -O3 -march=native -fopenmp -std=c++17 gemm_ref.cpp -o build/gemm_ref
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <omp.h>
#include "../../common/rng.hpp"

int main(int argc, char **argv) {
    int M = 4096, N = 4096, K = 4096;
    const char *out = "build/C_ref.bin";
    unsigned long long seed = 12345;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--out")) out = argv[++i];
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[++i], nullptr, 10);
        else {
            int v = atoi(argv[i]);
            if (pos == 0) M = v; else if (pos == 1) N = v; else if (pos == 2) K = v;
            ++pos;
        }
    }
    const size_t asz = (size_t)M * K, bsz = (size_t)K * N, csz = (size_t)M * N;
    std::vector<float> A(asz), B(bsz);
    std::vector<float> C(csz);
    fill_random(A.data(), asz, seed);
    fill_random(B.data(), bsz, seed * 2 + 1);

    double t0 = omp_get_wtime();
#pragma omp parallel
    {
        std::vector<double> acc(N);
#pragma omp for schedule(static)
        for (int i = 0; i < M; ++i) {
            std::fill(acc.begin(), acc.end(), 0.0);
            const float *a = &A[(size_t)i * K];
            for (int k = 0; k < K; ++k) {
                const double av = a[k];
                const float *b = &B[(size_t)k * N];
                for (int j = 0; j < N; ++j) acc[j] += av * b[j];
            }
            float *c = &C[(size_t)i * N];
            for (int j = 0; j < N; ++j) c[j] = (float)acc[j];
        }
    }
    double t1 = omp_get_wtime();

    double sum = 0.0;
    for (size_t i = 0; i < csz; ++i) sum += C[i];
    FILE *f = fopen(out, "wb");
    if (!f) { fprintf(stderr, "cannot open %s\n", out); return 1; }
    fwrite(C.data(), sizeof(float), csz, f);
    fclose(f);
    double flops = 2.0 * M * N * K;
    printf("ref_time_s=%.4f ref_gflops=%.2f checksum=%.6f out=%s elements=%zu\n",
           t1 - t0, flops / ((t1 - t0) * 1e9), sum / (double)csz, out, csz);
    return 0;
}
