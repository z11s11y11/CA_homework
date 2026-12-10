#pragma once
// Shared host harness for every GEMM variant: CLI parsing, deterministic input
// generation, CUDA event timing, checksum and raw output dump.  Each kernel
// file only defines its __global__ kernel and a `gemm_launch` function.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>
#include "../common/rng.hpp"

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, \
            cudaGetErrorString(e_)); exit(1); } } while (0)

struct GemmCli {
    int M = 4096, N = 4096, K = 4096;
    int repeat = 10, warmup = 5;
    const char *dump = nullptr;
    unsigned long long seed = 12345;
};

inline void gemm_parse_cli(int argc, char **argv, GemmCli &c) {
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--repeat")) c.repeat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup")) c.warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump")) c.dump = argv[++i];
        else if (!strcmp(argv[i], "--seed")) c.seed = strtoull(argv[++i], nullptr, 10);
        else if (argv[i][0] == '-') { fprintf(stderr, "unknown flag %s\n", argv[i]); exit(2); }
        else {
            int v = atoi(argv[i]);
            if (pos == 0) c.M = v; else if (pos == 1) c.N = v;
            else if (pos == 2) c.K = v; ++pos;
        }
    }
    if (c.repeat < 1) c.repeat = 1;
}

typedef void (*GemmLaunchFn)(const float *, const float *, float *, int, int, int);

inline int gemm_driver(int argc, char **argv, GemmLaunchFn launch) {
    GemmCli c;
    gemm_parse_cli(argc, argv, c);
    const size_t asz = (size_t)c.M * c.K, bsz = (size_t)c.K * c.N, csz = (size_t)c.M * c.N;

    std::vector<float> hA(asz), hB(bsz), hC(csz);
    fill_random(hA.data(), asz, c.seed);
    fill_random(hB.data(), bsz, c.seed * 2 + 1);

    float *dA = nullptr, *dB = nullptr, *dC = nullptr;
    CUDA_CHECK(cudaMalloc(&dA, asz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dB, bsz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dC, csz * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), asz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bsz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dC, 0, csz * sizeof(float)));

    for (int i = 0; i < c.warmup; ++i) launch(dA, dB, dC, c.M, c.N, c.K);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < c.repeat; ++i) launch(dA, dB, dC, c.M, c.N, c.K);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaGetLastError());
    ms /= c.repeat;

    CUDA_CHECK(cudaMemcpy(hC.data(), dC, csz * sizeof(float), cudaMemcpyDeviceToHost));
    double sum = 0.0;
    for (size_t i = 0; i < csz; ++i) sum += hC[i];
    const double flops = 2.0 * c.M * c.N * c.K;

    printf("time_ms=%.6f gflops=%.2f checksum=%.6f M=%d N=%d K=%d\n",
           ms, flops / (ms * 1e6), sum / (double)csz, c.M, c.N, c.K);

    if (c.dump) {
        FILE *f = fopen(c.dump, "wb");
        if (!f) { fprintf(stderr, "cannot open %s\n", c.dump); return 1; }
        fwrite(hC.data(), sizeof(float), csz, f);
        fclose(f);
        fprintf(stderr, "dumped C to %s\n", c.dump);
    }

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    return 0;
}
