#pragma once
// Shared host harness for every CONV2D variant (NCHW, FP32, arbitrary R/S,
// stride/pad).  Each kernel file only defines its kernel + conv_launch().
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <vector>
#include "../common/rng.hpp"

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, \
            cudaGetErrorString(e_)); exit(1); } } while (0)

struct ConvCli {
    int N = 8, C = 64, H = 64, W = 64, K = 64, R = 3, S = 3;
    int stride = 1, pad = 1;
    int repeat = 50, warmup = 10;
    const char *dump = nullptr;
    unsigned long long seed = 12345;
};

inline void conv_parse_cli(int argc, char **argv, ConvCli &c) {
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--repeat")) c.repeat = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warmup")) c.warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--dump")) c.dump = argv[++i];
        else if (!strcmp(argv[i], "--seed")) c.seed = strtoull(argv[++i], nullptr, 10);
        else if (argv[i][0] == '-') { fprintf(stderr, "unknown flag %s\n", argv[i]); exit(2); }
        else {
            int v = atoi(argv[i]);
            switch (pos) {
                case 0: c.N = v; break; case 1: c.C = v; break;
                case 2: c.H = v; break; case 3: c.W = v; break;
                case 4: c.K = v; break; case 5: c.R = v; break;
                case 6: c.S = v; break; case 7: c.stride = v; break;
                case 8: c.pad = v; break;
            }
            ++pos;
        }
    }
    if (c.repeat < 1) c.repeat = 1;
}

typedef void (*ConvLaunchFn)(const float *, const float *, float *, int, int, int,
                             int, int, int, int, int, int);

inline int conv_driver(int argc, char **argv, ConvLaunchFn launch) {
    ConvCli c;
    conv_parse_cli(argc, argv, c);
    const int Hout = (c.H + 2 * c.pad - c.R) / c.stride + 1;
    const int Wout = (c.W + 2 * c.pad - c.S) / c.stride + 1;
    const size_t xsz = (size_t)c.N * c.C * c.H * c.W;
    const size_t wsz = (size_t)c.K * c.C * c.R * c.S;
    const size_t ysz = (size_t)c.N * c.K * Hout * Wout;

    std::vector<float> hX(xsz), hW(wsz), hY(ysz);
    fill_random(hX.data(), xsz, c.seed);
    fill_random(hW.data(), wsz, c.seed * 2 + 1);

    float *dX = nullptr, *dW = nullptr, *dY = nullptr;
    CUDA_CHECK(cudaMalloc(&dX, xsz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dW, wsz * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dY, ysz * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dX, hX.data(), xsz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dW, hW.data(), wsz * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dY, 0, ysz * sizeof(float)));

    for (int i = 0; i < c.warmup; ++i)
        launch(dX, dW, dY, c.N, c.C, c.H, c.W, c.K, c.R, c.S, c.stride, c.pad);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < c.repeat; ++i)
        launch(dX, dW, dY, c.N, c.C, c.H, c.W, c.K, c.R, c.S, c.stride, c.pad);
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaGetLastError());
    ms /= c.repeat;

    CUDA_CHECK(cudaMemcpy(hY.data(), dY, ysz * sizeof(float), cudaMemcpyDeviceToHost));
    double sum = 0.0;
    for (size_t i = 0; i < ysz; ++i) sum += hY[i];
    const double flops = 2.0 * c.N * c.K * Hout * Wout * c.C * c.R * c.S;

    printf("time_ms=%.6f gflops=%.2f checksum=%.6f N=%d C=%d H=%d W=%d K=%d R=%d S=%d "
           "stride=%d pad=%d Hout=%d Wout=%d\n",
           ms, flops / (ms * 1e6), sum / (double)ysz, c.N, c.C, c.H, c.W, c.K,
           c.R, c.S, c.stride, c.pad, Hout, Wout);

    if (c.dump) {
        FILE *f = fopen(c.dump, "wb");
        if (!f) { fprintf(stderr, "cannot open %s\n", c.dump); return 1; }
        fwrite(hY.data(), sizeof(float), ysz, f);
        fclose(f);
        fprintf(stderr, "dumped Y to %s\n", c.dump);
    }

    CUDA_CHECK(cudaFree(dX));
    CUDA_CHECK(cudaFree(dW));
    CUDA_CHECK(cudaFree(dY));
    return 0;
}
