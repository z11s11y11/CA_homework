// CPU reference for CONV2D (NCHW, FP32 in, FP64 accumulate, FP32 out).
// Same deterministic RNG as the CUDA variants.
// Build: g++ -O3 -march=native -fopenmp -std=c++17 conv_ref.cpp -o build/conv_ref
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <omp.h>
#include "../../common/rng.hpp"

int main(int argc, char **argv) {
    int N = 8, C = 64, H = 64, W = 64, K = 64, R = 3, S = 3, stride = 1, pad = 1;
    const char *out = "build/Y_ref.bin";
    unsigned long long seed = 12345;
    int pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--out")) out = argv[++i];
        else if (!strcmp(argv[i], "--seed")) seed = strtoull(argv[++i], nullptr, 10);
        else {
            int v = atoi(argv[i]);
            switch (pos) {
                case 0: N = v; break; case 1: C = v; break;
                case 2: H = v; break; case 3: W = v; break;
                case 4: K = v; break; case 5: R = v; break;
                case 6: S = v; break; case 7: stride = v; break;
                case 8: pad = v; break;
            }
            ++pos;
        }
    }
    const int Hout = (H + 2 * pad - R) / stride + 1;
    const int Wout = (W + 2 * pad - S) / stride + 1;
    const size_t xsz = (size_t)N * C * H * W;
    const size_t wsz = (size_t)K * C * R * S;
    const size_t ysz = (size_t)N * K * Hout * Wout;

    std::vector<float> X(xsz), Wt(wsz), Y(ysz);
    fill_random(X.data(), xsz, seed);
    fill_random(Wt.data(), wsz, seed * 2 + 1);

    double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
    for (long long o = 0; o < (long long)ysz; ++o) {
        int ow = (int)(o % Wout);
        long long t = o / Wout;
        int oh = (int)(t % Hout);
        t /= Hout;
        int k = (int)(t % K);
        int n = (int)(t / K);
        double acc = 0.0;
        for (int c = 0; c < C; ++c) {
            const float *xp = &X[((size_t)(n * C + c) * H) * W];
            const float *wp = &Wt[((size_t)(k * C + c) * R) * S];
            for (int r = 0; r < R; ++r) {
                int ih = oh * stride - pad + r;
                if (ih < 0 || ih >= H) continue;
                for (int s = 0; s < S; ++s) {
                    int iw = ow * stride - pad + s;
                    if (iw < 0 || iw >= W) continue;
                    acc += (double)xp[ih * W + iw] * (double)wp[r * S + s];
                }
            }
        }
        Y[o] = (float)acc;
    }
    double t1 = omp_get_wtime();

    double sum = 0.0;
    for (size_t i = 0; i < ysz; ++i) sum += Y[i];
    FILE *f = fopen(out, "wb");
    if (!f) { fprintf(stderr, "cannot open %s\n", out); return 1; }
    fwrite(Y.data(), sizeof(float), ysz, f);
    fclose(f);
    double flops = 2.0 * N * K * Hout * Wout * C * R * S;
    printf("ref_time_s=%.4f ref_gflops=%.2f checksum=%.6f out=%s elements=%zu\n",
           t1 - t0, flops / ((t1 - t0) * 1e9), sum / (double)ysz, out, ysz);
    return 0;
}
