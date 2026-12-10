// CONV2D baseline: one thread per output element, direct gather from global
// memory over C*R*S, with boundary checks.  No input/weight reuse in smem.
#include "../harness.hpp"

__global__ void conv2d_naive(const float *__restrict__ X,
                             const float *__restrict__ Wt,
                             float *__restrict__ Y,
                             int N, int C, int H, int W, int K,
                             int R, int S, int stride, int pad,
                             int Hout, int Wout) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)N * K * Hout * Wout;
    if (idx >= total) return;
    int ow = (int)(idx % Wout);
    long long t = idx / Wout;
    int oh = (int)(t % Hout);
    t /= Hout;
    int k = (int)(t % K);
    int n = (int)(t / K);

    float acc = 0.0f;
    for (int c = 0; c < C; ++c) {
        const float *xp = X + ((long long)(n * C + c) * H) * W;
        const float *wp = Wt + ((long long)(k * C + c) * R) * S;
        for (int r = 0; r < R; ++r) {
            int ih = oh * stride - pad + r;
            if (ih < 0 || ih >= H) continue;
            for (int s = 0; s < S; ++s) {
                int iw = ow * stride - pad + s;
                if (iw < 0 || iw >= W) continue;
                acc += xp[ih * W + iw] * wp[r * S + s];
            }
        }
    }
    Y[idx] = acc;
}

static void conv_launch(const float *X, const float *Wt, float *Y,
                        int N, int C, int H, int W, int K, int R, int S,
                        int stride, int pad) {
    const int Hout = (H + 2 * pad - R) / stride + 1;
    const int Wout = (W + 2 * pad - S) / stride + 1;
    long long total = (long long)N * K * Hout * Wout;
    int block = 256;
    int grid = (int)((total + block - 1) / block);
    conv2d_naive<<<grid, block>>>(X, Wt, Y, N, C, H, W, K, R, S,
                                  stride, pad, Hout, Wout);
}

int main(int argc, char **argv) { return conv_driver(argc, argv, conv_launch); }
