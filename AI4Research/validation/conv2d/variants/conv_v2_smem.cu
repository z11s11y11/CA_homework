// CONV2D stage 2: shared-memory input tile + shared weights (catalog #1,#2).
// Block = one (n,k) output plane, 16x16 output pixels, 256 threads, C in
// chunks of 16.  Requires R*S == 9 and H,W divisible by 16 (validation shape).
#include "../harness.hpp"

#define TH 16
#define TW 16
#define CB 16
#define HALO 18
#define PADW 20   // padded row length to reduce shared bank conflicts

__global__ void conv_v2_smem(const float *__restrict__ X,
                             const float *__restrict__ Wt,
                             float *__restrict__ Y,
                             int N, int C, int H, int W, int K,
                             int R, int S, int stride, int pad,
                             int Hout, int Wout) {
    __shared__ float Xs[CB][HALO][PADW];
    __shared__ float Ws[CB][9];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int tid = ty * TW + tx;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int n = blockIdx.z / K, k = blockIdx.z % K;
    const int oh0 = by * TH, ow0 = bx * TW;

    float acc = 0.0f;
    for (int c0 = 0; c0 < C; c0 += CB) {
        for (int idx = tid; idx < CB * HALO * HALO; idx += TH * TW) {
            int cb = idx / (HALO * HALO);
            int rem = idx % (HALO * HALO);
            int y = rem / HALO, x = rem % HALO;
            int ih = oh0 + y - pad, iw = ow0 + x - pad;
            float v = 0.0f;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                v = X[((long long)((n * C + c0 + cb) * H + ih)) * W + iw];
            Xs[cb][y][x] = v;
        }
        for (int idx = tid; idx < CB * 9; idx += TH * TW) {
            int cb = idx / 9, q = idx % 9;
            Ws[cb][q] = Wt[((long long)((k * C + c0 + cb) * R)) * S + q];
        }
        __syncthreads();

        for (int cb = 0; cb < CB; ++cb) {
            const float *xs = &Xs[cb][ty][tx];
            const float *ws = Ws[cb];
            float x00 = xs[0], x01 = xs[1], x02 = xs[2];
            float x10 = xs[PADW], x11 = xs[PADW + 1], x12 = xs[PADW + 2];
            float x20 = xs[2 * PADW], x21 = xs[2 * PADW + 1], x22 = xs[2 * PADW + 2];
            acc += x00 * ws[0] + x01 * ws[1] + x02 * ws[2]
                 + x10 * ws[3] + x11 * ws[4] + x12 * ws[5]
                 + x20 * ws[6] + x21 * ws[7] + x22 * ws[8];
        }
        __syncthreads();
    }
    Y[((long long)((n * K + k) * Hout + oh0 + ty)) * Wout + ow0 + tx] = acc;
}

static void conv_launch(const float *X, const float *Wt, float *Y,
                        int N, int C, int H, int W, int K, int R, int S,
                        int stride, int pad) {
    if (R * S != 9 || H % TH || W % TW || C % CB) {
        fprintf(stderr, "conv_v2: requires R*S==9, H%%16==0, W%%16==0, C%%16==0\n");
        exit(3);
    }
    const int Hout = (H + 2 * pad - R) / stride + 1;
    const int Wout = (W + 2 * pad - S) / stride + 1;
    dim3 block(TW, TH);
    dim3 grid(Wout / TW, Hout / TH, N * K);
    conv_v2_smem<<<grid, block>>>(X, Wt, Y, N, C, H, W, K, R, S,
                                  stride, pad, Hout, Wout);
}

int main(int argc, char **argv) { return conv_driver(argc, argv, conv_launch); }
