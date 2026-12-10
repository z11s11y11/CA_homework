// CONV2D stage 4: wider register tile, 2 output channels x 4x4 pixels per
// thread (32 accumulators) so each 6x6 input patch feeds 288 FMAs; weights are
// staged in shared memory (catalog #3 + more ILP).  128 threads/block, block
// still covers 16x16 pixels x 16 channels.
#include "../harness.hpp"

#define TH 16
#define TW 16
#define CB 16
#define HALO 18
#define PADW 20

__global__ void __launch_bounds__(128)
conv_v4_reg2(const float *__restrict__ X, const float *__restrict__ Wt,
             float *__restrict__ Y,
             int N, int C, int H, int W, int K,
             int R, int S, int stride, int pad, int Hout, int Wout) {
    __shared__ float Xs[CB][HALO][PADW];
    __shared__ float Ws[16][CB][9];

    const int sg = threadIdx.x;        // 16 spatial groups
    const int cg = threadIdx.y;        // 8 channel groups x 2 channels
    const int kk = cg * 2;
    const int tid = sg + cg * 16;      // 0..127
    const int sgy = sg >> 2, sgx = sg & 3;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int n = blockIdx.z >> 2, kg = blockIdx.z & 3;
    const int k0 = kg * 16;
    const int oh0 = by * TH + sgy * 4;
    const int ow0 = bx * TW + sgx * 4;

    float acc[2][4][4];
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[c][i][j] = 0.0f;

    for (int c0 = 0; c0 < C; c0 += CB) {
        for (int idx = tid; idx < CB * HALO * HALO; idx += 128) {
            int cb = idx / (HALO * HALO);
            int rem = idx % (HALO * HALO);
            int y = rem / HALO, x = rem % HALO;
            int ih = by * TH + y - pad, iw = bx * TW + x - pad;
            float v = 0.0f;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                v = X[((long long)((n * C + c0 + cb) * H + ih)) * W + iw];
            Xs[cb][y][x] = v;
        }
        for (int idx = tid; idx < 16 * CB * 9; idx += 128) {
            int kk2 = idx / (CB * 9);
            int rem = idx % (CB * 9);
            int cb = rem / 9, q = rem % 9;
            Ws[kk2][cb][q] = Wt[((long long)((k0 + kk2) * C + c0 + cb) * 9 + q)];
        }
        __syncthreads();

        for (int cb = 0; cb < CB; ++cb) {
            float xin[6][6];
#pragma unroll
            for (int i = 0; i < 6; ++i)
#pragma unroll
                for (int j = 0; j < 6; ++j)
                    xin[i][j] = Xs[cb][sgy * 4 + i][sgx * 4 + j];

            const float *wp0 = Ws[kk][cb];
            const float *wp1 = Ws[kk + 1][cb];
#pragma unroll
            for (int r = 0; r < 3; ++r)
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    float w0 = wp0[r * 3 + s];
                    float w1 = wp1[r * 3 + s];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float xv = xin[i + r][j + s];
                            acc[0][i][j] += xv * w0;
                            acc[1][i][j] += xv * w1;
                        }
                }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < 2; ++c) {
        int k = k0 + kk + c;
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j)
                Y[((long long)((n * K + k) * Hout + oh0 + i)) * Wout + ow0 + j] =
                    acc[c][i][j];
    }
}

static void conv_launch(const float *X, const float *Wt, float *Y,
                        int N, int C, int H, int W, int K, int R, int S,
                        int stride, int pad) {
    if (R * S != 9 || H % TH || W % TW || C % CB || K % 16) {
        fprintf(stderr, "conv_v4: requires R*S==9, H%%16==0, W%%16==0, C%%16==0, K%%16==0\n");
        exit(3);
    }
    const int Hout = (H + 2 * pad - R) / stride + 1;
    const int Wout = (W + 2 * pad - S) / stride + 1;
    dim3 block(16, 8);
    dim3 grid(Wout / TW, Hout / TH, N * (K / 16));
    conv_v4_reg2<<<grid, block>>>(X, Wt, Y, N, C, H, W, K, R, S,
                                  stride, pad, Hout, Wout);
}

int main(int argc, char **argv) { return conv_driver(argc, argv, conv_launch); }
