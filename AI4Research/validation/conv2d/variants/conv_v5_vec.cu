// CONV2D stage 5: stage-3 register tiling + vectorized shared-memory reads.
// The 6x6 input patch is fetched as float4+float2 per row (catalog #4),
// cutting shared-load instructions by 3x while keeping the same math.
#include "../harness.hpp"

#define TH 16
#define TW 16
#define CB 16
#define HALO 18
#define PADW 20

__global__ void __launch_bounds__(256)
conv_v5_vec(const float *__restrict__ X, const float *__restrict__ Wt,
            float *__restrict__ Y,
            int N, int C, int H, int W, int K,
            int R, int S, int stride, int pad, int Hout, int Wout) {
    __shared__ __align__(16) float Xs[CB][HALO][PADW];
    __shared__ float Ws[16][CB][9];

    const int tid = threadIdx.x + threadIdx.y * TW;   // 0..255
    const int sg = tid & 15;                          // 16 spatial groups
    const int kk = tid >> 4;                          // output channel in block
    const int sgy = sg >> 2, sgx = sg & 3;
    const int bx = blockIdx.x, by = blockIdx.y;
    const int n = blockIdx.z >> 2, kg = blockIdx.z & 3;
    const int k0 = kg * 16;
    const int oh0 = by * TH + sgy * 4;
    const int ow0 = bx * TW + sgx * 4;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int c0 = 0; c0 < C; c0 += CB) {
        for (int idx = tid; idx < CB * HALO * HALO; idx += 256) {
            int cb = idx / (HALO * HALO);
            int rem = idx % (HALO * HALO);
            int y = rem / HALO, x = rem % HALO;
            int ih = by * TH + y - pad, iw = bx * TW + x - pad;
            float v = 0.0f;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                v = X[((long long)((n * C + c0 + cb) * H + ih)) * W + iw];
            Xs[cb][y][x] = v;
        }
        for (int idx = tid; idx < 16 * CB * 9; idx += 256) {
            int kk2 = idx / (CB * 9);
            int rem = idx % (CB * 9);
            int cb = rem / 9, q = rem % 9;
            Ws[kk2][cb][q] = Wt[((long long)((k0 + kk2) * C + c0 + cb) * 9 + q)];
        }
        __syncthreads();

        for (int cb = 0; cb < CB; ++cb) {
            float xin[6][6];
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const float *row = &Xs[cb][sgy * 4 + i][sgx * 4];
                float4 lo = *reinterpret_cast<const float4 *>(row);
                float2 hi = *reinterpret_cast<const float2 *>(row + 4);
                xin[i][0] = lo.x; xin[i][1] = lo.y;
                xin[i][2] = lo.z; xin[i][3] = lo.w;
                xin[i][4] = hi.x; xin[i][5] = hi.y;
            }

            const float *wp = Ws[kk][cb];
#pragma unroll
            for (int r = 0; r < 3; ++r)
#pragma unroll
                for (int s = 0; s < 3; ++s) {
                    float w = wp[r * 3 + s];
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            acc[i][j] += xin[i + r][j + s] * w;
                }
        }
        __syncthreads();
    }

    const int k = k0 + kk;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            Y[((long long)((n * K + k) * Hout + oh0 + i)) * Wout + ow0 + j] = acc[i][j];
}

static void conv_launch(const float *X, const float *Wt, float *Y,
                        int N, int C, int H, int W, int K, int R, int S,
                        int stride, int pad) {
    if (R * S != 9 || H % TH || W % TW || C % CB || K % 16) {
        fprintf(stderr, "conv_v5: requires R*S==9, H%%16==0, W%%16==0, C%%16==0, K%%16==0\n");
        exit(3);
    }
    const int Hout = (H + 2 * pad - R) / stride + 1;
    const int Wout = (W + 2 * pad - S) / stride + 1;
    dim3 block(TW, TH);
    dim3 grid(Wout / TW, Hout / TH, N * (K / 16));
    conv_v5_vec<<<grid, block>>>(X, Wt, Y, N, C, H, W, K, R, S,
                                 stride, pad, Hout, Wout);
}

int main(int argc, char **argv) { return conv_driver(argc, argv, conv_launch); }
