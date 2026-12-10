| rank | config | TB | warp | stages | swizzle | acc | regs | smem/KiB | mean TFLOPS | min TFLOPS | mean ms |
| ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | c214 | 128x256x32 | 64x64x32 | 4 | 6 | f16 | 156 | 96 | 128.47 | 128.07 | 11.057 |
| 2 | c213 | 128x256x32 | 64x64x32 | 4 | 5 | f16 | 156 | 96 | 128.36 | 127.93 | 11.067 |
| 3 | c215 | 128x256x32 | 64x64x32 | 3 | Identity<4> | f16 | 156 | 72 | 128.11 | 127.62 | 11.088 |
| 4 | c204 | 128x256x32 | 64x64x32 | 4 | Identity<4> | f16 | 156 | 96 | 128.00 | 127.74 | 11.099 |
| 5 | c202 | 128x256x32 | 64x64x32 | 4 | Identity<2> | f16 | 156 | 96 | 126.70 | 126.04 | 11.212 |
| 6 | c219 | 128x256x32 | 64x64x32 | 4 | Identity<4> | f32 | 220 | 96 | 126.47 | 126.35 | 11.232 |
| 7 | c216 | 128x256x32 | 64x32x32 | 3 | Identity<4> | f16 | 100 | 72 | 126.02 | 125.58 | 11.272 |
| 8 | c203 | 128x256x32 | 64x64x32 | 4 | Identity<3> | f16 | 156 | 96 | 125.77 | 125.68 | 11.295 |
| 9 | c218 | 256x128x32 | 64x128x32 | 3 | Identity<4> | f16 | 255 | 72 | 124.18 | 123.01 | 11.441 |
| 10 | c025 | 128x256x32 | 64x64x32 | 4 | Identity<> | f16 | 156 | 96 | 122.01 | 121.84 | 11.643 |
| 11 | c024 | 128x256x32 | 64x64x32 | 3 | Identity<> | f16 | 156 | 72 | 121.88 | 121.35 | 11.656 |
| 12 | c211 | 128x256x32 | 64x64x32 | 3 | Identity<> | f32 | 220 | 72 | 120.42 | 120.04 | 11.797 |
| 13 | c026 | 128x256x32 | 64x32x32 | 3 | Identity<> | f16 | 100 | 72 | 120.35 | 120.14 | 11.804 |
| 14 | c028 | 128x256x32 | 32x64x32 | 3 | Identity<> | f16 | 102 | 72 | 120.01 | 119.58 | 11.837 |
| 15 | c027 | 128x256x32 | 64x32x32 | 4 | Identity<> | f16 | 100 | 96 | 119.93 | 119.67 | 11.845 |
| 16 | c029 | 128x256x32 | 32x64x32 | 4 | Identity<> | f16 | 102 | 96 | 119.72 | 119.46 | 11.866 |
| 17 | c205 | 128x256x32 | 64x64x32 | 4 | Identity<> | f32 | 220 | 96 | 119.70 | 119.03 | 11.868 |
| 18 | c023 | 128x256x32 | 64x64x32 | 2 | Identity<> | f16 | 172 | 48 | 119.16 | 119.07 | 11.922 |
| 19 | c022 | 256x128x32 | 64x128x32 | 3 | Identity<> | f16 | 255 | 72 | 118.68 | 118.51 | 11.970 |
| 20 | c015 | 256x128x32 | 64x64x32 | 2 | Identity<> | f16 | 176 | 48 | 118.31 | 117.83 | 12.008 |
| 21 | c210 | 256x128x32 | 64x64x32 | 2 | Identity<3> | f16 | 176 | 48 | 117.76 | 117.14 | 12.063 |
| 22 | c054 | 256x128x64 | 64x64x64 | 2 | Identity<> | f16 | 202 | 96 | 117.70 | 117.57 | 12.069 |
| 23 | c093 | 192x128x32 | 96x64x32 | 3 | Identity<> | f16 | 214 | 60 | 117.40 | 116.09 | 12.101 |
| 24 | c209 | 128x256x64 | 64x64x64 | 2 | Identity<> | f16 | 202 | 96 | 117.05 | 115.27 | 12.139 |
| 25 | c020 | 256x128x32 | 64x32x32 | 3 | Identity<> | f16 | 106 | 72 | 116.05 | 115.43 | 12.242 |
| 26 | c018 | 256x128x32 | 32x64x32 | 3 | Identity<> | f16 | 108 | 72 | 116.02 | 113.58 | 12.247 |
| 27 | c016 | 256x128x32 | 64x64x32 | 3 | Identity<> | f16 | 158 | 72 | 112.86 | 111.76 | 12.587 |
| 28 | c041 | 64x256x32 | 64x64x32 | 4 | Identity<> | f16 | 154 | 80 | 98.09 | 97.99 | 14.483 |
| 29 | c043 | 64x256x32 | 32x64x32 | 4 | Identity<> | f16 | 104 | 80 | 96.99 | 96.18 | 14.647 |
| 30 | c045 | 64x256x32 | 64x32x32 | 4 | Identity<> | f16 | 96 | 80 | 96.66 | 96.35 | 14.697 |
| 31 | c014 | 128x128x32 | 32x32x32 | 4 | Identity<> | f16 | 65 | 64 | 96.36 | 96.06 | 14.742 |
| 32 | c040 | 64x256x32 | 64x64x32 | 3 | Identity<> | f16 | 154 | 60 | 96.33 | 96.12 | 14.747 |
| 33 | c042 | 64x256x32 | 32x64x32 | 3 | Identity<> | f16 | 104 | 60 | 94.64 | 94.43 | 15.011 |
| 34 | c044 | 64x256x32 | 64x32x32 | 3 | Identity<> | f16 | 96 | 60 | 94.60 | 94.47 | 15.016 |
| 35 | c039 | 64x256x32 | 64x64x32 | 2 | Identity<> | f16 | 188 | 40 | 93.76 | 93.73 | 15.152 |
| 36 | c019 | 256x128x32 | 32x64x32 | 4 | Identity<> | f16 | 108 | 96 | 79.85 | 79.57 | 17.791 |
| 37 | c021 | 256x128x32 | 64x32x32 | 4 | Identity<> | f16 | 106 | 96 | 78.97 | 78.77 | 17.990 |
| 38 | c017 | 256x128x32 | 64x64x32 | 4 | Identity<> | f16 | 158 | 96 | 78.77 | 78.56 | 18.035 |
| 39 | c051 | 128x128x64 | 64x64x32 | 3 | Identity<> | f16 | 162 | 96 | 77.44 | 77.35 | 18.343 |
| 40 | c053 | 128x128x64 | 64x32x64 | 3 | Identity<> | f16 | 112 | 96 | 77.17 | 77.05 | 18.408 |
| 41 | c049 | 128x128x64 | 32x64x64 | 3 | Identity<> | f16 | 114 | 96 | 77.10 | 77.00 | 18.425 |
| 42 | c047 | 128x128x64 | 64x64x64 | 3 | Identity<> | f16 | 168 | 96 | 77.09 | 77.06 | 18.427 |
| 43 | c006 | 128x128x32 | 32x64x32 | 3 | Identity<> | f16 | 108 | 48 | 76.66 | 76.59 | 18.532 |
| 44 | c002 | 128x128x32 | 64x64x32 | 3 | Identity<> | f16 | 162 | 48 | 76.65 | 76.62 | 18.534 |
| 45 | c010 | 128x128x32 | 64x32x32 | 3 | Identity<> | f16 | 106 | 48 | 76.57 | 76.50 | 18.554 |
| 46 | c048 | 128x128x64 | 32x64x64 | 2 | Identity<> | f16 | 150 | 64 | 76.50 | 76.42 | 18.571 |
| 47 | c052 | 128x128x64 | 64x32x64 | 2 | Identity<> | f16 | 146 | 64 | 76.44 | 76.35 | 18.584 |
| 48 | c069 | 64x128x32 | 64x32x32 | 5 | Identity<> | f16 | 110 | 60 | 76.36 | 76.26 | 18.603 |
| 49 | c066 | 64x128x32 | 32x64x32 | 5 | Identity<> | f16 | 122 | 60 | 76.14 | 76.00 | 18.656 |
| 50 | c008 | 128x128x32 | 32x64x32 | 5 | Identity<> | f16 | 110 | 80 | 76.03 | 75.93 | 18.686 |
| 51 | c004 | 128x128x32 | 64x64x32 | 5 | Identity<> | f16 | 162 | 80 | 75.97 | 75.88 | 18.700 |
| 52 | c012 | 128x128x32 | 64x32x32 | 5 | Identity<> | f16 | 108 | 80 | 75.96 | 75.86 | 18.703 |
| 53 | c062 | 64x128x32 | 64x64x32 | 4 | Identity<> | f16 | 168 | 48 | 75.91 | 75.84 | 18.714 |
| 54 | c050 | 128x128x64 | 64x64x32 | 2 | Identity<> | f16 | 184 | 64 | 75.80 | 75.78 | 18.740 |
| 55 | c003 | 128x128x32 | 64x64x32 | 4 | Identity<> | f16 | 162 | 64 | 75.65 | 75.59 | 18.779 |
| 56 | c007 | 128x128x32 | 32x64x32 | 4 | Identity<> | f16 | 108 | 64 | 75.62 | 75.53 | 18.785 |
| 57 | c011 | 128x128x32 | 64x32x32 | 4 | Identity<> | f16 | 106 | 64 | 75.56 | 75.43 | 18.801 |
| 58 | c046 | 128x128x64 | 64x64x64 | 2 | Identity<> | f16 | 222 | 64 | 75.36 | 75.28 | 18.850 |
| 59 | c064 | 64x128x32 | 32x64x32 | 3 | Identity<> | f16 | 116 | 36 | 75.20 | 75.19 | 18.890 |
| 60 | c067 | 64x128x32 | 64x32x32 | 3 | Identity<> | f16 | 112 | 36 | 75.20 | 75.19 | 18.890 |
| 61 | c061 | 64x128x32 | 64x64x32 | 3 | Identity<> | f16 | 168 | 36 | 74.89 | 74.84 | 18.970 |
| 62 | c013 | 128x128x32 | 32x32x32 | 3 | Identity<> | f16 | 70 | 48 | 74.66 | 74.63 | 19.027 |
| 63 | c068 | 64x128x32 | 64x32x32 | 4 | Identity<> | f16 | 110 | 48 | 74.51 | 74.43 | 19.065 |
| 64 | c065 | 64x128x32 | 32x64x32 | 4 | Identity<> | f16 | 124 | 48 | 74.37 | 74.30 | 19.101 |
| 65 | c001 | 128x128x32 | 64x64x32 | 2 | Identity<> | f16 | 184 | 32 | 67.59 | 67.50 | 21.018 |
| 66 | c063 | 64x128x32 | 64x64x32 | 5 | Identity<> | f16 | 168 | 60 | 66.65 | 66.49 | 21.315 |
| 67 | c009 | 128x128x32 | 64x32x32 | 2 | Identity<> | f16 | 118 | 32 | 66.62 | 66.56 | 21.323 |
| 68 | c005 | 128x128x32 | 32x64x32 | 2 | Identity<> | f16 | 120 | 32 | 66.61 | 66.60 | 21.325 |
| 69 | c058 | 256x64x64 | 64x64x64 | 2 | Identity<> | f16 | 242 | 80 | 41.95 | 41.94 | 33.867 |
| 70 | c076 | 128x64x32 | 64x32x32 | 3 | Identity<> | f16 | 114 | 36 | 41.85 | 41.83 | 33.944 |
| 71 | c073 | 128x64x32 | 32x64x32 | 3 | Identity<> | f16 | 120 | 36 | 41.81 | 41.81 | 33.973 |
| 72 | c059 | 256x64x64 | 64x64x32 | 2 | Identity<> | f16 | 194 | 80 | 41.76 | 41.73 | 34.019 |
| 73 | c070 | 128x64x32 | 64x64x32 | 3 | Identity<> | f16 | 168 | 36 | 41.70 | 41.68 | 34.063 |
| 74 | c033 | 256x64x32 | 32x64x32 | 3 | Identity<> | f16 | 110 | 60 | 41.55 | 41.53 | 34.186 |
| 75 | c031 | 256x64x32 | 64x64x32 | 3 | Identity<> | f16 | 166 | 60 | 41.55 | 41.54 | 34.189 |
| 76 | c035 | 256x64x32 | 64x32x32 | 3 | Identity<> | f16 | 96 | 60 | 41.52 | 41.50 | 34.218 |
| 77 | c075 | 128x64x32 | 32x64x32 | 5 | Identity<> | f16 | 124 | 60 | 41.40 | 41.40 | 34.309 |
| 78 | c078 | 128x64x32 | 64x32x32 | 5 | Identity<> | f16 | 112 | 60 | 41.38 | 41.37 | 34.329 |
| 79 | c072 | 128x64x32 | 64x64x32 | 5 | Identity<> | f16 | 168 | 60 | 41.06 | 41.05 | 34.595 |
| 80 | c036 | 256x64x32 | 64x32x32 | 4 | Identity<> | f16 | 108 | 80 | 39.49 | 39.43 | 35.968 |
| 81 | c032 | 256x64x32 | 64x64x32 | 4 | Identity<> | f16 | 166 | 80 | 39.31 | 39.28 | 36.138 |
| 82 | c034 | 256x64x32 | 32x64x32 | 4 | Identity<> | f16 | 112 | 80 | 39.20 | 39.16 | 36.243 |
| 83 | c071 | 128x64x32 | 64x64x32 | 4 | Identity<> | f16 | 168 | 48 | 39.08 | 39.03 | 36.349 |
| 84 | c077 | 128x64x32 | 64x32x32 | 4 | Identity<> | f16 | 114 | 48 | 38.32 | 38.29 | 37.071 |
| 85 | c074 | 128x64x32 | 32x64x32 | 4 | Identity<> | f16 | 124 | 48 | 38.26 | 38.23 | 37.131 |
| 86 | c030 | 256x64x32 | 64x64x32 | 2 | Identity<> | f16 | 194 | 40 | 29.83 | 29.81 | 47.623 |

failed / rejected: 29
- c037 256x64x32 warp 32x32x32 stages 3: COMPILE_FAIL /home/zhangshuyi/cutlass/include/cutlass/transform/pitch_linear_thread_map.h(298): error: static assertion failed with "Number of iterations must be non-zero"
- c038 256x64x32 warp 32x32x32 stages 4: COMPILE_FAIL /home/zhangshuyi/cutlass/include/cutlass/transform/pitch_linear_thread_map.h(298): error: static assertion failed with "Number of iterations must be non-zero"
- c055 256x128x64 warp 64x64x32 stages 2: RUN_FAIL CUDA error: unknown error
- c056 256x128x64 warp 64x64x64 stages 3: RUN_FAIL CUDA error: unknown error
- c057 256x128x64 warp 64x64x64 stages 4: RUN_FAIL CUDA error: unknown error
- c060 256x64x64 warp 64x64x64 stages 3: RUN_FAIL CUDA error: unknown error
- c079 192x128x32 warp 64x64x32 stages 3: VALIDATION_FAIL Mismatch at (8063, 10751): GPU=-0.71582, reference=1.80312
- c080 192x128x32 warp 64x64x32 stages 4: VALIDATION_FAIL Mismatch at (8063, 10751): GPU=-0.71582, reference=1.80312
- c081 192x128x32 warp 32x64x32 stages 3: RUN_FAIL CUDA error: an illegal memory access was encountered
- c082 192x128x32 warp 32x64x32 stages 4: RUN_FAIL CUDA error: an illegal memory access was encountered
- c083 192x128x32 warp 64x32x32 stages 3: RUN_FAIL CUDA error: an illegal memory access was encountered
- c084 192x128x32 warp 64x32x32 stages 4: RUN_FAIL CUDA error: an illegal memory access was encountered
- c085 128x192x32 warp 64x64x32 stages 3: VALIDATION_FAIL Mismatch at (2987, 2466): GPU=0, reference=2.64821
- c086 128x192x32 warp 64x64x32 stages 4: VALIDATION_FAIL Mismatch at (2987, 2466): GPU=0, reference=2.64821
- c087 128x192x32 warp 64x32x32 stages 3: COMPILE_FAIL /home/zhangshuyi/cutlass/include/cutlass/epilogue/threadblock/output_tile_thread_map.h(260): error: static assertion failed with "Accessing too many elements per access"
- c088 128x192x32 warp 64x32x32 stages 4: COMPILE_FAIL /home/zhangshuyi/cutlass/include/cutlass/epilogue/threadblock/output_tile_thread_map.h(260): error: static assertion failed with "Accessing too many elements per access"
- c089 192x192x32 warp 64x64x32 stages 3: RUN_FAIL CUDA error: an illegal memory access was encountered
- c090 192x192x32 warp 64x64x32 stages 4: RUN_FAIL CUDA error: an illegal memory access was encountered
- c091 192x192x32 warp 96x64x32 stages 3: VALIDATION_FAIL Mismatch at (2987, 2466): GPU=0, reference=2.64821
- c092 192x192x32 warp 96x64x32 stages 4: VALIDATION_FAIL Mismatch at (2987, 2466): GPU=0, reference=2.64821
- c094 256x256x32 warp 64x64x32 stages 2: RUN_FAIL CUDA error: unknown error
- c095 256x256x32 warp 64x64x32 stages 3: RUN_FAIL CUDA error: unknown error
- c201 128x256x32 warp 64x64x32 stages 4: COMPILE_FAIL /home/zhangshuyi/cutlass/include/cutlass/gemm/kernel/gemm.h(209): error: no suitable constructor exists to convert from "const int" to "cutlass::gemm::GemmCoord"
- c206 128x256x16 warp 64x64x16 stages 8: COMPILE_FAIL /home/zhangshuyi/cutlass/include/cutlass/gemm/threadblock/mma_base.h(128): error: static assertion failed with "The pipelined structure requires at least two warp-level GEMM operations."
- c207 128x256x16 warp 64x64x16 stages 6: COMPILE_FAIL /home/zhangshuyi/cutlass/include/cutlass/gemm/threadblock/mma_base.h(128): error: static assertion failed with "The pipelined structure requires at least two warp-level GEMM operations."
- c208 192x256x32 warp 64x64x32 stages 3: RUN_FAIL CUDA error: an illegal memory access was encountered
- c212 192x256x32 warp 64x64x32 stages 2: RUN_FAIL CUDA error: unknown error
- c217 192x256x32 warp 64x64x32 stages 3: RUN_FAIL CUDA error: an illegal memory access was encountered
- c220 128x256x32 warp 64x64x32 stages 4: COMPILE_FAIL FP16_GEMM_TensorCore.cu:63:2: error: #error "CFG_SWIZZLE must be in [0,6]"
