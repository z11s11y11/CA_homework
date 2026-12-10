## Skill v1.0.0 validation (A6000, CUDA 12.8)

### Benchmarks

#### `gemm (baseline: baseline_naive)`

| variant | time (ms) | GFLOPS | GB/s | speedup vs baseline_naive | CV% |
|---|---:|---:|---:|---:|---:|
| baseline_naive | 63.4235 | 2167.0 | 3.2 | 1.00x | 0.4 |
| v2_smem | 46.8272 | 2935.0 | 4.3 | 1.35x | 0.2 |
| v3_reg4x4 | 9.6272 | 14276.1 | 20.9 | 6.59x | 0.0 |
| v4_128x128_8x8 | 9.4265 | 14580.1 | 21.4 | 6.73x | 0.3 |
| v5_cpasync | 7.8945 | 17409.5 | 25.5 | 8.03x | 0.1 |

#### `conv2d (baseline: baseline_naive)`

| variant | time (ms) | GFLOPS | GB/s | speedup vs baseline_naive | CV% |
|---|---:|---:|---:|---:|---:|
| baseline_naive | 1.5507 | 1558.0 | 10.9 | 1.00x | 0.8 |
| v2_smem | 0.9449 | 2556.7 | 17.9 | 1.64x | 0.7 |
| v3_reg4x4 | 0.1761 | 13721.6 | 96.1 | 8.81x | 0.0 |
| v4_reg2ch | 0.1970 | 12261.2 | 85.9 | 7.87x | 0.1 |
| v5_vec | 0.1704 | 14181.0 | 99.3 | 9.10x | 0.1 |

### Roofline analysis

#### gemm_4096

| metric | value |
|---|---:|
| arithmetic intensity | 682.67 FLOP/Byte |
| machine balance (ridge) | 50.39 FLOP/Byte |
| bottleneck | **compute-bound** |
| roofline time | 3.5514 ms |
| ceiling | 38700.0 GFLOPS |
| measured | 7.8945 ms -> 17409.5 GFLOPS, 25.5 GB/s |
| efficiency | 45.0% of roofline, 45.0% of peak FLOPs |

#### conv2d_n8c64h64w64k64r3s3

| metric | value |
|---|---:|
| arithmetic intensity | 142.75 FLOP/Byte |
| machine balance (ridge) | 50.39 FLOP/Byte |
| bottleneck | **compute-bound** |
| roofline time | 0.0624 ms |
| ceiling | 38700.0 GFLOPS |
| measured | 0.1704 ms -> 14181.0 GFLOPS, 99.3 GB/s |
| efficiency | 36.6% of roofline, 36.6% of peak FLOPs |

### Correctness vs reference

| case | elements | max abs | max rel | rmse | result |
|---|---:|---:|---:|---:|---|
| gemm_v5_cpasync | 16777216 | 3.738e-04 | 1.676e+01 | 2.445e-05 | PASS |
| conv2d_v5_vec | 2097152 | 3.624e-05 | 1.464e-01 | 3.387e-06 | PASS |

