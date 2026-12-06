# FP16_GEMM_TensorCore

Row-major `C[M,N] = A[M,K] * B[K,N]` 的 FP16 GEMM：输入、累加器、输出均为 FP16。
从 WMMA 基线出发，逐版加入大 tile、`cp.async` 多级流水、L2 友好的 CTA 排布、
XOR shared-memory swizzle、寄存器常驻 B fragment 等优化，最后与 cuBLAS、CUTLASS 对照。

## 快速开始

```bash
# 编译并运行某个版本：./run_gemm.sh <目录> [M N K warmup iters]
./run_gemm.sh v8 8064 10752 8192 5 30
```

也可以通过 `NVCC=/path/to/nvcc`、`CUDA_ARCH=sm_86` 指定编译器和目标架构。
各版本目录内的 `FP16_GEMM_TensorCore_run.sh` 是同样做法的就地编译运行脚本。

## 版本与优化路径

| 目录 | 关键改动 | 记录的性能 |
| --- | --- | --- |
| [`v1/`](./v1/) | WMMA 基线：`32x32` CTA、4 warp、`16x16x16` WMMA、K panel 走 shared memory | 后续版本的对照基线 |
| [`v2/`](./v2/) | `64x64` CTA、8 warp、双缓冲 `K=16` stage、`cp.async` 预取 | 21.570 TFLOPS（`2304x2688x2048`） |
| [`v3/`](./v3/) | `128x128` CTA、4 级环形 `cp.async` 流水、shared memory skew 去 bank 冲突 | 78.399 TFLOPS（`8192x10752x8192`） |
| [`v4/`](./v4/) | N 方向扩到 `128x192`，每 warp 6 个 N fragment，49 KiB 动态 shared memory | 相对 `128x128` 提升约 11.6% |
| [`v5/`](./v5/) | `GROUP_M=4` CTA raster，提升 L2 复用（DRAM 读取 11.19 GB → 7.48 GB） | 相对 N-fastest 约 +7.2% |
| [`v6/`](./v6/) | XOR swizzle 取代 padding，显式 `ldmatrix` / `mma.m16n8k16`，shared memory 49 KiB → 40 KiB | 106.311 TFLOPS |
| [`v7/`](./v7/) | 4 warp、每 warp `64x96`、B fragment 常驻寄存器、`GROUP_M=6` | 112.376 TFLOPS（`8064x10752x8192`） |
| [`v8/`](./v8/) | `192x192` CTA、每 warp `96x96`、48 KiB shared memory、255 registers/thread | 118.14 TFLOPS，较 v7 +5.3% |
| [`cublas/`](./cublas/) | `cublasGemmEx` 对照实现 | 124.019 TFLOPS |
| [`cutlass/`](./cutlass/) | CUTLASS 2.x device GEMM 对照实现（`256x128x32` threadblock tile） | 109.114 TFLOPS |

各目录的 README 给出了该版本的尺寸约束、资源占用（寄存器 / shared memory /
occupancy）和完整的实测数据；`*_RESULT.md`、`result.log`、`ncu.log` 保留了对应的
实验记录与 NCU 分析。

## 说明

- 尺寸约束从 v3 起收紧（如 v3 要求 `M % 128 == 0`、`N % 128 == 0`、`K % 64 == 0`），
  各版本 README 中有明确说明；v1、v2 支持任意正整数尺寸，边界 tile 走补零与条件写回。
- 仓库不包含编译产物（`FP16_GEMM_TensorCore_test`、`*_profile_once`）和
  Nsight Compute 原始报告（`*.ncu-rep`），运行脚本会重新编译；`mlsys_profile/`
  中的 `.svg` 时间线、`.csv` 采样和摘要 `.txt` 仍然保留。
