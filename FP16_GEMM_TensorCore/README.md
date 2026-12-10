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
| [`v9/`](./v9/) | 把几何/流水/CTA 光栅全部宏参数化后重扫：仍取 `192x192` CTA、`96x96`/warp、K=16、4 级流水，但换成 6×6 双向分组光栅 + `launch_bounds(128,2)` | 122.70 TFLOPS（受控对比 mean，单轮最高 123.34），较 v8 +1.44% |
| [`cublas/`](./cublas/) | `cublasGemmEx` 对照实现 | 124.019 TFLOPS（受控对比 126.81） |
| [`cutlass/`](./cutlass/) | CUTLASS 2.x device GEMM 默认配置对照（`256x128x32`、3 stages、`Identity<>`） | 109.114 TFLOPS（受控对比 109.99） |
| [`cutlass_scan/`](./cutlass_scan/) | CUTLASS 2.x device GEMM 的 tile / warp / stage / swizzle / 累加类型参数扫描（115 个配置），选出最优配置 | **127.88 TFLOPS**（`128x256x32`、4 stages、`Identity<5>`、FP16 累加） |
| [`bench_compare/`](./bench_compare/) | 同一进程、交替 3 轮的受控横向对比（自研 / CUTLASS / cuBLAS） | 见下表 |

各目录的 README 给出了该版本的尺寸约束、资源占用（寄存器 / shared memory /
occupancy）和完整的实测数据；`*_RESULT.md`、`result.log`、`ncu.log` 保留了对应的
实验记录与 NCU 分析。

## 与 CUTLASS / cuBLAS 的受控对比

`bench_compare/` 在同一进程、同一块 GPU、同一份输入数据上让 7 个实现
**交替跑 3 轮**（每轮 warmup 5 + iters 20，偶数轮倒序执行），每个实现每轮都做
128 点 FP32 参考校验，全部 PASS。主形状 `8064 x 10752 x 8192`：

| 实现 | 几何 | mean TFLOPS | 相对最优 |
| --- | --- | ---: | ---: |
| CUTLASS 最优（`cutlass_scan/` c213） | `128x256x32`、4 stages、`Identity<5>` | **127.88** | 100.0% |
| cuBLAS | `cublasGemmEx` + `CUBLAS_COMPUTE_16F` | 126.81 | 99.2% |
| **v9（自研最优）** | `192x192x16`、`96x96`/warp、4 stages、6×6 光栅 | **122.70** | 96.0% |
| v8 | `192x192x16`、`96x96`/warp、4 stages、`GROUP_M=6` | 120.96 | 94.6% |
| v6 | `128x192x16` | 110.14 | 86.1% |
| CUTLASS 默认（`cutlass/`） | `256x128x32`、3 stages、`Identity<>` | 109.99 | 86.0% |
| v9wide | `128x256x16`、`64x64`/warp | 100.09 | 78.3% |

课程形状 `20480 x 2048 x 8192`（同一进程内紧接着测）：

| 实现 | mean TFLOPS | 相对最优 | 支持性 |
| --- | ---: | ---: | --- |
| CUTLASS 最优 | **127.67** | 100.0% | ✅ |
| cuBLAS | 126.74 | 99.3% | ✅ |
| v9wide（128×256） | 98.53 | 77.2% | ✅ |
| CUTLASS 默认 | 84.01 | 65.8% | ✅ |
| v8 / v9 / v6 | — | — | ❌ 需要 `N % 192 == 0`，`2048 = 192x10 + 128` |

**CUTLASS 最优配置与默认配置的差异**：最优是 `128x256x32` threadblock、
`64x64x32` warp、4 stages（96 KiB）、`GemmIdentityThreadblockSwizzle<5>`
（本问题上等效 `log_tile=2`，即 4×4 分组光栅）；默认是 `256x128x32`、
3 stages（72 KiB）、`Identity<>`（`log_tile=0`）。两者相差 **+16.3%**，
主要来自三处：更宽的 256 tile（per-CTA 算术强度 64 → 85 flops/byte）、
分组光栅带来的 L2 复用（+5.3%）、以及 4 级流水。详细的 115 个配置数据、
失败原因（192 系列 tile 在 CUTLASS 2.x 上会算错、K<32 无法实例化等）
见 [`cutlass_scan/scan_results.md`](./cutlass_scan/scan_results.md)。

自研与最优 CUTLASS 的 4% 差距已用 ncu 定位：CUTLASS 的 Tensor Core 管线
利用率 96.4%（另一次测量 98.0%），v9 为 93.5%，v8 为 91.9%；
「TFLOPS ÷ 利用率」在四者上都是约 132 TFLOPS（当前 SM 时钟下的硬件上限），
也就是 v9 的差距全部是 Tensor Core 空转，主要来自 `__syncthreads()` barrier
stall（8.9% vs 0.7%）；而 48 KiB shared memory 已经是 2 CTA/SM 的上限，
无法再加流水级数。详见 [`bench_compare/comparison.md`](./bench_compare/comparison.md)，
原始 ncu 日志见 `bench_compare/logs/ncu_*.log`。

## 说明

- 尺寸约束从 v3 起收紧（如 v3 要求 `M % 128 == 0`、`N % 128 == 0`、`K % 64 == 0`），
  各版本 README 中有明确说明；v1、v2 支持任意正整数尺寸，边界 tile 走补零与条件写回。
- 本次新增的测量数据（`v9/`、`cutlass_scan/`、`bench_compare/`）全部保留原始
  日志；历史版本（v1–v8、`cublas/`、`cutlass/`）的源码与结果未做任何改动。
- 历史记录与本次受控对比存在 1–3% 的整体偏移（A6000 不锁频，SM clock 在
  1.9–2.1 GHz 之间浮动，且历史数据是分批独立测得）；跨实现的相对差距在两套
  数据中一致，例如 v8 都是最优 CUTLASS 的 94–95%。
- 仓库不包含编译产物（`FP16_GEMM_TensorCore_test`、`*_profile_once`）和
  Nsight Compute 原始报告（`*.ncu-rep`），运行脚本会重新编译；`mlsys_profile/`
  中的 `.svg` 时间线、`.csv` 采样和摘要 `.txt` 仍然保留。
