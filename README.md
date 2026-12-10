# CA_homework

《高等计算机系统结构》2026 课程实验与大作业。

**实验报告：[`实验报告.md`](./实验报告.md)**（GEM5 / CUDA / AI for Research 三部分，含全部实测数据）。

## 服务器上的位置

本仓库在服务器上的路径为 **`/data/data_zsy/CA_homework`**（原 `/home/zhangshuyi/CA_homework` 已迁移），
目录及全部文件已对其他用户开放读写（`chmod -R a+rwX`，并设置了目录的默认 ACL，新建文件同样可读写）。

> 其他用户在该目录执行 git 命令时，若报 `detected dubious ownership`，执行一次即可：
> `git config --global --add safe.directory /data/data_zsy/CA_homework`

复现命令中的绝对路径已按新位置更新；历史运行日志（gem5 的 `config.ini`、ncu 原始输出等）
保留当时的原始路径，未做改写。

## 目录

| 目录 / 文件 | 内容 |
| --- | --- |
| [`实验报告.md`](./实验报告.md) | 课程实验报告（Markdown），含三部分的结果、分析与复现命令 |
| [`gem5_lab/`](./gem5_lab/) | **GEM5 Part**：x86 SE 模式下的 GEMM（128×128×80, FP32）Baseline + 软件优化 + 缓存优化 |
| [`cuda_lab/`](./cuda_lab/) | **CUDA Part**：GEMM（20480×2048×8192, FP32）Baseline + 三种调优 + CPU 对比 + NCU 分析 |
| [`AI4Research/`](./AI4Research/) | **AI for Research Part**：通用 GPU 算子优化 Skill + GEMM/CONV2D 双算子验证 |
| [`FP16_GEMM_TensorCore/`](./FP16_GEMM_TensorCore/) | **Tensor Core 选做**：FP16 GEMM 自研 v1–v9，含 CUTLASS 115 个配置的 tile 扫描、与 cuBLAS/CUTLASS 的受控对比 |
| [`gem-5/`](./gem-5/) | gem5 模拟器源码，含环境配置、Hello World 验证与运行说明（见 [`gem-5/README.md`](./gem-5/README.md)） |
| [`docs/`](./docs/) | 课程实验指导与实验要求的 Markdown 版（便于检索、复制代码） |

## 三部分速览

### GEM5 Part（[`gem5_lab/`](./gem5_lab/)）

gem5 25.1.0.1，x86 SE 模式，2 GHz TimingSimpleCPU，`M=N=128, K=80`，FP32。
42 次有效模拟，全部与原生运行 checksum 逐位一致。

| 优化 | 结果 | 相对 Baseline |
| --- | --- | --- |
| Baseline（i-j-k，L1 32K/L2 512K/L3 4M） | 16.88 ms，IPC 0.29，L1D 命中 49.06% | 1.00× |
| 软件：循环重排 i-k-j | 9.24 ms，IPC 0.60，L1D 命中 97.86% | 1.83× |
| 软件：B 转置 + 分块 + 寄存器分块 | 10.00 ms，L1D 命中 99.58% | 1.69× |
| 硬件：L1D 32K → 64K（装下 40 KiB 的 B） | 8.01 ms | **2.10×** |
| 硬件：受限容量下 BRRIP 替换策略 | 11.21 ms（LRU 17.00 ms） | 1.52×（同配置） |
| 选做：乱序核 O3 + 分块 | 2.52 ms | **6.71×** |

复现：`bash gem5_lab/scripts/build.sh && bash gem5_lab/scripts/run_sweep.sh && bash gem5_lab/scripts/run_sweep2.sh`

### CUDA Part（[`cuda_lab/`](./cuda_lab/)）

RTX A6000（SM 8.6），CUDA 12.8，`M=20480, N=2048, K=8192`，FP32。

| 版本 | 手段 | 耗时 | GFLOPS | 加速比 |
| --- | --- | --- | --- | --- |
| v1_naive | 全局直访 Baseline | 320.36 ms | 2 145.05 | 1.00× |
| v2_shared | 共享内存分块 | 290.08 ms | 2 369.00 | 1.10× |
| v3_blocktile | + 寄存器分块 8×8 | 43.67 ms | 15 735.52 | 7.34× |
| v4_prefetch | + float4 + 双缓冲预取 | **39.01 ms** | **17 615.54** | **8.21×** |

CPU 朴素实现 53.3 s / 12.89 GFLOPS，GPU Baseline 相对 CPU 加速 166.4×。
NCU 分析见 [`cuda_lab/ncu_summary.md`](./cuda_lab/ncu_summary.md)。

> 注意：这一部分是 **FP32 + CUDA Core（FMA）**，**没有使用 Tensor Core**。
> 用 Tensor Core 的 FP16 实现在下面的 `FP16_GEMM_TensorCore/`。

复现：`cd cuda_lab && ./run_all.sh`

### AI for Research Part（[`AI4Research/`](./AI4Research/)）

v1.0.0 通用算子优化 Skill（`skill/SKILL.md` + 5 个辅助脚本），用**同一版本**验证两个算子：

| 算子 | Baseline | 优化版 | 加速比 | Roofline 利用率 |
| --- | --- | --- | --- | --- |
| GEMM 4096³ | 63.42 ms | 7.89 ms | **8.03×** | 45.0% |
| CONV2D N8C64H64W64K64R3S3 | 1.551 ms | 0.170 ms | **9.10×** | 36.6% |

完整分析见 [`AI4Research/results/skill_validation.md`](./AI4Research/results/skill_validation.md)。

复现：`bash AI4Research/reproduce_all.sh`

### Tensor Core 选做（[`FP16_GEMM_TensorCore/`](./FP16_GEMM_TensorCore/)）

FP16 GEMM，`mma.sync.m16n8k16` / WMMA，自研从 v1（WMMA 基线）演进到 v9（192×192 CTA、96×96/warp、
6×6 双向分组光栅、`launch_bounds(128,2)`、228 regs / 0 spill / 2 CTA/SM）。

对 CUTLASS 4.4.2 的 2.x device GEMM 做了 **115 个配置的 tile 扫描**（threadblock tile × warp tile ×
stage × 光栅 × 累加类型），86 个配置通过校验。主形状 `8064×10752×8192` 上的受控对比
（同进程、交替 3 轮、每轮 warmup 5 + iters 20）：

| 实现 | TFLOPS (mean) | 相对最优 | 备注 |
| --- | ---: | ---: | --- |
| CUTLASS 最优 `128×256×32` / 4 stage / 分组光栅 | **127.88** | 100% | 比 CUTLASS 默认配置高 16.3% |
| cuBLAS（`CUBLAS_COMPUTE_16F`） | 126.81 | 99.2% | |
| **自研 v9** | **122.70** | **96.0%** | 相对 v8 +1.44% |
| 自研 v8 | 120.96 | 94.6% | |
| CUTLASS 默认 `256×128×32` / 3 stage | 109.99 | 86.0% | |

课程形状 `20480×2048×8192`：CUTLASS 最优 127.67、cuBLAS 126.74；自研 192 宽版本因
`N % 192 != 0` 不支持该形状，改用 128×256 几何（v9wide）为 98.53。
NCU 显示 v9 与最优 CUTLASS 的 4% 差距全部来自 `__syncthreads` 的 barrier stall
（8.9% vs 0.7%），四者的「TFLOPS ÷ Tensor 管线利用率」都约为 132 TFLOPS 的硬件上限。

详见 [`FP16_GEMM_TensorCore/README.md`](./FP16_GEMM_TensorCore/README.md)、
[`cutlass_scan/scan_results.md`](./FP16_GEMM_TensorCore/cutlass_scan/scan_results.md)、
[`bench_compare/comparison.md`](./FP16_GEMM_TensorCore/bench_compare/comparison.md)。

复现：`cd FP16_GEMM_TensorCore/bench_compare && ./run_compare.sh`（扫描见 `cutlass_scan/scan.sh`）

## 大作业材料

课程发放的原始课件放在仓库根目录，[`docs/`](./docs/) 下有转换好的 Markdown 版本：

| 文件 | 说明 |
| --- | --- |
| [2026课程实验指导.pptx](./2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E6%8C%87%E5%AF%BC.pptx) | 实验环境、工具链与操作步骤 |
| [2026课程实验内容与要求.pptx](./2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E5%86%85%E5%AE%B9%E4%B8%8E%E8%A6%81%E6%B1%82.pptx) | 实验内容、提交要求与评分说明 |
| [docs/2026课程实验指导.md](./docs/2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E6%8C%87%E5%AF%BC.md) | 上述指导课件的 Markdown 版，代码已转为可复制代码块 |
| [docs/2026课程实验内容与要求.md](./docs/2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E5%86%85%E5%AE%B9%E4%B8%8E%E8%A6%81%E6%B1%82.md) | 上述要求课件的 Markdown 版，含分组、报告与命名规范 |

## 环境

三部分都在同一台服务器上完成：Ubuntu 24.04，2× Intel Xeon Gold 6330（112 线程），629 GB 内存，
8× NVIDIA RTX A6000（SM 8.6），CUDA 12.8，Nsight Compute 2025.1，gcc 13.3，Python 3.12。

- CUDA 部分与 AI Skill 部分使用 CUDA 12.8、`-arch=sm_86`，未开启 `--use_fast_math`。
- Tensor Core 部分另用 CUTLASS 4.4.2（`/home/zhangshuyi/cutlass` 的 2.x device GEMM API）与 cuBLAS。
- gem5 部分使用 gem5 25.1.0.1 的 `build/ALL/gem5.opt`；被测程序用
  `gcc -O2 -fno-tree-vectorize -static` 编译（`-static` 为 SE 模式要求，
  关闭自动向量化是为了隔离访存行为的影响，理由见 [`gem5_lab/README.md`](./gem5_lab/README.md)）。
- 仓库不包含编译产物（可执行文件、`build/`、`.ncu-rep`），需要用各目录的脚本重新生成；
  但 gem5 每次模拟的 `stats.txt`、CUDA 的 `result.log`、NCU 原始 CSV 等**原始数据都保留**，
  报告中的所有数字都可追溯。
