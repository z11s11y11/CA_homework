# 《高等计算机系统结构》CUDA 实验报告 —— 通用矩阵乘法（GEMM, FP32）

> 所有性能数字均由 `run_all.sh` 在服务器上真实运行测得，原始输出见同目录 `result.log`。
> 本文档中的表格由 `summarize.py` 从 `result.log` 自动汇总，未做任何手工修改或估算。

## 1. 实验环境

| 项目 | 内容 |
|---|---|
| 主机 | `ais1-G5500-V6`（Ubuntu 24.04，Linux） |
| GPU | NVIDIA RTX A6000 × 8（本次仅用 GPU 0，`CUDA_VISIBLE_DEVICES=0`），SM 8.6，48 GB，FP32 峰值 38.7 TFLOPS |
| GPU 驱动 | 595.71.05（`clocks.max.sm = 2100 MHz`，`clocks.max.mem = 8001 MHz`） |
| CUDA | 12.8（`V12.8.61`），`/usr/local/cuda/bin/nvcc` |
| 主机编译器 | gcc 13.3.0（Ubuntu 13.3.0-6ubuntu2~24.04.1） |
| CPU | Intel Xeon Gold 6330，112 硬件线程（OpenMP 默认 112 线程） |
| 问题规模 | (M, N, K) = (20480, 2048, 8192)，FP32，FLOPs = 2·M·N·K = 6.871948e11 |
| 矩阵内存 | A = 640 MiB，B = 64 MiB，C = 160 MiB |
| 编译选项 | `nvcc -O3 -arch=sm_86 -std=c++17 -Xcompiler "-O3 -march=native -fopenmp" <file> -o <exe>`（未使用 `--use_fast_math`） |
| GPU 计时 | `cudaEvent`，仅计时 kernel，**先 warmup 2 次，再连测 5 次，报告 5 次的平均值（同时给出最小值）** |
| CPU 计时 | `std::chrono` 墙钟，单次运行（运行时间足够长，>2 s，计时误差可忽略） |
| 算力公式 | GFLOPS = 2·M·N·K / t / 1e9 |

> 说明：为了让宿主端参考实现与误差统计也能用 OpenMP，编译时额外传入了 `-Xcompiler "-O3 -march=native -fopenmp"`，
> 设备端代码的编译选项仍是题目要求的 `-O3 -arch=sm_86 -std=c++17`，且**没有**开启 `--use_fast_math`，保证精度可比。

## 2. 实现概览

| 文件 | 内容 |
|---|---|
| `gemm_common.h` | 确定性伪随机矩阵生成（splitmix64，由元素下标直接决定取值，CPU/GPU 可独立复现同一矩阵）、CPU 双精度参考实现、误差统计、`CUDA_CHECK`、`cudaEvent` 计时与基准驱动 |
| `v1_naive.cu` | Baseline：每个线程算一个 C 元素，block 16×16，直接访存全局内存 |
| `v2_shared.cu` | 共享内存分块：BM=BN=32、BK=16，block 32×32=1024 线程，每线程算 1 个元素 |
| `v3_blocktile.cu` | 共享内存 + 寄存器分块（线程级 tile）：block tile 128×128、BK=16，256 线程（16×16），每线程 8×8=64 个累加器 |
| `v4_prefetch.cu` | v3 + `float4` 向量化全局加载 + 共享内存双缓冲 + 软件流水预取（计算当前 tile 时把下一 tile 读入寄存器） |
| `cpu_gemm.cpp` | CPU baseline：朴素三重循环 i-j-k（OpenMP 并行）+ 对照用 i-k-j 版本 |
| `run_all.sh` | 一键编译 + 运行全部版本，结果写入 `result.log` 并自动汇总 |
| `summarize.py` | 从 `result.log` 解析实测值生成汇总表 |
| `result.log` | 全部真实运行的原始输出 |
| `ncu_summary.md` / `ncu_v*_raw.txt` / `parse_ncu.py` | NCU 采集结果、原始 CSV 与解析脚本 |

正确性验证方式：以 **CPU 行列分块 + 双精度累加**（OpenMP）的结果作为参考，
统计最大绝对误差、最大相对误差、Frobenius 相对误差，并逐元素判定
`|C-Cref| > 1e-3·max(|Cref|, 1)` 的"越界元素"个数。

## 3. 汇总结果表（真实实测）

| 版本 | 优化手段 | 耗时 mean (ms) | 耗时 min (ms) | GFLOPS (mean) | GFLOPS (min) | 相对 v1 加速比 | 占 A6000 FP32 峰值 38.7 TFLOPS |
|---|---|---|---|---|---|---|---|
| v1_naive | 全局内存直访（baseline） | 320.36 | 318.39 | 2145.05 | 2158.34 | 1.00× | 5.54% |
| v2_shared | + 共享内存分块 | 290.08 | 289.82 | 2369.00 | 2371.11 | **1.10×** | 6.12% |
| v3_blocktile | + 寄存器分块 / 线程 tile | 43.67 | 43.22 | 15735.52 | 15901.07 | **7.34×** | 40.66% |
| v4_prefetch | + float4 向量化 + 双缓冲预取 | 39.01 | 38.81 | 17615.54 | 17708.23 | **8.21×** | **45.52%** |

**逐级增量加速比**（每一手段单独带来的收益）：

| 优化手段 | 相对上一级 | 相对 baseline |
|---|---|---|
| 共享内存分块 | 320.36 / 290.08 = **1.10×** | 1.10× |
| 寄存器分块（线程 tile） | 290.08 / 43.67 = **6.64×** | 7.34× |
| 向量化 + 双缓冲预取 | 43.67 / 39.01 = **1.12×** | 8.21× |

**正确性误差表**（四个版本完全一致，因为它们都是 FP32 顺序/分块累加，误差只来自累加顺序）：

| 版本 | max_abs_err | max_rel_err* | rel_fro_err（‖C−Cref‖_F/‖Cref‖_F） | 越界元素数（>1e-3·max(\|C\|,1)） | 判定 |
|---|---|---|---|---|---|---|
| v1_naive | 8.316040e-04 | 1.238e-01 | 1.618900e-06 | 0 / 41,943,040 | PASS |
| v2_shared | 8.316040e-04 | 1.238e-01 | 1.618900e-06 | 0 | PASS |
| v3_blocktile | 8.316040e-04 | 1.238e-01 | 1.618900e-06 | 0 | PASS |
| v4_prefetch | 8.316040e-04 | 1.238e-01 | 1.618900e-06 | 0 | PASS |

\* 关于 `max_rel_err = 0.124`：C 的元素量级约为 `sqrt(K/3) ≈ 52`（K=8192 个 U(−1,1) 乘积求和），
绝对误差 8.3e-4 对应典型相对误差约 1.6e-5（即 Frobenius 相对误差 1.6e-6 的量级）。
`max_rel_err` 的最大值出现在 **|C| ≈ 0 的少数元素**上（分母取下限 1e-3），属于浮点求和的固有性质，
不是实现错误：按 `1e-3·max(|C|,1)` 的容差判定，**41,943,040 个元素全部通过**，相对误差满足 < 1e-3 的要求。

## 4. CPU baseline 与 GPU baseline 对比

| 实现 | 耗时 | 算力 | 相对 CPU naive | 相对 GPU v4 |
|---|---|---|---|---|
| CPU 朴素三重循环 i-j-k（OpenMP 112 线程） | **53,306.85 ms（≈53.3 s）** | **12.89 GFLOPS** | 1.00× | — |
| CPU 对照：i-k-j（j 最内层，可向量化） | 2,339.59 ms | 293.72 GFLOPS | 22.8× | — |
| GPU v1_naive（baseline） | 320.36 ms | 2145.05 GFLOPS | **166.4×** | — |
| GPU v4_prefetch（最优） | 39.01 ms | 17615.54 GFLOPS | **1366.5×** | 1.00× |

- **CPU ≈ 53.3 s vs GPU baseline ≈ 0.32 s，加速 166 倍**；优化后的 v4 相对 CPU 朴素实现加速 **1366 倍**。
- CPU 朴素实现的 12.89 GFLOPS 只有 Xeon 6330 理论峰值的约 0.4%，原因是 i-j-k 循环下内层访问 `B[k][j]`
  的跨步为 N（8 KB），每次只用到一条 64 B cache line 中的 4 B，且 j 循环长 2048，整列 B 被反复换出。
  把 j 换到最内层（i-k-j）后立刻升到 293.72 GFLOPS（22.8×），这也从侧面证明 CPU 端的瓶颈是访存局部性而非浮点吞吐。
- 本题 CPU 朴素实现实际耗时 53.3 s，在课程要求的"1~2 分钟"范围内，因此主实验直接使用全规模真实计时，
  没有降规模、也没有外推。

## 5. 各优化手段的原理与实测效果

### 5.1 v2：共享内存分块（Shared Memory Tiling）

**原理.** v1 中每个线程独立地从全局内存读 A 的一行和 B 的一列。对同一个 block 内 32×32 个线程来说，
它们需要的 A 片段只有 32×BK 个、B 片段只有 BK×32 个，却被重复读了 32 次。
把 `K` 维按 BK=16 切开，每个 block 先协作把 A(32×16)、B(16×32) 搬进共享内存，再让 1024 个线程
各取所需，就把"每个 C 元素 2K 次全局读"降为"每 block 每 tile 2×512 次全局读"，
全局访存量约降为 1/32；同时共享内存的访问延迟（~20 cycle）远低于全局（~400–800 cycle）。

**实测.** 320.36 ms → 290.08 ms，仅 **1.10×**，GFLOPS 2145 → 2369。
NCU 显示 DRAM 流量确实从 ≈87 GB 掉到 ≈34 GB（DRAM% 37.87% → 15.99%），但**时间几乎没变**。
原因（由 NCU 数据佐证）：

1. v1 的 `L1/TEX Hit Rate` 已达 87.42%，即"重复读全局内存"其实绝大多数被 L1 接住了，
   减少全局流量并不能减少 **L1/LSU 的访问次数**；
2. v2 每个线程仍是"1 次 FMA 对应 2 次共享内存 load"（1:2），而共享内存访问与全局访问共用同一条 LSU/L1 管道，
   所以 L1/TEX 吞吐只从 98.86% 降到 68.92%，管道依然是瓶颈；
3. 1024 线程/block 使得 `Block Limit Registers = 1`、`Block Limit Warps = 1`，
   占用率从 100% 掉到 **66.66%**（32 warps/SM），且每 16 次 FMA 就要两次 `__syncthreads()`，
   同步与访存延迟无法被充分掩盖（Compute 68.86% / Memory 68.92%，两条都没饱和 → 延迟受限）。

**结论：只做共享内存分块、不提高每线程计算密度，收益非常有限（1.10×）**。这是本次实验最重要的观测之一 ——
它说明"把数据搬到共享内存"本身不创造性能，真正创造性能的是**提高每个线程的数据复用次数（arithmetic intensity）**。

### 5.2 v3：寄存器分块 / 线程级 tile（Register Blocking）

**原理.** v2 的根因是每个线程只算 1 个 C 元素，从共享内存取 2 个 float 只能做 1 次 FMA。
v3 把 block tile 放大到 128×128，256 个线程排成 16×16，**每个线程在寄存器里维护 8×8=64 个累加器**：
内层每读 8 个 A 片段 + 8 个 B 片段（16 次 LDS），就能做 64 次 FMA，
共享内存访存/计算比从 2:1 降到 **1:4**（降低 8 倍）；
同时 block tile 变大后，A/B 的全局访存量再降 16 倍，`__syncthreads()` 的次数也从"每 16 次 FMA 一次"降为"每 1024 次 FMA 一次"。

**实测.** 290.08 ms → 43.67 ms，**6.64×**（相对 baseline 7.34×），GFLOPS 2369 → 15735.52（峰值占比 6.1% → 40.7%）。
这是本次实验中收益最大的一步，与"减少共享内存访存指令数 + 提高寄存器级数据复用 + 减少循环/同步开销"的预期完全吻合。

### 5.3 v4：数据预取（float4 向量化 + 共享内存双缓冲 / 软件流水）

**原理.** v3 的循环结构是"装载 → `__syncthreads()` → 计算 → `__syncthreads()`"，
装载阶段的全局访存延迟（数百 cycle）完全暴露在关键路径上，且每个线程要用 16 条标量 LDG/STS 才能搬完一个 tile。
v4 做了两件事：

1. **`float4` 向量化全局加载**：A/B 的每一段连续 4 个 float 用一条 128-bit `LDG.E.128` 读入，
   访存指令数降为 1/4，`STG/STS.128` 同理，直接减轻 LSU 压力；
2. **共享内存双缓冲 + 软件流水**：开两块 tile buffer，在计算第 t 个 tile **之前**就把第 t+1 个 tile 的
   全局数据发射到寄存器（LDG 提前发出），计算完第 t 个 tile 后再把寄存器写入另一块 buffer，
   从而把"下一 tile 的全局访存延迟"隐藏到"当前 tile 的 512 次 FMA（K=16、8×8 累加）"之后，实现计算与访存重叠。

**实测.** 43.67 ms → 39.01 ms，**1.12×**（相对 baseline 8.21×），GFLOPS 15735.52 → 17615.54，
达到 A6000 FP32 峰值的 **45.52%**。
收益小于 v3 的原因（NCU 佐证）：v4 时 `DRAM Throughput` 只有 11.43%、`L2 Hit Rate` 高达 87.48%，
DRAM 流量仅约 3.0 GB（理论最小值 0.9 GB 的 3.4 倍），**访存已经不是 HBM 带宽问题**；
最高的管道是 `L1/TEX 71.42%`（即共享内存/LSU 带宽），其次是 `Compute 55.52%`。
也就是说 v4 之后瓶颈已转为**共享内存带宽 + 低占用率（16.66%，1 block/SM，受寄存器与 32 KB 双缓冲限制）**，
预取能优化的"全局访存延迟"这一项已经被压得很小了。

### 5.4 优化路径小结

| 阶段 | 主要矛盾 | 手段 | 效果 |
|---|---|---|---|
| v1 → v2 | 全局访存重复 → 但被 L1 掩盖 | 共享内存分块 | 1.10×（DRAM 流量降 2.5×，但 LSU 指令数不变） |
| v2 → v3 | 每线程计算密度太低（1 FMA : 2 LDS） | 寄存器分块 8×8 | 6.64×（LDS/FMA 降 8×，同步开销降 64×） |
| v3 → v4 | 装载阶段的全局延迟暴露、标量访存指令多 | float4 + 双缓冲预取 | 1.12×（访存指令 1/4，延迟被计算掩盖） |

## 6. NCU 瓶颈分析（选做，已完成）

详细的采集命令、原始指标表与结论见 **`ncu_summary.md`**（原始 CSV：`ncu_v1_raw.txt`、`ncu_v2_raw.txt`、`ncu_v4_raw.txt`）。
关键结论：

| 版本 | SM 利用率 (Compute) | L1/TEX 吞吐 | DRAM 吞吐 | Achieved Occupancy | NCU 判定 |
|---|---|---|---|---|---|
| v1_naive | 98.82% | 98.86% | 37.87% | 99.87% | 已达硬件上限，L1 管道饱和 |
| v2_shared | 68.86% | 68.92% | 15.99% | 66.66% | Compute/Memory 均不饱和 → 延迟受限 |
| v4_prefetch | 55.52% | **71.42%** | 11.43% | **16.66%** | Memory（L1）瓶颈 + 占用率过低 |

- **v1 不是显存带宽瓶颈**（DRAM 仅 37.87%），而是 **L1/TEX（LSU）管道被 B 的列访问打满**：
  一个 warp 的 32 次列访问落在 32 条不同 cache line 上，产生 32 个 32 B sector，有效载荷只有 4 B/次。
- **v4 也不是显存带宽瓶颈**（DRAM 11.43%，L2 命中 87.48%），而是 **共享内存/L1 带宽 + 16.7% 的低占用率**（每调度器只有 2 个 warp）。
- 后续可优化方向（本次未做）：A 在共享内存中转置为 `As[k][m]` 并用 `float4` 做 LDS.128、
  对 Bs 做 swizzle 消除 4-way bank conflict、BK 提到 32 并用 `cp.async`（`__pipeline_memcpy_async`）
  把预取交给硬件异步拷贝以腾出寄存器、提升 occupancy。

## 7. 失败与异常情况（如实记录）

1. **v2 几乎没提速（1.10×）**：不是实现错误（结果 PASS、DRAM 流量确实下降），而是该配置（每线程 1 元素、
   1 FMA : 2 LDS）下共享内存无法减少 LSU 指令数、且 1024 线程 block 把占用率压到 66.7%。
   已在 5.1 节用 NCU 数据给出解释，并保留了该"朴素共享内存版本"作为对照。
2. **首次编译失败**：`gemm_common.h` 中误用了 `#pragma omp ... reduction(max: s.max_abs)`（OpenMP 归约变量不能是结构体成员），
   gcc 报 `expected ')' before '.'`。改为对标量局部变量做归约后再赋值给结构体，编译通过。
3. **`v4_prefetch.cu` 中把共享内存数组作为函数参数**时，函数原型误加了 `__shared__` 限定符（非法），
   改为普通指针 `float (*As)[BM][BK]` 后编译通过。
4. **NCU 首次运行失败**：`Failed to open/create lock file /tmp/nsight-compute-lock` + `InterprocessLockFailed`。
   该锁文件属于其他用户（多用户共享机），无法清理。用 `TMPDIR=$PWD/ncu_tmp` 把 ncu 的锁文件重定向到自己的工作目录后解决。
   另外实际安装的 Nsight Compute 版本是 **2025.1.0.0**（不是环境说明里的 2026.4），已按实际版本记录。
5. **未锁频做 NCU**：普通用户无 `--clock-control base` 权限，Profile 时 SM 频率随负载浮动
   （1.638 / 1.904 / 1.784 GHz），因此 NCU 报的 Duration（315.98 / 292.28 / 36.20 ms）与
   `result.log` 中 cudaEvent 平均值（320.36 / 290.08 / 39.01 ms）差 1%~3%，属正常波动，两组数据都是真实测量值。
6. **未做降规模处理**：CPU 朴素实现全规模只用了 53.3 s，因此在全规模（20480×2048×8192）下完成了全部计时与验证，
   没有使用子采样或外推。
7. 四个 GPU 版本在全规模下**均一次运行成功、结果全部 PASS**，无崩溃、无显存不足（显存占用约 0.9 GB）。

## 8. 复现方式

```bash
ssh server.le2mon.top
cd /home/zhangshuyi/CA_homework/cuda_lab
./run_all.sh                 # 编译 + 运行全部版本，结果写入 result.log（约 6 分钟，其中 CPU 朴素版约 53 s）
# 单独运行某一版本（可自定义规模，需满足 M%128==0, N%128==0, K%16==0）
./v4_prefetch -m 20480 -n 2048 -k 8192
# NCU（v1 / v4）
export PATH=/usr/local/cuda/bin:$PATH TMPDIR=$PWD/ncu_tmp
ncu --clock-control none --kernel-name regex:gemm --launch-count 1 \
    --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
    --csv ./v1_naive -m 20480 -n 2048 -k 8192 > ncu_v1_raw.txt
python3 parse_ncu.py         # 生成 ncu_summary.md 中的指标表
python3 summarize.py result.log   # 从原始日志生成汇总表
```
