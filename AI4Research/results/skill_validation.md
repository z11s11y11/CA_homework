# 通用 GPU 算子优化 Skill：设计、实现与 GEMM / CONV2D 双算子验证

- 课程：《高等计算机系统结构》AI for Research Part（必做）
- 日期：2026-12-10
- 硬件：NVIDIA RTX A6000（SM 8.6，GPU 1 独占）
- Skill 版本：**v1.0.0**（`skill/VERSION`，SHA-256 见 §3.4）
- 结论：**同一版本**的 Skill 与脚本，仅替换「算子契约 + 参考实现 + kernel」，
  即完成 GEMM `8.03x`、CONV2D `9.10x` 的真实加速，全部结果通过数值校验。

---

## 1. 结果总览

| 算子 | 参数 | baseline | 优化版 | 加速比 | GFLOPS（优化版） | 达到 Roofline 理论极限 | 正确性 |
|---|---|---|---:|---:|---:|---:|---|
| GEMM | M=N=K=4096，FP32 | 63.42 ms | **7.89 ms** | **8.03x** | 17409.5 | 45.0% | PASS，0/16,777,216 越界 |
| CONV2D | N8 C64 H64 W64 K64 R3 S3 s1 p1，FP32 | 1.551 ms | **0.170 ms** | **9.10x** | 14181.0 | 36.6% | PASS，0/2,097,152 越界 |

- 表中为 3 次进程级重复、每次进程内多次 kernel 迭代后的中位数；CV 均 < 1%。
- 正确性参考为 CPU 双精度实现，容差 `atol=1e-2, rtol=1e-3`（逐元素
  `|d| <= atol + rtol*|ref|`），见 §4.4、§5.4。
- 所有数字来自 `validation/*/results/bench_*.json` 与
  `validation/*/results/verify_*.json`，未做任何手工修饰。

---

## 2. 运行环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX A6000 ×8，实验使用 GPU 1（`CUDA_VISIBLE_DEVICES=1`），49 GB，SM 8.6，84 SM |
| FP32 峰值 / HBM 带宽 | 38.7 TFLOPS / 768 GB/s（Roofline 采用值） |
| CPU | 2 × Intel Xeon Gold 6330（56 核 / 112 线程） |
| 内存 | 629 GB |
| OS | Ubuntu 24.04 |
| CUDA / nvcc | 12.8（`/usr/local/cuda/bin/nvcc`） |
| ncu | Nsight Compute 2025.1.0 |
| 编译器 | gcc 13.3，`-O3 -march=native -fopenmp` |
| Python | 3.12.3，**无 numpy**（所有脚本仅用标准库） |
| 驱动 | 595.71.05 |

---

## 3. Skill 设计

### 3.1 交付物与职责

```
/home/zhangshuyi/CA_homework/AI4Research/
├── README.md                     # 使用说明 / 复现步骤
├── skill/
│   ├── SKILL.md                  # 可移植 Agent Skill：方法论 + 决策规则
│   ├── VERSION                   # 1.0.0
│   └── scripts/
│       ├── roofline.py           # 输入 FLOP/Byte/机器峰值 -> AI、拐点、瓶颈、上限
│       ├── benchmark.py          # manifest 驱动：编译、N 次运行、解析、统计、加速比
│       ├── verify.py             # 两个二进制/两段输出的数值对比（max abs/rel/RMSE）
│       ├── profile.sh            # ncu 封装，输出 SpeedOfLight / Occupancy 摘要
│       └── make_report.py        # 汇总 JSON -> markdown 表格
├── validation/
│   ├── common/rng.hpp            # 确定性输入（GPU 与 CPU 参考共用）
│   ├── gemm/                     # 契约 + 参考 + baseline + 4 个优化阶段 + 结果
│   └── conv2d/                   # 同一套结构，仅换算子内容
└── results/
    ├── skill_validation.md       # 本文件
    ├── skill_checksums.txt       # Skill 版本一致性证据
    └── tables_all.md             # make_report.py 生成的汇总表
```

`SKILL.md` 采用 YAML frontmatter（`name` / `description` / `version`）+ 正文，
只依赖 Markdown、Python 标准库、bash、`nvcc`、`ncu`，不调用任何特定 Agent 的
私有 API 或工具。任何能执行 shell 的 Agent（或人）都可按同样步骤复现。

### 3.2 工作流（SKILL.md 的 8 个步骤）

| 步骤 | 内容 | 使用的脚本 |
|---|---|---|
| 1 | **算子契约解析**：shape、dtype、layout、语义、FLOP、最小 DRAM 字节、容差、参考实现 → `spec.json` | 无（模板） |
| 2 | **Roofline 瓶颈判定**：AI = FLOP/Byte，机器拐点 = peak_FLOPS/peak_BW，给出瓶颈、理论时间下界与 GFLOPS 上限；小规模/少 wave 标记 latency-bound 风险 | `roofline.py` |
| 3 | **按 catalog 选手法**：访存合并、共享内存分块、寄存器分块、向量化、展开、cp.async 双缓冲、常量内存/只读缓存、融合、tiling 搜索、提高并行度……附适用条件、预期收益、风险与决策规则 | — |
| 4 | **分阶段实现**：baseline 与每个优化阶段是**独立可执行文件**，统一 CLI 与 `time_ms=/gflops=` 输出协议 | `benchmark.py`（编译） |
| 5 | **正确性优先**：与独立 CPU 双精度参考逐元素对比，报告 max abs/rel/RMSE/越界数 | `verify.py` |
| 6 | **基准测试**：进程级重复 + 进程内 CUDA event 计时，中位数、CV、GFLOPS、有效带宽、加速比 | `benchmark.py` |
| 7 | **Profile 迭代**：ncu SpeedOfLight/Occupancy/LaunchStats → 对照 catalog 只加一种手段 → 重新验证与测量；记录负收益并回退 | `profile.sh` |
| 8 | **产出报告**：结果表、正确性证据、复现命令、失败记录 | `make_report.py` + 手写分析 |

### 3.3 通用性、可迁移性、可复用性

- **通用性**：Skill 的输入只有「FLOP 数、字节数、机器峰值」与「契约 + 参考实现」。
  Roofline、catalog、benchmark、verify、profile、report 均与算子语义无关。
  两个算子参数规模不同（137 GFLOP vs 2.4 GFLOP）、访存模式不同（矩阵乘 vs 滑窗），
  使用完全相同的脚本与步骤。
- **可迁移性**：无 Agent 私有依赖。脚本全部接受显式路径/参数，输出 JSON；
  `profile.sh` 在 ncu 不可用时返回码 2 并降级为计时分析。换机器只需改
  `--gpu` 预设或峰值参数。
- **可复用性**：面向新算子只写三样东西——`spec.json`、CPU 参考、kernel；
  `skill/` 目录一行不改。本次 GEMM 与 CONV2D 的 `scripts/` 是同一份文件
  （SHA-256 相同，见 §3.4）。
- **负结果也记录**：CONV2D 的 v4 变体（2 通道 × 4×4 寄存器块）实测变慢，
  按流程回退并保留为负结果（§5.3、§8），而不是从结果中删除。

### 3.4 版本一致性证据

`skill/VERSION` = `1.0.0`；`results/skill_checksums.txt`（远程实际计算）：

```
8f2124516f84d2281fc9e22851dc9464e847fd61c8da2de6df92587c267ce81f  skill/SKILL.md
59854984853104df5c353e2f681a15fc7924742f9a2e468c29af248dce45ce03  skill/VERSION
ace7053e8e222b8276f05afd9ddf0094c95e423f216fbc9dbf82a7432ded2eff  skill/scripts/benchmark.py
4a4fdfcdd008243abf0e827e521ffd73346465158fb50a5dd73580266e75bd9a  skill/scripts/make_report.py
63717e8b4b4bf370736d25408a0e0e1dd508627029495974455b49cb2844a508  skill/scripts/roofline.py
e82339d266f84c3baabe4d556e15d3361b16706b222f261534254259ef9c1e80  skill/scripts/verify.py
86f31d3121edec86895eb4a4de2b78bdd1760266f1295a4fcadae492b3a05b28  skill/scripts/profile.sh
```

两个 `validation/*/run_all.sh` 都通过相对路径调用 `../../skill/scripts/`，
不存在针对某个算子复制的脚本副本。

---

## 4. GEMM 验证

### 4.1 算子契约

| 项 | 值 |
|---|---|
| 表达式 | `C = A × B`，`C[i,j] = Σ_k A[i,k]·B[k,j]` |
| 布局 / 精度 | A[M,K]、B[K,N]、C[M,N] row-major，FP32 |
| 规模 | M=N=K=4096 |
| FLOP | `2·M·N·K` = 137,438,953,472 |
| 最小 DRAM 字节 | `4·(M·K + K·N + M·N)` = 201,326,592 |
| 参考 | `validation/gemm/ref/gemm_ref.cpp`：CPU 双精度累加、FP32 输出，OpenMP 并行 |
| 容差 | atol=1e-2，rtol=1e-3 |

输入由 `validation/common/rng.hpp` 的 splitmix64 确定性地生成（seed=12345），
GPU 程序与 CPU 参考生成完全相同的 A/B，避免输入文件依赖。

### 4.2 Roofline 判定

`roofline.py --flops 137438953472 --bytes 201326592 --gpu a6000`：

| 指标 | 值 |
|---|---:|
| 算术强度 AI | **682.67 FLOP/Byte** |
| 机器拐点（38.7 TFLOPS / 768 GB/s） | 50.39 FLOP/Byte |
| 瓶颈 | **compute-bound**（AI ≫ 拐点） |
| 理论时间下界 | 3.551 ms（计算 3.551 ms，访存 0.262 ms） |
| 理论 GFLOPS 上限 | 38,700（100% 峰值） |

结论：GEMM 4096³ 是典型计算密集型算子，优化重点应放在
**提高 FP32 流水线利用率、数据复用（寄存器/共享内存）与指令效率**，
而不是减少 DRAM 流量。后续 ncu 证实 baseline 的 DRAM 利用率仅 32.85%，
真正的瓶颈是 L1/LSU（98.66%）。

### 4.3 优化链与逐步收益

| 阶段 | 采用手法（catalog 编号） | 时间 (ms) | GFLOPS | 累计加速 | 相对上一阶段 | CV |
|---|---|---:|---:|---:|---:|---:|
| baseline_naive | 1 thread/output，直接 global 读，无复用 | 63.4235 | 2167.0 | 1.00x | — | 0.4% |
| v2_smem | #1 合并访存 + #2 32×32 共享内存分块 | 46.8272 | 2935.0 | 1.35x | **+35.4%** | 0.2% |
| v3_reg4x4 | #3 64×64 block / 4×4 寄存器块 + #4 float4 载入 | 9.6272 | 14276.1 | 6.59x | **×4.86** | 0.0% |
| v4_128x128_8x8 | #9 增大 tile 到 128×128 / 8×8 寄存器块 | 9.4265 | 14580.1 | 6.73x | **+2.1%** | 0.3% |
| **v5_cpasync** | #6 cp.async 双缓冲预取（最终优化版） | **7.8945** | **17409.5** | **8.03x** | **+19.4%** | 0.1% |

各阶段解读（与 ncu/理论一致）：

1. **baseline → v2（仅 +35%）**：朴素 kernel 的 A 访问在同 warp 内广播、B 访问
   沿列连续，L1 命中率高但 L1/LSU 吞吐已达 98.66%；只做共享内存分块并不能
   解决「每条 FMA 仍要多次 load」的问题，因此提升有限。这正说明必须先做
   Roofline + profile，而不是盲目堆技术。
2. **v2 → v3（×4.86，最大收益）**：4×4 寄存器块让每个 A/B 值被复用 4 次，
   每个线程一次计算 16 个输出；配合 float4 128-bit 载入，把
   load/FMA 比降到约 1:2，FP32 流水线才真正被喂饱。
3. **v3 → v4（+2.1%）**：128×128 大 tile 进一步减少全局流量，但寄存器升到
   128 个，SM 只能驻留 2 个 block（occupancy 32%），收益被抵消，仅小幅提升。
4. **v4 → v5（+19.4%）**：`cp.async` 双缓冲把下一块的 global→shared 传输与
   当前块的 FMA 重叠，隐藏了全局延迟，是最后一段有效收益。

### 4.4 正确性

对每个阶段都用 `verify.py` 与 CPU 双精度参考逐元素比较（16,777,216 个元素）：

| 阶段 | max abs | max rel* | RMSE | 越界数 | 结果 |
|---|---:|---:|---:|---:|---|
| baseline / v2 / v3 / v4 / v5 | 3.738e-04 | 1.68e+01 | 2.445e-05 | 0 | **PASS** |
| 最大容差比 `|d|/(atol+rtol|ref|)` | — | — | — | — | **0.017** |

\* `max_rel` 由极接近 0 的元素造成（分母趋零），不代表精度问题；逐元素混合
容差判据的最大比值为 **0.017**，即最坏元素也只用了容差的 1.7%。五个阶段的
输出逐位相同（都按 k 顺序累加），CUDA 版与 CPU 双精度参考一致。

### 4.5 ncu 证据（baseline vs 最终版）

| 指标 | baseline_naive | v5_cpasync |
|---|---:|---:|
| Duration（ncu） | 73.59 ms | 8.55 ms |
| Compute (SM) Throughput | 98.59% | 59.21% |
| Memory Throughput | 98.59% | 67.85% |
| L1/TEX Throughput | 98.66% | 72.12% |
| L2 Throughput | 23.34% | 52.05% |
| DRAM Throughput | 32.85% | 16.34% |
| 寄存器/线程 | 40 | 128 |
| Occupancy（理论/实测） | 100% / 99.68% | 33.33% / 32.28% |
| Grid / Waves per SM | 65,536 / 130.0 | 1,024 / 6.1 |

解读：

- baseline 的 **L1 吞吐 98.66%** 是硬上限：每做一次 FMA 要发多条 load，
  LSU 先饱和，所以即使 occupancy 99.68%、DRAM 只有 32.85%，也只有
  2.17 TFLOPS。优化方向应是「减少每条 FMA 的访存指令数」，与 v3 的做法吻合。
- v5 把 L1 压力降到 72.12%，但 occupancy 只有 32.28%（128 寄存器限制 2 block/SM）。
  这是当前 45% roofline 利用率的主要剩余空间：更小的寄存器块 + 更好的
  shared-memory swizzle（消除 8 列跨步的 bank conflict）有望继续提升。
- ncu 的 Duration 略高于计时（73.59 vs 63.42 ms）是 profiler 的时钟/采样开销，
  两者趋势一致，报告以 `benchmark.py` 的事件计时为准。

### 4.6 GEMM 结论

- 8.03x 加速，17.41 TFLOPS，达到 Roofline 理论时间的 45.0%。
- 最大收益来自「寄存器分块 + float4」（×4.86），其次 cp.async（+19.4%）；
  单纯共享内存分块只有 +35%，与 baseline 受 L1 限制的诊断一致。
- 完全满足「共享内存分块 + 寄存器分块 + 向量化 + 异步预取」的 skill 推荐路径。

---

## 5. CONV2D 验证

### 5.1 算子契约

| 项 | 值 |
|---|---|
| 表达式 | `Y = Conv2D(X, W)`，`Y[n,k,oh,ow] = Σ_{c,r,s} X[n,c,oh·s-p+r,ow·s-p+s]·W[k,c,r,s]` |
| 布局 / 精度 | X[N,C,H,W]、W[K,C,R,S]、Y[N,K,Hout,Wout]，NCHW，FP32 |
| 规模 | N=8, C=64, H=W=64, K=64, R=S=3, stride=1, pad=1 → Hout=Wout=64 |
| FLOP | `2·N·K·Hout·Wout·C·R·S` = 2,415,919,104 |
| 最小 DRAM 字节 | `4·(N·C·H·W + K·C·R·S + N·K·Hout·Wout)` = 16,924,672 |
| 参考 | `validation/conv2d/ref/conv_ref.cpp`：CPU 双精度累加、FP32 输出，OpenMP 并行 |
| 容差 | atol=1e-2，rtol=1e-3 |

注意与 GEMM 的差异：卷积是滑窗访存、权重广播、边界补零，输入规模小
（2.4 GFLOP），kernel 仅百微秒级——这些都考验 Skill 的通用性。

### 5.2 Roofline 判定

| 指标 | 值 |
|---|---:|
| 算术强度 AI | **142.75 FLOP/Byte** |
| 机器拐点 | 50.39 FLOP/Byte |
| 瓶颈 | **compute-bound**（按最小 DRAM 流量） |
| 理论时间下界 | 0.0624 ms（计算 0.0624 ms，访存 0.0220 ms） |
| 理论 GFLOPS 上限 | 38,700 |

但 ncu 显示 DRAM 吞吐只有 10.47%（约 80 GB/s），说明 16.9 MB 工作集基本被
片上缓存吸收，**真实瓶颈不在 DRAM，而在 L1/shared 的 load 吞吐与 occupancy**。
实际测量：213.86 µs 内 DRAM 流量约 17 MB，实际 AI ≈ 140 FLOP/Byte，仍高于拐点，
因此「roofline 判 compute-bound + profile 判 on-chip load-bound」并不矛盾：
roofline 用的是 DRAM 墙，卷积的实际墙是 L1/shared 墙。Skill 的决策规则对此
给出的下一步是「减少每条 FMA 的 shared load（寄存器复用）+ 提高 occupancy」，
正是 v3/v5 的做法。

### 5.3 优化链与逐步收益

| 阶段 | 采用手法（catalog 编号） | 时间 (ms) | GFLOPS | 累计加速 | 相对上一阶段 | CV |
|---|---|---:|---:|---:|---:|---:|
| baseline_naive | 1 thread/output，直接 gather C·R·S，带边界判断 | 1.5507 | 1558.0 | 1.00x | — | 0.8% |
| v2_smem | #1 合并访存 + #2 输入/权重共享内存分块（16×16 像素、C 分块 16） | 0.9449 | 2556.7 | 1.64x | **+64.0%** | 0.7% |
| v3_reg4x4 | #3 每线程 4×4 输出寄存器块，6×6 输入复用 | 0.1761 | 13721.6 | 8.81x | **×5.37** | 0.0% |
| v4_reg2ch | #3 扩展为 2 通道 × 4×4（32 累加器） | 0.1970 | 12261.2 | 7.87x | **−10.6%（回退）** | 0.1% |
| **v5_vec** | #4 float4/float2 向量化 shared load（最终优化版） | **0.1704** | **14181.0** | **9.10x** | **+3.4%（相对 v3）** | 0.1% |

各阶段解读：

1. **baseline → v2（1.64x）**：把 3×3 滑窗的 9 次全局读变成一次共享内存 tile 读，
   并把权重放进 shared；DRAM 吞吐从 1.17% 小幅上升，L1 压力下降。但每个线程
   只有 1 个输出，9 次 shared load 才换来 9 次 FMA，仍然 load-bound，所以只有
   1.64x。
2. **v2 → v3（×5.37，最大收益）**：每个线程算 4×4 输出，一个 6×6 输入 patch
   被 16 个输出复用，9 个权重被 16 个输出复用，shared load/FMA 从 2:1 降到
   约 1:3.2；同时 blocks 从 8192 降到 512，单块工作量增大。这一阶段把
   13.7 TFLOPS 拿到手。
3. **v3 → v4（−10.6%，负结果）**：把每线程输出从 16 增到 32（2 通道 × 4×4），
   FMA/load 更高，但寄存器从 70/75 涨到 **120**，128 线程/块、32 KB shared
   使每 SM 最多 3 个 block，理论 occupancy 只有 25%，延迟隐藏变差，实测反而
   慢 10.6%。按 Skill 的闭环规则**回退**，保留为负结果。
4. **v3 → v5（+3.4%）**：把 6×6 patch 的 36 次标量 shared load 改为每行
   `float4 + float2`（12 条指令），寄存器降到 70，occupancy 升到 43.6%，
   在 v3 基础上再快 3.4%，成为最终版。

补充：权重总量为 `64×64×3×3×4 B = 147 KB`，超过 `__constant__` 的 64 KB 上限，
按 SKILL.md catalog #7 的适用条件不能放常量内存，因此最终版把当前 C/通道块的
权重放进 shared memory（`Ws[16][16][9]`），这也是「先判断适用条件、再选手法」
的一个直接例子。

### 5.4 正确性

2,097,152 个输出元素，与 CPU 双精度参考对比：

| 阶段 | max abs | max rel* | RMSE | 越界数 | 结果 |
|---|---:|---:|---:|---:|---|
| baseline / v3 / v4 / v5 | 3.624e-05 | 1.464e-01 | 3.387e-06 | 0 | **PASS** |
| v2_smem | 1.335e-05 | 5.360e-02 | 1.262e-06 | 0 | **PASS** |
| 最大容差比（最终版） | — | — | — | — | **0.002** |

\* 同样由近零元素导致；逐元素混合容差最大比值 0.002，远小于 1。
v2 的误差略小是编译器对累加顺序重排所致，属于正常 FP32 非结合性差异。

### 5.5 ncu 证据（baseline vs 最终版）

| 指标 | baseline_naive | v5_vec |
|---|---:|---:|
| Duration（ncu） | 1.91 ms | 213.86 µs |
| Compute (SM) Throughput | 77.94% | 58.73% |
| Memory Throughput | 66.30% | 69.50% |
| L1/TEX Throughput | 66.92% | 78.46% |
| L2 Throughput | 18.94% | 25.08% |
| DRAM Throughput | 1.17% | 10.47% |
| 寄存器/线程 | 39 | 70 |
| Occupancy（理论/实测） | 100% / 96.87% | 50% / 43.59% |
| Grid / Waves per SM | 8,192 / 16.25 | 512 / 2.03 |

解读：

- baseline 的 Compute 77.94% 并不是 FP32 利用率，而是 SM 各流水线（含整数
  地址计算、分支）的综合占用；DRAM 仅 1.17%，说明它完全被指令/L1 限制。
  这与 GEMM baseline 的「高 occupancy + 高 L1 + 低 DRAM」是同一类问题。
- v5 的 L1 吞吐 78.46% 仍是最高的单元，Compute 58.73%。说明卷积最终版仍受
  on-chip load 限制，继续优化应针对 shared 带宽/bank conflict，或把
  2.4 GFLOP 的卷积映射为 implicit GEMM 以复用更大的寄存器 tile。
- v5 只有 2.03 waves（512 blocks / 84 SM），尾效应和 launch 开销已经不可忽略；
  若把 block 再切小以提高 wave 数，可能再获得几个百分点（Skill 的
  「提高并行度」条目）。

### 5.6 CONV2D 结论

- 9.10x 加速，14.18 TFLOPS，达到 Roofline 理论时间的 36.6%。
- 最大收益来自「共享内存 + 寄存器 4×4 复用」（相对 v2 ×5.37），
  随后向量化 shared load 再 +3.4%；2 通道寄存器块因 occupancy 崩溃被回退，
  完整保留了「假设—测量—回退」的闭环证据。

---

## 6. 同一 Skill 用于两个算子的流程一致性

| 流程步骤 | GEMM 实例 | CONV2D 实例 | 是否改 Skill/脚本 |
|---|---|---|---|
| 契约解析 | `validation/gemm/spec.json` | `validation/conv2d/spec.json` | 否 |
| Roofline | 同一 `roofline.py`，只换 FLOP/Byte | 同一 `roofline.py` | 否 |
| catalog 选择 | 计算密集 → 寄存器分块/向量化/异步 | 计算密集但受 L1 限制 → smem + 寄存器复用 + 向量化 | 否（决策规则相同） |
| 分阶段实现 | baseline + v2..v5，统一 CLI | baseline + v2..v5，统一 CLI | 否 |
| 正确性 | 同一 `verify.py` + CPU 双精度参考 | 同一 `verify.py` + CPU 双精度参考 | 否 |
| Benchmark | 同一 `benchmark.py` + manifest | 同一 `benchmark.py` + manifest | 否 |
| Profile | 同一 `profile.sh` | 同一 `profile.sh` | 否 |
| 报告 | 同一 `make_report.py` + 手写分析 | 同一 `make_report.py` | 否 |

两个算子之间真正不同的只有：`spec.json`、`ref/*.cpp`、`baseline/*.cu`、
`variants/*.cu`、`manifest.json`、`run_all.sh` 中的 shape 参数。
`skill/` 目录完全复用（校验和相同），满足课程对「同一版本 Skill」的要求。

---

## 7. 复现命令

```bash
# 0) 登录并固定 GPU
ssh server.le2mon.top
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=1
cd /home/zhangshuyi/CA_homework/AI4Research

# 1) 一键复现两个算子（参考实现 -> roofline -> 编译 -> benchmark
#    -> 正确性 -> 带实测时间的 roofline -> ncu）
bash validation/gemm/run_all.sh
bash validation/conv2d/run_all.sh

# 2) 汇总 markdown 表格
python3 skill/scripts/make_report.py \
  --bench validation/gemm/results/bench_gemm.json \
          validation/conv2d/results/bench_conv2d.json \
  --roofline validation/gemm/results/roofline_gemm_measured.json \
             validation/conv2d/results/roofline_conv2d_measured.json \
  --verify validation/gemm/results/verify_gemm_v5_cpasync.json \
           validation/conv2d/results/verify_conv2d_v5_vec.json \
  --title "Skill v1.0.0 validation" --out results/tables_all.md

# 3) 单独做某个算子的 roofline
python3 skill/scripts/roofline.py --flops 137438953472 --bytes 201326592 \
  --gpu a6000 --name gemm_4096

# 4) 单独 benchmark 某个阶段（--only / --rebuild）
python3 skill/scripts/benchmark.py --manifest validation/gemm/manifest.json \
  --only v5_cpasync --rebuild --json /tmp/one.json
```

单独运行某个 kernel（统一接口）：

```bash
cd validation/gemm
./build/gemm_v5_async 4096 4096 4096 --repeat 30 --warmup 5
# stdout: time_ms=... gflops=... checksum=... M=... N=... K=...

cd ../conv2d
./build/conv_v5_vec 8 64 64 64 64 3 3 1 1 --repeat 100 --warmup 10
# 加 --dump out.bin 可输出原始 FP32 结果供 verify.py 使用
```

注意：优化版 kernel 要求 `M,N` 为 128 的倍数、`K` 为 16 的倍数（GEMM），
以及 `H,W,C,K` 为 16 的倍数、`R*S=9`（CONV2D）；这是本验证 shape 的
特化条件，已在 kernel 入口检查并报错。naive baseline 无此限制。

---

## 8. 问题与失败记录

| 问题 | 现象 | 处理 |
|---|---|---|
| 远程无 numpy | `import numpy` 失败 | 所有脚本改为纯标准库（array/json/statistics/subprocess），不依赖 numpy |
| ncu 无法启动 | `/tmp/nsight-compute-lock` 被其他用户占用，`InterprocessLockFailed` | `profile.sh` 自动设置私有 `TMPDIR=/tmp/$USER-ncu`；已验证可采集 |
| GEMM baseline 比预期快 | 朴素 kernel 也有 2.17 TFLOPS | ncu 显示 L1 98.66%、DRAM 32.85%：瓶颈是 load 指令而非 DRAM；据此把优化重点放在寄存器复用而不是「减少全局读」 |
| 只做共享内存分块收益小 | v2 仅 1.35x | 与上一条同源：每条 FMA 的 load 数没降；v3 寄存器分块后 ×4.86，验证了 catalog 决策规则 |
| CONV v4 变慢 | 0.1970 ms vs v3 0.1761 ms（−10.6%） | 120 寄存器 + 128 线程 → 最多 3 block/SM，理论 occupancy 25%；按闭环回退，保留为负结果 |
| `max_rel` 很大（16.8 / 0.146） | 分母接近 0 的元素放大了相对误差 | 采用逐元素 `atol + rtol*|ref|` 判据；最大容差比 0.017 / 0.002，全部 PASS |
| GPU 空闲时钟低 | 单次运行与多次运行时间有差异 | benchmark 采用 warmup + 多次 kernel 迭代 + 3 次进程重复取中位数，CV < 1% |
| 4096³ CPU 参考耗时 | 单线程不可行 | `-O3 -march=native -fopenmp`，56 线程，0.65 s 完成（210 GFLOPS） |

---

## 9. 结论与局限

1. **同一版本 Skill 完成两个异构算子**：GEMM 8.03x、CONV2D 9.10x，均通过
   与 CPU 双精度参考的逐元素校验（最大容差比 0.017 / 0.002）。
2. **方法可迁移**：Roofline 判定、catalog、benchmark/verify/profile/report
   脚本在两个算子间零改动；只有契约、参考和 kernel 变化。
3. **profile 修正了 roofline 的盲区**：两个算子按 DRAM roofline 都是
   compute-bound，但 ncu 显示真实瓶颈是 L1/shared load 吞吐（GEMM baseline
   L1 98.66%，CONV baseline DRAM 仅 1.17%）。Skill 的决策规则据此选择
   「寄存器复用优先」，而不是盲目减少 DRAM 流量。
4. **局限**：GEMM 最终 occupancy 仅 32%，CONV 最终只有 2.03 waves；
   进一步提升需要 shared-memory swizzle、更细的 tile/occupancy 调优，
   或对 CONV 采用 implicit GEMM / TF32（后者会改变数值，需放宽容差）。
   这些已在 SKILL.md 的 catalog 与失败记录中给出下一步方向。
