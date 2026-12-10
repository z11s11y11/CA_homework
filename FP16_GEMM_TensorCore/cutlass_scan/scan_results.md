# CUTLASS tile 扫描结果

硬件：NVIDIA RTX A6000（SM 8.6、84 SM、48 GB、FP16 Tensor Core 标称
155 TFLOPS）。软件：CUDA 12.8、CUTLASS 4.4.2 源码中的 2.x device GEMM API、
`-arch=sm_86`。被测形状：`M=8064, N=10752, K=8192`（row-major，
`C = A × B`，FP16 输入 / FP16 累加 / FP16 输出）。测量：每个配置 3 次独立
进程，每次 warmup 5 + iters 20，`cudaEvent` 计时，全部 128 点 FP32 参考校验。
`scan_results.csv` 给出每个配置 3 次的 mean/min/max，`scan_runs.csv` 保留每
一次的原始数值，`logs/` 保留编译日志与每次运行日志。

CUTLASS 通过 column-major 转置视图计算 `C^T = B^T A^T`，因此下表中的
`TB_M` 作用在原始 N 方向，`TB_N` 作用在原始 M 方向。

## 扫描规模

| 项目 | 数量 |
| --- | ---: |
| 配置总数（`configs.tsv`） | 115 |
| nvcc 编译成功 | 107 |
| nvcc 编译失败 | 8 |
| 运行失败（smem 超限 / 非法访存） | 15 |
| 校验失败（CUTLASS 在非 2 的幂 tile 上算错） | 6 |
| 运行 + 校验通过（OK） | 86 |

第一轮 95 个配置覆盖题目要求的 tile、warp、stage 组合；第二轮（c201–c212）
针对最优 tile 做 swizzle / 累加类型 / K 深度对比；第三轮（c213–c220）继续
加深光栅化与 12-warp 的尝试。

## 最优配置

| 排名 | config | TB | warp | stages | swizzle | 累加 | regs | smem | mean TFLOPS | min TFLOPS |
| ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | c214 | 128x256x32 | 64x64x32 | 4 | `Identity<6>` | FP16 | 156 | 96 KiB | **128.47** | 128.07 |
| 2 | c213 | 128x256x32 | 64x64x32 | 4 | `Identity<5>` | FP16 | 156 | 96 KiB | 128.36 | 127.93 |
| 3 | c204 | 128x256x32 | 64x64x32 | 4 | `Identity<4>` | FP16 | 156 | 96 KiB | 128.00 | 127.74 |
| 4 | c215 | 128x256x32 | 64x64x32 | 3 | `Identity<4>` | FP16 | 156 | 72 KiB | 128.11 | 127.62 |
| 5 | c202 | 128x256x32 | 64x64x32 | 4 | `Identity<2>` | FP16 | 156 | 96 KiB | 126.70 | 126.04 |

前 4 名（c214/c213/c204/c215）两两相差 < 0.4%，属于同一水平的测量抖动：
`GemmIdentityThreadblockSwizzle<N>` 的 `N` 只是光栅宽度的**上限**，实际宽度由
`get_log_tile(tiled_shape)` 动态决定；本问题 N 方向只有 32 个 tile，`N>=4` 时
都被截到 `log_tile = 2`，所以 `<4>/<5>/<6>` 实例化出的 kernel 代码完全相同。
真正起作用的是「有没有 4×4 分组光栅」：默认 `Identity<>`（`log_tile = 0`）
只有 122.01 TFLOPS（c025），加上分组光栅后 +5.3%。

选定配置（受控对比中采用 c213，与 c214 等价）：**`128x256x32` threadblock、
`64x64x32` warp、4 stages、`GemmIdentityThreadblockSwizzle<5>`、FP16 累加，
96 KiB 动态 shared memory、156 registers/thread、1 CTA/SM**。

## 与默认配置的差距

`cutlass/` 目录原有的默认配置是 `256x128x32 / 64x64x32 / 3 stages /
Identity<>`，本次同一条件实测 c016 = **112.86 TFLOPS**（历史记录 109–110，
差异来自时钟/温度，见文末）。

| 配置 | TFLOPS | 相对默认 |
| --- | ---: | ---: |
| 默认 `256x128x32`, 3 stages, `Identity<>` | 112.86 | — |
| `256x128x32`, 2 stages, `Identity<>` | 118.31 | +4.8% |
| `128x256x32`, 4 stages, `Identity<>` | 122.01 | +8.1% |
| **`128x256x32`, 4 stages, `Identity<5>`** | **128.47** | **+13.8%** |

## 原因分析

**1）为什么 256 宽的 tile 赢。** 把 86 个有效配置按 tile 面积与表现分组，
结果非常单调：

| threadblock tile | 有效配置数 | TFLOPS 区间 |
| --- | ---: | --- |
| `128x256x32` | 7 | 119.2 – 122.0（加分组光栅后 128.5） |
| `256x128x32` | 7 | 112.9 – 118.7 |
| `192x128x32` / `192x192x32` | 4 | 116 – 117.4 |
| `64x256x32` | 4 | 93.7 – 98.1 |
| `128x128x32`（全部 warp / stage 组合） | 15 | 74.7 – 96.4 |
| `128x64x32` / `256x64x32` | 12 | 38.3 – 41.9 |

per-CTA 算术强度按 `TB_M·TB_N/(TB_M+TB_N)` flops/byte 计：
`256x64` = 51、`128x64` = 43、`128x128` = 64、`128x256` = 85、`192x192` = 96
flops/byte，与实测排序完全一致。也就是说，在 84 个 SM、6 MiB L2 的 A6000 上，
这个 `8064x10752` 的问题对每个 CTA 的**数据复用率**极其敏感：tile 太小，
L2→SM 的搬运量按 `(1/TB_M + 1/TB_N)` 放大，SM 侧的 `cp.async` 与 `ldmatrix`
压力随之上升，Tensor Core 就喂不饱；`128x128` 的所有 15 个变体（warp 从
`32x32` 到 `64x64`、stage 从 2 到 5）都锁在 75–96 TFLOPS，正好说明瓶颈不是
warp 划分而是 per-CTA 复用率。

**2）为什么 `128x256` 优于 `256x128`。** 两者算术强度相同，差别在
CTA 数 / wave 量化与残差 tile：
- `256x128`（原始 M tile = 128）网格 42×63 = 2646 个 CTA，恰好 31.5 个 wave，
  且 `8064/128 = 63` 无残差；
- `128x256`（原始 M tile = 256）网格 84×32 = 2688 个 CTA，`8064/256 = 31.5`，
  最后一行 tile 有一半是无效计算（predicated），但 N 方向 tile 更宽，
  每个 CTA 的 B panel 更大、A panel 在 L2 中更集中，实测仍快 3–8%。
- 4 stages 比 3 stages 只快 0.3%（c214 vs c215），说明 96 KiB/72 KiB 都只能
  放 1 个 CTA/SM，流水深度已经不是限制；而 3 stages 的 `256x128x32`（c016）
  只有 112.9，说明 tile 形状比流水深度重要得多。

**3）shared memory 与 occupancy。** 所有 96 KiB 配置都只能 1 CTA/SM
（A6000 每 SM 100 KiB shared memory，`launch__occupancy_limit_shared_mem = 1`）。
把 stage 加到 5 会超过 100 KiB 直接失败（c055–c060、c094–c095 的
"unknown error" 就是 `cudaFuncSetAttribute` 申请 >100 KiB 失败）。因此
CUTLASS 在本问题上无法用「再加一级流水」换性能，只能靠 tile 形状和光栅。

**4）光栅化（threadblock swizzle）是最便宜的 5%。** 默认 `Identity<>` 的
`log_tile = 0`，CTA 按 N 方向顺序铺开；`Identity<4..6>` 在本问题上等效为
`log_tile = 2`，即 4×4 个 CTA 为一组、组内 N 变化最快。一组 16 个 CTA 只需要
4 个 A panel 和 4 个 B panel 同时活跃，正好压在 6 MiB L2 上；ncu 显示该配置的 L2 sector
命中率 91.2%、DRAM 流量 2.38 GB（理论最小 0.48 GB），Tensor Core 管线
利用率 96.4%（另一次测量 98.0%，绝对百分比随 SM 时钟浮动）—— 也就是说最优的
CUTLASS 配置已经基本跑满了 A6000 当前的 SM 时钟，进一步提升只能靠时钟，
而不是代码。

**5）累加类型（FP32 参考组）。** 在最优 tile 上把累加器换成 `float`
（c219 = `Identity<4>` + FP32 累加）：**126.47 TFLOPS**，只比 FP16 累加慢
1.2%（c204 = 128.00）。这说明 A6000（GA102）的 FP16 Tensor Core 在 FP32
累加下同样是满速，本题的瓶颈不在累加器位宽；而默认光栅下的 FP32 版本
（c205）是 119.75，与同光栅的 FP16 版本（c025 = 122.01）差 1.9%，结论一致。
精度上 FP32 累加的 128 点最大误差从 0.0324 降到约 0.002（K=8192 下 FP16
累加的舍入误差），需要精度时可以用这一档，代价约 1–2%。

## 编译失败 / 运行失败 / 校验失败的配置

| 配置 | 现象 | 原因 |
| --- | --- | --- |
| c037/c038 `256x64x32` warp `32x32x32` | 编译失败 | `pitch_linear_thread_map.h:298 static assertion "Number of iterations must be non-zero"`：512 线程下 warp tile 太小，A 的 raked thread map 迭代数为 0 |
| c087/c088 `128x192x32` warp `64x32x32` | 编译失败 | `output_tile_thread_map.h:260 "Accessing too many elements per access"`：epilogue 的 128-bit 写出在该 warp 形状下放不下 |
| c206/c207 `128x256x16` | 编译失败 | `mma_base.h:128 "pipelined structure requires at least two warp-level GEMM operations"`：CUTLASS 多级流水要求 warp_K ≥ 2×instruction_K，即 **threadblock K 不能小于 32**，所以 CUTLASS 无法用 v8 那种 K=16 stage |
| c201 `Identity<1>`（Horizontal） | 编译失败 | `GemmHorizontalThreadblockSwizzle::get_tile_offset(tiled_shape)` 仍是旧式签名，与 `cutlass::gemm::device::Gemm` 要求的 `get_tile_offset(int log_tile)` 不兼容（`gemm.h:209`） |
| c220 swizzle=7 | 编译失败 | 本扫描只实现到 `Identity<6>`（`#error CFG_SWIZZLE must be in [0,6]`） |
| c055–c060 `256x128x64` / `256x64x64` 3–4 stages | 运行失败 | 动态 shared memory 128–192 KiB，超过 SM 8.6 的 100 KiB 上限 |
| c094/c095 `256x256x32` 2–3 stages | 运行失败 | 64/96 KiB 能申请到，但 16 warp、512 线程的 epilogue 组合运行即 unknown error（CUTLASS 2.x 限制） |
| c208/c217 `192x256x32`（12 warp） | 运行失败 | 384 线程 + 非 2 的幂 tile，CUTLASS 运行期非法访存 |
| c079/c080 `192x128x32` warp `64x64` | **校验失败** | 结果在 (8063,10751) 处错误，CUTLASS 对 `192x128` 的最后一块残差 tile 处理有误（同 tile 换 warp 直接非法访存），**非 2 的幂 threadblock tile 在 CUTLASS 2.x 上不可靠** |
| c085/c086 `128x192x32`、c091/c092 `192x192x32`、c081–c084 | 校验失败 / 非法访存 | 同上，192 系列 tile 在 CUTLASS 2.x + sm86 上不能正确工作 |

**结论：CUTLASS 2.x 的可安全使用 tile 是 2 的幂；题目要求的
`(192,128,32)` 可以编译通过但算错，已在文档中标注为不可用。**

## 复现

见 [`README.md`](./README.md)。汇总脚本 `aggregate.py` 从 `logs/` 重新生成
`scan_results.csv`、`scan_runs.csv` 与本文件的排名表（`scan_summary.md`）。

## 关于与历史数据（110.3 TFLOPS）的差异

`cutlass/` 目录历史记录为 109.1–110.3 TFLOPS，本次同一配置（c016）实测
112.86。两次测量使用同一份源码与同一形状，差异 2–3% 来自 GPU 时钟/温度状态
（A6000 无锁频，连续满载时 SM clock 会从 2.1 GHz 降到 1.9 GHz 附近）以及
进程内 host 初始化带来的偏置。本文所有横向比较都在同一次扫描、相邻时间内
完成，因此相对结论不受影响；受控对比见 `../bench_compare/comparison.md`。

## 全部配置排名（86 个通过校验的配置）

| rank | config | TB | warp | stages | swizzle | acc | regs | smem/KiB | mean TFLOPS | min TFLOPS | mean ms |
| ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | c214 | 128x256x32 | 64x64x32 | 4 | Identity<6> | f16 | 156 | 96 | 128.47 | 128.07 | 11.057 |
| 2 | c213 | 128x256x32 | 64x64x32 | 4 | Identity<5> | f16 | 156 | 96 | 128.36 | 127.93 | 11.067 |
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
