# v9：把 v8 的几何参数化，并扫描出更好的 CTA 光栅

v9 是本次新写的版本。目标是以 v8（192×192 CTA、96×96/warp、K=16、4 级
`cp.async`、118.14 TFLOPS）为起点，在**不改 v8** 的前提下重写一份可参数化的
kernel，把几何、流水深度、CTA 光栅都变成编译期参数，然后扫描出更好的组合。

结果：**v9 最终配置 122.70 TFLOPS（3 轮受控对比的 mean，单轮最高 123.34）**，
比 v8 快 **+1.44%**，比 cuBLAS 慢 3.2%，比扫描出的最优 CUTLASS（127.88）慢
4.05%。受控对比见 [`../bench_compare/comparison.md`](../bench_compare/comparison.md)。

## 最终配置（`config.h`）

| 参数 | 值 |
| --- | --- |
| threadblock tile | 192 × 192 × 16 |
| warp grid | 2 × 2（每 warp 96 × 96，4 warp/CTA，128 线程） |
| `cp.async` stages | 4 |
| shared memory | 48 KiB（A 4×192×16 + B 4×192×16 half，XOR swizzle，无 padding） |
| CTA 光栅 | 6 × 6 分组、组内 M 变化最快（`V9_RASTER_GROUP=6`, `V9_RASTER_ORDER=1`） |
| 寄存器 | **228 / thread，0 spill**（`-Xptxas=-v`），`__launch_bounds__(128, 2)` |
| occupancy | 2 CTA/SM = 8 warp/SM（register 与 shared memory 都恰好允许 2 个） |
| 尺寸约束 | `M % 192 == 0`、`N % 192 == 0`、`K % 16 == 0` |

`K=8192`、`M=8064`、`N=10752` 时网格为 42 × 56 CTA，恰好 28 个 wave。

## 与 v8 的差异

1. **CTA 光栅换成双向 6×6 分组**：v8 是 `GROUP_M=6` 的「M 方向连续 6 个 tile
   再换 N」，v9 把物理 CTA id 重排成 6×6 的块、块内 M 最快，再配合
   `grid.x = tiles_m * G` 的网格整形（与 CUTLASS
   `GemmIdentityThreadblockSwizzle` 同构）。在 v9 上扫描 G = 2/3/4/5/6/8 与
   两种组内顺序，最好的是 G=6 + M-fastest（123.05），最差的是 G=4 +
   N-fastest（112.4），相差 9.5%——光栅是这份 kernel 里最便宜的性能来源。
2. **流水结构**：v9 把 `cp.async` 的提交放在 barrier 之后、MMA 之前，让拷贝
   有完整的 `stages-1` 步提前量；A/B fragment 可选双缓冲
   （`V9_FRAG_BUFFERS`，最终配置为 1，因为 96×96 warp 的累加器已占 144 个
   寄存器，双缓冲会超出 255）。
3. **显式 `__launch_bounds__(threads, 2)`**：让 ptxas 把寄存器压到 228，
   保证 2 CTA/SM；v8 是 255 寄存器 + 隐式 2 CTA。
4. **几何/流水全部宏参数化**（`V9_CTA_M/N/K`、`V9_WARPS_M/N`、`V9_STAGES`、
   `V9_RASTER_GROUP/ORDER`、`V9_MIN_BLOCKS`、`V9_FRAG_BUFFERS`），同一份源码
   可以编译出 128×256（v9wide，用于 20480×2048×8192）等其它几何。

## 参数扫描（`variants.tsv`，44 个变体，主形状，3 次重复取 mean）

| config | CTA | warps | K/stage | stages | 光栅 | regs | mean TFLOPS |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: |
| **k03（最终）** | 192×192 | 2×2 (96×96) | 16 | 4 | 6/1 | 228 | **123.05** |
| j01 | 192×192 | 2×2 (96×96) | 16 | 4 | 4/1 | 228 | 122.05 |
| k02 | 192×192 | 2×2 (96×96) | 16 | 4 | 5/1 | 228 | 121.84 |
| k01 | 192×192 | 2×2 (96×96) | 16 | 4 | 3/1 | 228 | 121.49 |
| j03 | 192×192 | 2×2 (96×96) | 16 | 4 | 8/1 | 228 | 121.07 |
| j06 | 192×192 | 2×2 (96×96) | 32 | 2 | 4/1 | 228 | 120.87 |
| j08 | 192×192 | 2×2 (96×96) | 16 | 3 | 4/1 | 231 | 120.10 |
| j02 | 192×192 | 2×2 (96×96) | 16 | 4 | 2/1 | 228 | 119.41 |
| j07 | 128×192 | 2×2 (64×96) | 16 | 4 | 4/1 | 181 | 114.14 |
| j04 | 192×192 | 2×2 (96×96) | 16 | 4 | 4/0 | 228 | 112.42 |
| k04 | 192×192 | 4×2 (48×96) | 16 | 4 | 4/1 | 128 | 102.45 |
| k05 | 192×192 | 2×4 (96×48) | 16 | 4 | 4/1 | 128 | 102.43 |
| h01 | 192×192 | 3×2 (64×96) | 16 | 4 | 4/1 | 166 | 100.55 |
| g15 | 192×256 | 3×4 (64×64) | 32 | 3 | 4/1 | 157 | 105.32 |
| h08 | 128×256 | 2×4 (64×64) | 32 | 2 | 4/1 | 128 | 101.91 |
| h05 | 128×128 | 2×4 (64×32) | 32 | 3 | 4/1 | 120 | 102.41 |
| g01 | 128×256 | 2×4 (64×64) | 32 | 3 | 4/1 | 159 | 92.00 |
| g09 | 192×192 | 3×2 (64×96) | 32 | 3 | 4/1 | 193 | 83.45 |
| i03 | 128×256 | 2×4 (64×64) | 64 | 2 | 4/1 | 164 | 85.77 |
| j05 | 192×192 | 2×2 (96×96) | 16 | 5 | 4/1 | 231 | 91.01 |
| i06 | 192×256 | 3×4 | 32 | 4 | 4/1 | — | 编译失败（112 KiB > 100 KiB 上限） |

`j*`/`k*` 行为最终一轮（`V9_FRAG_BUFFERS=1`）；`g*`/`h*`/`i*` 为前几轮结果，
用于确立「大 warp tile + 2 CTA/SM + 深流水」的方向。

完整数据：`sweep_results.csv`（每个变体 3 次 mean/min/max、寄存器、spill、
校验结果）、`logs/`（每个变体的编译日志与 3 次运行日志）。

## 观察与结论

- **warp 级 tile 越大越好**：96×96（每 K=16 步 6+6 条 `ldmatrix.x4` 配 72 条
  `mma`）明显优于 64×64（4+4 配 32），在同样的 8 warp/SM 下差 20% 以上
  （g15 105 vs k03 123）。这说明瓶颈是每 warp 的 `ldmatrix`/`mma` 比例，
  而不是共享内存带宽（ncu 的 `bank_conflicts` 计数为 0）。
- **occupancy 必须是 2 CTA/SM**：把同样几何的 5 级流水（60 KiB，只能 1 CTA/SM）
  跑出来只有 91.0 TFLOPS，比 4 级流水低 26%（j05 vs k03）。48 KiB 是这块
  GPU 的甜点（2 × 48 KiB = 96 KiB ≤ 100 KiB）。
- **光栅是最大的杠杆**：同一 kernel 换光栅从 112.4 到 123.1，差别 9.5%；
  组内 M-fastest 一致优于 N-fastest（+8.6%）。
- **K=32/K=64 并没有更好**：K=32 + 2 stage（j06 = 120.9）接近 K=16 + 4 stage，
  但 K=64 + 2 stage（i03 = 85.8）明显变差，因为同等 shared memory 下流水
  变浅、barrier 变少但无法掩盖延迟。

## 没能继续缩小与 CUTLASS 的差距（4%）的原因

ncu（同形状同轮次，见 `../bench_compare/comparison.md`）：

| 指标 | v9 | v8 | CUTLASS 最优 |
| --- | ---: | ---: | ---: |
| `sm__pipe_tensor_cycles_active` | 93.5% | 91.9% | **96.4%** |
| `smsp__warp_issue_stalled_barrier` | 8.9% | 3.1% | **0.7%** |
| L2 sector hit | 89.4% | 90.0% | 91.2% |
| DRAM 流量 | 1.79 GB | 1.69 GB | 2.38 GB |
| warps active | 16.63% | 16.65% | 16.66% |

原始输出：`../bench_compare/logs/ncu_v9.log`、`ncu_v8.log`、
`ncu_cutlass_best.log`。「TFLOPS ÷ tensor 利用率」在 v9 上是
122.70/0.935 = 131.2、在 CUTLASS 上是 127.88/0.964 = 132.7，即当前 SM 时钟
下约 132 TFLOPS 的硬件上限，所以剩下的差距就是 Tensor Core 空转，来源是
`__syncthreads()` 的 barrier stall（8.9% vs 0.7%）。v9/v8 是 4 warp/CTA，
一个 warp 晚到就会让整个 CTA 停在 barrier；CUTLASS 用 8 warp/CTA + 更细的
warp 级流水把 barrier 摊薄。要再进一步需要把 CTA 扩到 8 warp
（192×192 上每 warp 48×96，实测 k04 = 102，因为 warp tile 变小、`ldmatrix`
比例变差）或换成两个卷积式的 warp 级流水，本次时间盒内没有做到。

## 运行

```bash
./FP16_GEMM_TensorCore_run.sh 8064 10752 8192 5 20
```

参数扫描：

```bash
./sweep.sh compile   # 并行编译 variants.tsv 的全部变体
./sweep.sh run       # 串行跑 3 次并汇总成 sweep_results.csv
```

支持形状：`M % 192 == 0`、`N % 192 == 0`、`K % 16 == 0`。
`20480×2048×8192` 不满足 `N % 192`，v9 在该形状上返回 `cudaErrorInvalidValue`；
同一源码用 `-DV9_CTA_M=128 -DV9_CTA_N=256 ...` 编译出的 128×256 变体
（`../bench_compare/impl_v9_wide.cu`）可以跑该形状，实测 98.53 TFLOPS。

## 开发过程中修复的一个真实 bug

第一版 `b_tile` 用 `kNTiles`（n8 累加器数量）而不是 `kNWarpBlocks`
（16 列 B 块数量）来索引 B 的 shared memory tile，导致所有变体
`illegal memory access`；修正后全部通过 128 点校验。记录在此说明
`mma.m16n8k16` + `ldmatrix.x4.trans` 的 B 索引必须按 16 列块计算。
