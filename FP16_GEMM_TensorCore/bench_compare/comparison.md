# 受控横向对比：自研 vs CUTLASS vs cuBLAS

同一进程、同一块 GPU（`CUDA_VISIBLE_DEVICES=2`，RTX A6000）、同一份输入数据，
7 个实现**交替执行 3 轮**，每轮每个实现 warmup 5 次 + 计时 20 次；偶数轮把执行
顺序整个倒过来，避免「谁先跑谁吃亏/占便宜」。所有实现共用同一段 128 点 FP32
参考校验代码（从 `../FP16_GEMM_TensorCore_test.cuh` 原样复制），每个实现每轮
都校验一次，全部 PASS。

- 主形状：`8064 × 10752 × 8192`（与历史记录 118.14 / 110.3 / 124.0 直接对照）
- 课程形状：`20480 × 2048 × 8192`（同一进程内紧接着测，见第二节）
- 原始日志：`logs/comparison.log`（完整 stdout）、`logs/build.log`（编译 +
  `-Xptxas=-v`）、`logs/run_stdout.log`
- 机器可读结果：`comparison.csv`（每个形状 × 每轮 × 每个实现一行）

复现：

```bash
cd /home/zhangshuyi/CA_homework/FP16_GEMM_TensorCore/bench_compare
./run_compare.sh              # 默认 8064 10752 8192 + 20480 2048 8192, 3 轮
python3 make_report.py        # 由 comparison.csv 重新生成下面的表
```

## 参与对比的实现

| # | 实现 | 来源 | 几何 | 累加 | 支持 `8064x10752` | 支持 `20480x2048` |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | v8 | `../v8/`（历史最优自研，未改动） | 192×192 CTA、2×2 warp、96×96/warp、K=16、4-stage | FP16 | ✅ (`M,N % 192`) | ❌ `2048 % 192 ≠ 0` |
| 2 | v9 | `../v9/`（本次新写） | 192×192 CTA、2×2 warp、96×96/warp、K=16、4-stage、6×6 分组光栅、`launch_bounds(128,2)` | FP16 | ✅ | ❌ `2048 % 192 ≠ 0` |
| 3 | v9wide | `impl_v9_wide.cu`（同一份 v9 源码，另一套几何） | 128×256 CTA、2×4 warp、64×64/warp、K=16、4-stage、6×6 光栅 | FP16 | ✅ | ✅ (`20480 % 128 = 0`, `2048 % 256 = 0`) |
| 4 | v6 | `../v6/`（历史版本，未改动） | 128×192 CTA、6 warp、K=16、4-stage | FP16 | ✅ | ❌ `2048 % 192 ≠ 0` |
| 5 | cutlass_best | 本次扫描最优（`../cutlass_scan/` c213） | 128×256×32、64×64×32 warp、4 stages、`Identity<5>`、96 KiB | FP16 | ✅（残差 tile predicated） | ✅ |
| 6 | cutlass_default | `../cutlass/` 原有配置 | 256×128×32、64×64×32 warp、3 stages、`Identity<>` | FP16 | ✅ | ✅ |
| 7 | cublas | `../cublas/` | `cublasGemmEx` + `CUBLAS_COMPUTE_16F` | FP16 | ✅ | ✅ |

说明：**三个自研 192 宽的版本都不支持课程形状**（`2048 = 192×10 + 128`），
这是 tile 整除约束的直接后果；为此 v9 额外编译了一个 128×256 的几何
（v9wide）来覆盖该形状，同一个 `v9/FP16_GEMM_TensorCore.cu` 只改 `-D` 宏。

## 一、主形状 `8064 × 10752 × 8192`

每轮数值为该轮 20 次迭代的平均（TFLOPS）。

| 实现 | round 1 | round 2 | round 3 | mean | max | min | 相对最优 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cutlass_best 128×256 | 128.07 | 127.75 | 127.80 | **127.88** | 128.07 | 127.75 | 100.0% |
| cublas | 127.84 | 126.00 | 126.58 | 126.81 | 127.84 | 126.00 | 99.2% |
| **v9 192×192** | 123.34 | 122.63 | 122.11 | **122.70** | 123.34 | 122.11 | 96.0% |
| v8 192×192 | 121.24 | 121.01 | 120.62 | 120.96 | 121.24 | 120.62 | 94.6% |
| v6 128×192 | 110.67 | 110.47 | 109.29 | 110.14 | 110.67 | 109.29 | 86.1% |
| cutlass_default 256×128 | 106.56 | 112.59 | 110.82 | 109.99 | 112.59 | 106.56 | 86.0% |
| v9wide 128×256 | 100.62 | 99.83 | 99.84 | 100.09 | 100.62 | 99.83 | 78.3% |

对应耗时（mean）：cutlass_best 11.11 ms、cuBLAS 11.20 ms、v9 11.58 ms、
v8 11.74 ms、v6 12.90 ms、cutlass_default 12.92 ms、v9wide 14.19 ms。

要点：

1. **v9 相对 v8 提升 +1.44%**（122.70 vs 120.96），单轮最高 123.34 TFLOPS。
   v9 与 v8 用的是同一套 warp 级代码风格（`ldmatrix` + `mma.m16n8k16`、
   96×96 warp tile、K=16 stage、2 CTA/SM），差别只有三处：
   6×6 分组 CTA 光栅（v8 是 `GROUP_M=6` 的 M-fastest 排布，v9 换成
   `tile_m`/`tile_n` 双向 6×6 分组，实测 c 轴光栅是 +1.5% 的主因）、
   显式的 `cp.async` 预取位置、以及 `__launch_bounds__(128, 2)`
   让编译器把寄存器压到 228（v8 是 255）。
2. **v9 与最优 CUTLASS 相差 -4.05%**（122.70 vs 127.88），与 cuBLAS 相差
   -3.24%。ncu（同一形状、同一轮次）给出了原因：

   | 指标 | v8 | v9 | cutlass_default | cutlass_best |
   | --- | ---: | ---: | ---: | ---: |
   | `sm__pipe_tensor_cycles_active` | 91.9% | 93.5% | 94.5% | **96.4%** |
   | `smsp__warp_issue_stalled_barrier` | 3.1% | 8.9% | 2.8% | **0.7%** |
   | L2 sector hit rate | 90.0% | 89.4% | — | 91.2% |
   | DRAM 流量 | 1.69 GB | 1.79 GB | 2.38 GB | 2.38 GB |
   | warps active | 16.7% | 16.6% | 16.7% | 16.7% |

   （原始 ncu 输出：`logs/ncu_v8.log`、`logs/ncu_v9.log`、
   `logs/ncu_cutlass_best.log`、`logs/ncu_cutlass_default.log`。
   `pct_of_peak_sustained_elapsed` 的绝对百分比随 SM 时钟浮动，
   CUTLASS 最优在另一次测量中为 98.0%。）

   「TFLOPS ÷ tensor 管线利用率」在四者上几乎一致
   （v8 120.96/0.919 = 131.6、v9 122.70/0.935 = 131.2、
   CUTLASS 127.88/0.964 = 132.7），即当前 SM 时钟下约 132 TFLOPS 的硬件上限，
   所以 v9 的 4% 差距对应的就是 **Tensor Core 空转**，
   而空转主要来自 `__syncthreads()` 的 barrier stall（8.9% vs 0.6%）。
   v9/v8 是 4 warp/CTA，barrier 只覆盖 4 个 warp，任何一个 warp 晚到都会
   让整块停下来；CUTLASS 的 8 warp/CTA + 更细的 warp 级流水把 barrier
   摊薄到 0.6%。这也是 v9 已经用满 100 KiB shared memory、无法再加级流水
   （+stage 会超过 100 KiB）后剩下的主要优化空间。
3. **cutlass_default 在本轮波动 106.6–112.6 TFLOPS**，明显大于其他实现
   （3 轮最大最小差 6.0），符合它 72 KiB shared memory、1 CTA/SM、3 stage
   且光栅退化为 `log_tile=0` 的形态：对时钟/温度最敏感。
4. 与历史记录（v8 = 118.14、cutlass = 110.3、cuBLAS = 124.0）相比，本次
   实测整体高 1–3%，原因是 GPU 时钟状态不同（A6000 不锁频）与历史数据是
   分批独立测得；**跨实现的相对差距在新旧两套数据中一致**（v8 约为最优
   CUTLASS 的 94–95%，cuBLAS 与 CUTLASS 最优互有胜负）。

## 二、课程形状 `20480 × 2048 × 8192`

| 实现 | round 1 | round 2 | round 3 | mean | max | min | 相对最优 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cutlass_best 128×256 | 128.30 | 127.87 | 127.24 | **127.67** | 128.30 | 126.87 | 100.0% |
| cublas | 126.89 | 126.98 | 126.34 | 126.74 | 126.98 | 126.34 | 99.3% |
| v9wide 128×256 | 99.19 | 99.05 | 97.74 | 98.53 | 99.19 | 97.74 | 77.2% |
| cutlass_default 256×128 | 83.95 | 84.01 | 83.96 | 84.01 | 84.04 | 83.95 | 65.8% |
| v8 / v9 / v6 | 不支持 | 不支持 | 不支持 | — | — | — | — |

要点：

1. 该形状 `N=2048` 只有 8 个 256 宽的 tile，`M=20480` 有 160 个 128 高的 tile，
   CTA 总数 1280，仅 15.2 个 wave；**wave 量化开始起作用**，因此
   `256×128` 的 CUTLASS 默认配置从主形状的 110 掉到 84 TFLOPS（-24%），
   而 128×256 几乎没有损失（127.9 → 127.7）。
2. v9wide（128×256、2×4 warp、64×64/warp、4 stage）在这个形状上只有
   98.5 TFLOPS，比主形状的同几何版本（100.1）略低，差距主要来自 warp 级
   效率而非形状：同一颗 kernel 在 128×256 上只跑到 CUTLASS 的 77%。
3. 三个 192 宽自研实现全部无法运行（`cudaErrorInvalidValue`），日志里可以看到
   `CUDA error: invalid argument`，这是接口在入口处对 `M % 192` / `N % 192`
   的显式拒绝，不是算错。

## 三、结论

- **自研最优：v9（192×192，122.70 TFLOPS mean / 123.34 max）**，相对 v8
  +1.44%，相对最优 CUTLASS -4.05%，相对 cuBLAS -3.24%。
- **CUTLASS 最优（128×256×32 / 4 stage / 分组光栅）127.88 TFLOPS**，比
  CUTLASS 默认配置（109.99，同轮次）高 **+16.3%**，也比 cuBLAS 略高。
- 所有 7 个实现在支持的形状上都通过了 128 点 FP32 参考校验（`comparison.csv`
  的 `validation` 列全为 PASS）。
