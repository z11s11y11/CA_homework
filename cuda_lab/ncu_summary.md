# NCU 采集汇总（CUDA Part 选做）

## 采集环境与命令

- GPU：NVIDIA RTX A6000（GA102，SM 8.6），仅使用 GPU 0（`CUDA_VISIBLE_DEVICES=0`）
- Nsight Compute：`/usr/local/cuda/bin/ncu`，**实际版本 2025.1.0.0**（build 352377）

```bash
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
export TMPDIR=$PWD/ncu_tmp          # 规避 /tmp/nsight-compute-lock 被其他用户占用

ncu --clock-control none \
    --kernel-name regex:gemm --launch-count 1 \
    --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
    --csv ./v1_naive -m 20480 -n 2048 -k 8192  > ncu_v1_raw.txt
ncu --clock-control none \
    --kernel-name regex:gemm --launch-count 1 \
    --section SpeedOfLight --section Occupancy \
    --csv ./v2_shared -m 20480 -n 2048 -k 8192  > ncu_v2_raw.txt
ncu --clock-control none \
    --kernel-name regex:gemm --launch-count 1 \
    --section SpeedOfLight --section Occupancy --section MemoryWorkloadAnalysis \
    --csv ./v4_prefetch -m 20480 -n 2048 -k 8192 > ncu_v4_raw.txt
```

> 说明：
> - 未加 `--clock-control base`（无权限锁频），故 Profile 时的 SM 频率是驱动实际运行频率（1.638 / 1.904 / 1.784 GHz），
>   与被测 kernel 的墙钟耗时（315.98 / 292.28 / 36.20 ms）会和 `result.log` 中 cudaEvent 的平均值（320.36 / 290.08 / 39.01 ms）有 1%~3% 的差别，属正常。
> - v2 只采集了 SpeedOfLight + Occupancy，因此下表中 v2 的 L1/L2 命中率为"未采集"。
> - 原始 CSV 已保存：`ncu_v1_raw.txt`、`ncu_v2_raw.txt`、`ncu_v4_raw.txt`，解析脚本 `parse_ncu.py`。

## 关键指标表（真实采集值）

| 指标 | v1_naive | v2_shared | v4_prefetch |
|---|---|---|---|
| Duration (ms) | 315.982 | 292.276 | 36.203 |
| Compute (SM) Throughput (%) | **98.82** | 68.86 | 55.52 |
| L1/TEX Cache Throughput (%) | **98.86** | 68.92 | **71.42** |
| L2 Cache Throughput (%) | 22.93 | 10.61 | 24.00 |
| DRAM Throughput (%) | 37.87 | 15.99 | 11.43 |
| DRAM 吞吐（NCU 直读） | 276.08 GB/s | 未采集 | 83.32 GB/s |
| L1/TEX Hit Rate (%) | 87.42 | 未采集 | 4.45 |
| L2 Hit Rate (%) | 49.53 | 未采集 | 87.48 |
| Achieved Occupancy (%) | 99.87 | 66.66 | **16.66** |
| Theoretical Occupancy (%) | 100.00 | 66.67 | 16.67 |
| Achieved Active Warps / SM | 47.94 | 32.00 | 8.00 |
| Block Limit — Registers | 6 | 1 | **1** |
| Block Limit — Shared Mem | 8 | 1 | **1** |
| Block Limit — Warps | 6 | 1 | 6 |
| SM Frequency (GHz) | 1.638 | 1.904 | 1.784 |
| Elapsed Cycles | 518,741,517 | 556,844,037 | 64,693,276 |

由 `DRAM 吞吐 × Duration` 反推的 DRAM 实际流量（估算，用于说明数据复用效果，理论最小值为 A+B+C ≈ 0.9 GB）：

| 版本 | DRAM 流量（估算） | 相对理论最小值的放大倍数 |
|---|---|---|
| v1_naive | 276.08 GB/s × 0.3160 s ≈ **87 GB** | ≈ 97× |
| v2_shared | ≈ 729 GB/s × 15.99% × 0.2923 s ≈ **34 GB** | ≈ 38× |
| v4_prefetch | 83.32 GB/s × 0.0362 s ≈ **3.0 GB** | ≈ 3.4× |

（729 GB/s 为 NCU 报出的 DRAM 峰值带宽，由 v1 的 276.08 GB/s ÷ 37.87% 反算得到，三处自洽。）

## NCU 给出的 SOL 判定（原文摘录）

**v1_naive**
> This workload is utilizing greater than 80.0% of the available compute or memory performance of the device.
> To further improve performance, work will likely need to be shifted from the most utilized to another unit.

**v2_shared**
> Compute and Memory are well-balanced: To reduce runtime, both computation and memory traffic must be reduced.

**v4_prefetch**
> Memory is more heavily utilized than Compute: Look at the Memory Workload Analysis section to identify the L1 bottleneck.
> Check memory replay (coalescing) metrics to make sure you're efficiently utilizing the bytes transferred.

## 瓶颈分析结论

### v1_naive：L1/TEX 带宽（访存指令/扇区）瓶颈，不是 HBM 瓶颈

- `L1/TEX Cache Throughput = 98.86%`、`Compute (SM) Throughput = 98.82%`，两条曲线同时顶到 ~99%，SOL 判定为"已达硬件上限"。
- 但 DRAM 只有 37.87%，说明**瓶颈不在显存，而在"访存请求的数量/扇区数"**：`B[k*N+col]` 是列访问，一个 warp 的 32 个线程跨 32 个不同的行，每次 load 产生 32 个独立 sector（32 B），而有用的只有 4 B → 单次访存的效率约 1/8。v1 的 L1 命中率 87.42%（相邻 block 命中了同一批 cache line），所以 HBM 只搬了 87 GB，但 L1 的 LSU 管道被打满。
- Occupancy 99.87%（48 warps/SM，100%），说明**不是占用率不足**，纯粹是每 FLOP 的访存开销过大。
- 结论：v1 的 2.15 TFLOPS 只有峰值的 5.5%，SM 的 "98.8% 利用率" 是**管道占用率**而非有效算力，二者不可混淆。

### v2_shared：瓶颈从"全局访存"转成"LSU 指令数 + 同步 + 占用率"

- 共享内存确实起作用：DRAM 流量从 87 GB 降到约 34 GB（DRAM% 37.87 → 15.99），L2 压力也降了一半（22.93% → 10.61%）。
- 但耗时只从 320 ms 降到 290 ms（1.10×）：因为 1024 线程/block 使 `Block Limit Warps = 1`、`Block Limit Registers = 1`，SM 上只能驻留 1 个 block，理论占用率被压到 66.67%（32 warps/SM），且每 16 次 FMA 就要 2 次 `__syncthreads()`。
- 更关键的是 **LSU 指令数没变**：每个线程仍是"1 次 FMA 需要 2 次共享内存 load"（1:2），共享内存访问同样走 L1/LSU 管道（L1/TEX 68.92%），所以只是把 L1 压力从 98.9% 降到 68.9%，并未减少访存指令。
- 结果：Compute 68.86% 与 Memory 68.92% 都不饱和 → SOL 判为 "well-balanced"，实际是**延迟受限**（访存延迟 + 同步等待无法被 32 warp 完全隐藏）。
- 结论：**只加共享内存、不提高每线程计算密度，收益有限**。这就是 v3 的必要性。

### v4_prefetch：L1/共享内存带宽受限 + 占用率偏低（16.7%）

- `L1/TEX Cache Throughput = 71.42%` 是最高的管道，`Compute = 55.52%`，`DRAM = 11.43%`，`L2 Hit Rate = 87.48%` → 数据复用已经做得很好（DRAM 流量仅 3.0 GB，接近理论最小值 0.9 GB 的 3.4 倍），**已经不是显存带宽问题**。
- 剩下的瓶颈是**共享内存（走 L1/LSU 管道）的读写带宽**：内层循环每个 k 需要 8+8 次 LDS（标量）才能喂 64 次 FMA，且 B 片段按 `tx*8+j` 访问有 4-way bank conflict。
- `Achieved Occupancy = 16.66%`（8 warps/SM，仅 1 个 block/SM），受**寄存器**（8×8 累加器 + 预取寄存器，`Block Limit Registers = 1`）与**32 KB 双缓冲共享内存**（`Block Limit Shared Mem = 1`）双重限制；每调度器只有 2 个 warp，靠增加 block 数掩盖延迟的空间很小。
- 后续可优化方向（本次未实现）：把 A 在共享内存中转置为 `As[k][m]` 并用 `float4` 做 LDS.128、对 Bs 做 swizzle 消除 bank conflict、把 BK 提到 32 并用 `cp.async`（`__pipeline_memcpy_async`）把预取从寄存器搬到硬件异步拷贝，从而腾出寄存器、提高 occupancy。

## 备注：采集过程中遇到的问题

1. `ncu` 首次运行报 `Failed to open/create lock file /tmp/nsight-compute-lock` + `InterprocessLockFailed`：
   该锁文件属于其他用户（`gcb`，mode 666），在多用户共享机上无法使用。
   解决办法：`export TMPDIR=$PWD/ncu_tmp`，让 ncu 把锁文件放到自己的工作目录，之后三份采集均成功。
2. 未加 `--clock-control base`：普通用户无锁频权限，直接放弃锁频（默认 `--clock-control none`），
   代价是 SM 频率随负载浮动，Profile 的 Duration 与 cudaEvent 计时略有差异（已在上面说明）。
