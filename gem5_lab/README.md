# GEM5 Part —— x86 SE 模式下的 GEMM 优化

《高等计算机系统结构》2026 课程实验 GEM5 部分。目标：在 gem5 的 **x86 SE（System-call
Emulation）** 模式下运行 GEMM（`C = A × B`，**M=128, N=128, K=80, FP32**），先测
Baseline，再用**软件优化**与**硬件（缓存）优化**各至少一种手段加速，并用 gem5 的
统计量（计算时间、IPC、Cache 命中率、DRAM 流量）评估效果。

## 目录结构

```
gem5_lab/
├── src/                        # 被测 C 程序（同一份 gemm_common.h）
│   ├── gemm_common.h           # 确定性数据生成 + 统一结果输出
│   ├── gemm_baseline.c         # Baseline：i-j-k 三重循环
│   ├── gemm_looporder.c        # 软件优化一：循环重排 i-k-j + 行累加器
│   └── gemm_blocked.c          # 软件优化二：B 转置 + 矩阵分块 + 寄存器分块
├── configs/
│   └── run_gemm.py             # gem5 SE 配置：可配 L1/L2/L3、替换策略、CPU 模型
├── scripts/
│   ├── build.sh                # 编译 x86 静态可执行文件 + 交叉验证 checksum
│   ├── run_sweep.sh            # 一键跑完全部实验
│   └── collect.py              # 从 stats.txt 抽取指标生成 CSV/JSON
├── bin/                        # 编译产物（不提交）
└── results/                    # 每个 run 一个目录：stats.txt / config.ini / *.log
```

## 快速开始

在仓库根目录（与 `gem-5/` 同级）执行：

```bash
# 0) 先确保 gem5 已编译（build/ALL/gem5.opt）
ls gem-5/build/ALL/gem5.opt

# 1) 编译被测程序并交叉验证正确性
bash gem5_lab/scripts/build.sh

# 2) 跑完所有实验（约 20 分钟）
bash gem5_lab/scripts/run_sweep.sh

# 3) 只看汇总
python3 gem5_lab/scripts/collect.py gem5_lab/results
```

单次运行示例：

```bash
gem-5/build/ALL/gem5.opt --outdir=gem5_lab/results/demo \
    gem5_lab/configs/run_gemm.py \
    --binary gem5_lab/bin/gemm_blocked \
    --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB \
    --l2_rp RRIP
```

## 正确性验证方式

三个版本对每个输出元素都沿 `k = 0..K-1` 递增累加（float），因此浮点结果**逐位相同**。
程序打印 `checksum`，`build.sh` 先在宿主机原生运行得到参考值，`run_sweep.sh` 再把
gem5 模拟输出的 checksum 与参考值逐字符比对。三者在原生与 gem5 下均一致，说明
gem5 模拟的功能正确。

## 编译选项说明

被测程序统一用：

```
gcc -O2 -fno-tree-vectorize -static
```

`-static` 是 gem5 SE 模式的要求；`-fno-tree-vectorize` 是刻意关闭自动向量化，
使三个版本的差异只来自**循环顺序 / 数据布局 / 分块**造成的访存行为，而不会被
编译器自动向量化掩盖。若允许向量化，结论方向一致但幅度会变小。

## 实验设计

| 组 | 目的 | 变量 |
| --- | --- | --- |
| A | 缓存层次的作用 | 无 cache → L1+L2 → L1+L2+L3 → 更大容量 |
| B | 软件优化 | baseline / looporder / blocked（缓存层次固定） |
| C | 替换策略 | LRU / Random / RRIP / BRRIP / FIFO（L2、L3 同时切换） |
| D | L1D 容量与相联度 | 8/16/32/64/128 KiB，assoc 1/2/8 |
| E | 处理器结构（选做） | TimingSimple（顺序）vs O3（乱序） |
| F | 软硬结合 | 最优软件实现 + 最优缓存层次 |

## 指标说明

`scripts/collect.py` 从 `stats.txt` 抽取：

- `simSeconds` / `system.cpu.numCycles`：模拟时间 / 周期数
- `system.cpu.ipc` / `cpi`：每周期指令数 / 每指令周期数
- `system.cpu.dcache.overallHits|Misses::total`：L1D 命中/缺失（命中率自行计算）
- `system.l2cache.*` / `system.l3cache.*`：L2/L3 命中率
- `system.mem_ctrl.dram.numReads::total`：DRAM 读请求数
- `GFLOPS = 2·M·N·K / simSeconds / 1e9`

> 注意：gem5 的 `simSeconds` 是**模拟时间**，不是宿主机墙钟时间；GEMM 只有
> 128×128×80，所以 GFLOPS 数值很小，重点是相对比较。
