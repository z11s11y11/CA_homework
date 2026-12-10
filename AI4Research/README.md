# AI4Research — 通用 GPU 算子优化 Skill 与双算子验证

《高等计算机体系结构》2026 大作业 AI for Research Part（必做部分）。

本目录包含一个**可移植、算子无关**的 GPU 算子优化 Skill（`skill/`），以及用
**同一版本 Skill** 对两个算子完成的端到端优化验证：

- **GEMM** `C = A × B`，FP32，M=N=K=4096 → **8.03x**（63.42 ms → 7.89 ms）
- **CONV2D** `Y = Conv2D(X, W)`，NCHW FP32，N8 C64 H64 W64 K64 R3 S3 s1 p1
  → **9.10x**（1.551 ms → 0.170 ms）

两个算子的全部 10 个 kernel 版本都通过 CPU 双精度参考的逐元素校验。
完整分析见 **[results/skill_validation.md](results/skill_validation.md)**。

---

## 1. 目录结构

```
AI4Research/
├── README.md                     # 本文件：使用方法、环境、复现
├── skill/                        # 通用算子优化 Skill（算子无关，v1.0.0）
│   ├── SKILL.md                  # YAML frontmatter + 方法论正文
│   ├── VERSION                   # 1.0.0
│   └── scripts/
│       ├── roofline.py           # 算术强度 / 瓶颈 / 理论上限
│       ├── benchmark.py          # manifest 驱动编译 + 多次运行 + 统计
│       ├── verify.py             # 通用数值正确性校验
│       ├── profile.sh            # ncu SpeedOfLight / Occupancy 封装
│       └── make_report.py        # JSON -> markdown 表格
├── validation/
│   ├── common/rng.hpp            # GPU/CPU 共用的确定性输入生成
│   ├── gemm/
│   │   ├── spec.json             # 算子契约（shape/dtype/FLOP/Byte/容差）
│   │   ├── manifest.json         # 各优化阶段的源码、参数、FLOP/Byte
│   │   ├── run_all.sh            # 一键复现
│   │   ├── harness.hpp           # 统一计时/校验/输出框架
│   │   ├── ref/gemm_ref.cpp      # CPU 双精度参考
│   │   ├── baseline/             # 朴素 kernel
│   │   ├── variants/             # 4 个逐步优化版本
│   │   └── results/              # 真实运行产生的 JSON/日志/ncu
│   └── conv2d/                   # 同一套结构，仅换算子内容
├── results/
│   ├── skill_validation.md       # 完整中文验证报告
│   ├── skill_checksums.txt       # Skill 版本一致性证据
│   └── tables_all.md             # 汇总表
└── reproduce_all.sh              # 依次跑两个算子并汇总
```

## 2. 运行环境

| 项 | 值 |
|---|---|
| GPU | NVIDIA RTX A6000（SM 8.6，84 SM，49 GB），实验独占 GPU 1 |
| CPU / 内存 | 2 × Intel Xeon Gold 6330 / 629 GB |
| OS | Ubuntu 24.04 |
| CUDA | 12.8（`/usr/local/cuda/bin/nvcc`） |
| ncu | Nsight Compute 2025.1.0 |
| 编译器 | gcc 13.3（CPU 参考用 `-O3 -march=native -fopenmp`） |
| Python | 3.12，**仅标准库**（不需要 numpy） |

Roofline 采用 A6000 的 FP32 峰值 **38.7 TFLOPS** 与 HBM 带宽 **768 GB/s**；
`roofline.py` 内置 `a6000/a100/h100/v100/rtx4090` 预设，也可用
`--peak-tflops/--peak-bw-gbs` 覆盖。

## 3. Skill 是什么

`skill/SKILL.md` 是一个符合 Agent Skill 格式的 Markdown 文件：YAML
frontmatter（`name`、`description`、`version`）+ 可执行的方法论正文。
它把「优化一个 GPU 算子」拆成固定流程：

1. **契约解析**：从表达式/参数提取 shape、dtype、FLOP、最小 DRAM 字节、
   算术强度和容差，落成 `spec.json`；
2. **Roofline 判定**：`roofline.py` 判断 compute-bound / memory-bound /
   latency-bound 风险，给出理论时间下界和 GFLOPS 上限；
3. **手法目录（catalog）**：访存合并、共享内存分块、寄存器分块、float4
   向量化、循环展开、cp.async 双缓冲、常量内存/只读缓存、算子融合、
   tiling 参数搜索、提高并行度……每条都带适用条件、预期收益、风险和
   实现要点，并配有按瓶颈选择手法的决策规则；
4. **实现-验证-迭代闭环**：baseline → 正确性 → benchmark → profile →
   按 catalog 一次只加一种手段 → 记录增量收益或回退；
5. **产出规范**：结果表、正确性证据、复现命令、失败记录。

它只依赖 Markdown + Python 标准库 + bash + nvcc + ncu，不依赖任何 AI Agent
的私有 API，可直接迁移给其他 Agent 或人类执行。

## 4. 怎么用（面向新算子）

以新算子 `op` 为例，**不需要修改 `skill/`**：

```bash
cd validation
mkdir -p op/{ref,baseline,variants,results}

# 1) 写算子契约（参考 gemm/spec.json 或 conv2d/spec.json）
$EDITOR op/spec.json

# 2) 判定瓶颈
python3 ../skill/scripts/roofline.py \
    --flops <FLOP> --bytes <ideal_bytes> --gpu a6000 --name op

# 3) 写 CPU 参考 + baseline + 各优化阶段 kernel
#    统一输出协议：time_ms=<ms> gflops=<...> checksum=<...>
#    统一支持 --repeat/--warmup/--dump，可复用 gemm/harness.hpp 的写法

# 4) 写 manifest.json（列出每个阶段的 source/exe/args/flops/bytes）
python3 ../skill/scripts/benchmark.py --manifest op/manifest.json \
    --json op/results/bench_op.json

# 5) 正确性
python3 ../skill/scripts/verify.py --ref op/results/ref.bin \
    --test op/results/opt.bin --dtype float32 --shape ... \
    --atol 1e-2 --rtol 1e-3

# 6) profile
bash ../skill/scripts/profile.sh --exe op/build/op_v2 \
    --args "<shape args>" --kernel op_v2 --out op/results/ncu_v2

# 7) 汇总
python3 ../skill/scripts/make_report.py --bench op/results/bench_op.json \
    --out op/results/tables.md
```

### 脚本速查

```bash
# roofline：输入 FLOP、最小 DRAM 字节、机器峰值
python3 skill/scripts/roofline.py --flops 137438953472 --bytes 201326592 \
    --gpu a6000 --name gemm_4096 [--measured-ms 7.89] [--json out.json]

# benchmark：编译（增量）+ 运行 + 解析 + 统计 + 加速比
python3 skill/scripts/benchmark.py --manifest validation/gemm/manifest.json \
    --json validation/gemm/results/bench.json [--only v5_cpasync] [--rebuild]

# verify：文件 vs 文件 / 命令 vs 命令，逐元素 atol+rtol
python3 skill/scripts/verify.py --ref C_ref.bin --test C_opt.bin \
    --dtype float32 --shape 4096,4096 --atol 1e-2 --rtol 1e-3

# profile：ncu 采集（自动处理共享服务器上的 lock 文件权限问题）
bash skill/scripts/profile.sh --exe validation/gemm/build/gemm_v5_async \
    --args "4096 4096 4096 --repeat 2" --kernel gemm_v5_async \
    --out validation/gemm/results/ncu_v5 --skip 1
```

`benchmark.py` 的 manifest 格式见 `validation/gemm/manifest.json`：
`nvcc`/`arch`/`common_flags`/`repeat`/`baseline` + `variants[]`
（`name`、`sources`、`exe`、`args`、`flops`、`bytes`）。

## 5. 复现步骤

```bash
ssh server.le2mon.top
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=1
cd /home/zhangshuyi/CA_homework/AI4Research

# 一键复现两个算子：CPU 参考 -> roofline -> 编译 -> benchmark ->
# 每个版本的正确性 -> 带实测时间的 roofline -> ncu
bash reproduce_all.sh
```

也可以单独跑：

```bash
bash validation/gemm/run_all.sh
bash validation/conv2d/run_all.sh
```

产物在各自的 `validation/<op>/results/`：

- `bench_*.json/.md/.txt`：各版本时间、GFLOPS、GB/s、加速比、CV
- `verify_*.json/.txt`：与 CPU 参考的 max abs / max rel / RMSE / PASS
- `roofline_*.json/.txt`：AI、拐点、瓶颈、理论上限、实测效率
- `ncu_*/ncu_raw.txt`、`summary.txt`：ncu 原始日志与摘要

## 6. 结果摘要（真实测量）

| 算子 | baseline | 优化版 | 加速比 | GFLOPS | Roofline 利用率 | 正确性 |
|---|---:|---:|---:|---:|---:|---|
| GEMM 4096³ | 63.42 ms | 7.89 ms | **8.03x** | 17,409.5 | 45.0% | PASS（0/16.7M） |
| CONV2D N8C64H64W64K64R3S3 | 1.551 ms | 0.170 ms | **9.10x** | 14,181.0 | 36.6% | PASS（0/2.1M） |

逐阶段收益、ncu 证据与瓶颈分析见
[results/skill_validation.md](results/skill_validation.md)。

## 7. 已知限制

- 优化版 kernel 针对验证 shape 做了整除性假设：GEMM 要求
  `M,N % 128 == 0`、`K % 16 == 0`；CONV2D 要求 `H,W,C,K % 16 == 0`、
  `R*S == 9`、stride/pad 为 1。入口处有检查并报错；naive baseline 无此限制。
- 未使用 TF32/tensor core，因为会改变数值语义；如放宽精度可作下一步。
- GEMM 最终 occupancy 32%、CONV2D 仅 2.03 waves，仍有优化空间
  （swizzle、tile/occupancy 搜索、implicit GEMM），已在 SKILL.md 中列为
  后续 catalog 手段。
