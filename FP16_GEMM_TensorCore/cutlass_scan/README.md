# CUTLASS FP16 Tensor Core tile 扫描

对 `/home/zhangshuyi/cutlass`（CUTLASS 4.4.2 中的 2.x device GEMM API）在
RTX A6000（SM 8.6，84 SM）上做系统的 tile / stage / swizzle 参数扫描，
找出比默认 `256x128x32 + 3 stages` 更快的配置。

所有配置共用一份源码 `FP16_GEMM_TensorCore.cu`，几何参数全部由 `-D` 宏在
编译期决定；`FP16_GEMM_TensorCore_test.cu` 直接复用仓库根目录的
`../FP16_GEMM_TensorCore_test.cuh`（128 点 FP32 参考校验、warmup/iters、
`Time`/`Performance` 输出），因此 PASS 的判定与 v1–v8、`cutlass/` 完全一致。

## 文件

| 文件 | 作用 |
| --- | --- |
| `FP16_GEMM_TensorCore.cu` | 参数化的 CUTLASS 2.x device GEMM（`OpClassTensorOp` + `arch::Sm80`） |
| `FP16_GEMM_TensorCore_test.cu` | benchmark 驱动，把配置写进 `GEMM_DESCRIPTION` |
| `gen_configs.py` | 生成 `configs.tsv`（扫描矩阵） |
| `configs.tsv` | 配置清单：`id tb_m tb_n tb_k warp_m warp_n warp_k stages swizzle acc smem_kb note` |
| `compile_one.sh` | 编译单个配置，`-Xptxas=-v` 日志写到 `logs/compile_<id>.log` |
| `scan.sh` | `compile`（`xargs -P` 并行编译）/ `run`（串行运行）/ `report` / `all` |
| `aggregate.py` | 汇总 `logs/run_*` 为 `scan_results.csv`、`scan_runs.csv`、`scan_summary.md` |
| `logs/` | 每个配置的编译日志与每次重复运行的原始日志 |

宏含义：

| 宏 | 含义 |
| --- | --- |
| `CFG_TB_M/N/K` | `ThreadblockShape` |
| `CFG_WARP_M/N/K` | `WarpShape` |
| `CFG_STAGES` | 流水级数（`Gemm` 最后一个模板参数） |
| `CFG_SWIZZLE` | 0 `GemmIdentityThreadblockSwizzle<>`、1 `GemmHorizontalThreadblockSwizzle`、2 `Identity<2>`、3 `Identity<3>`、4 `Identity<4>` |
| `CFG_ACC` | 0 = `half_t` 累加（与 cuBLAS/`cutlass/` 对照一致），1 = `float` 累加 |

指令形状固定为 `GemmShape<16, 8, 16>`（`mma.m16n8k16`），epilogue 为
`LinearCombination<half_t, 8, ...>`（128-bit 写出）。

## 复现

```bash
cd /home/zhangshuyi/CA_homework/FP16_GEMM_TensorCore/cutlass_scan
python3 gen_configs.py > configs.tsv     # 重新生成扫描矩阵
JOBS=24 REPEATS=3 ./scan.sh all          # 并行编译 -> 串行运行 -> 汇总
```

单独跑某个配置：

```bash
bash compile_one.sh c002
CUDA_VISIBLE_DEVICES=2 ./bin/c002 8064 10752 8192 5 20
```

环境变量：`JOBS`（并行编译数，默认 24）、`REPEATS`（默认 3）、
`WARMUP`（默认 5）、`ITERS`（默认 20）、`SHAPE`（默认 `8064 10752 8192`）、
`CUTLASS_ROOT`（默认 `/home/zhangshuyi/cutlass`）、`CUDA_VISIBLE_DEVICES`
（默认 2）。

每个入选配置运行 3 次（每次 warmup 5 + iters 20，独立进程），
`scan_results.csv` 报告 3 次的 mean/min/max；`scan_runs.csv` 保留每一次的
原始数值。编译失败、`can_implement` 失败、校验失败的配置都留在 CSV 里并带
`status` 列（`COMPILE_FAIL` / `RUN_FAIL` / `VALIDATION_FAIL` / `OK`）。

结果分析见 [`scan_results.md`](./scan_results.md)。
