# CA_homework

体系结构大作业。

## 目录

| 目录 | 内容 |
| --- | --- |
| [`FP16_GEMM_TensorCore/`](./FP16_GEMM_TensorCore/) | 在 Tensor Core 上逐步优化的 FP16 GEMM（v1–v8），并与 cuBLAS、CUTLASS 对照 |
| [`gem-5/`](./gem-5/) | gem5 模拟器源码，含环境配置与编译步骤（见 [`gem-5/README.md`](./gem-5/README.md)） |
| [`AI4Research/`](./AI4Research/) | 高等计算机体系结构 2026 大作业要求与实验指导材料 |

## 环境

FP16 GEMM 部分在 NVIDIA RTX A6000（SM 8.6）、CUDA 12.8 上完成，代码使用 C++17 / CUDA。
各版本目录中的 `FP16_GEMM_TensorCore_run.sh` 会就地编译并运行；仓库不包含编译产物
（可执行文件、Nsight Compute 的 `.ncu-rep` 报告），需要时按各目录 README 重新生成。

gem5 部分需要 Python 虚拟环境与 scons：

```bash
cd gem-5
python3 -m venv venv_gem5 && source venv_gem5/bin/activate
pip install -r requirements.txt
scons build/ALL/gem5.opt -j$(nproc)          # macOS 上用 -j$(sysctl -n hw.ncpu)
build/ALL/gem5.opt configs/learning_gem5/part1/simple.py
```

编译产物（`build/`、`m5out/` 等）由 gem5 自带的 `.gitignore` 排除，不会提交。
