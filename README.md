# CA_homework

体系结构大作业。

## 目录

| 目录 | 内容 |
| --- | --- |
| [`FP16_GEMM_TensorCore/`](./FP16_GEMM_TensorCore/) | 在 Tensor Core 上逐步优化的 FP16 GEMM（v1–v8），并与 cuBLAS、CUTLASS 对照 |
| [`gem-5/`](./gem-5/) | gem5 模拟器源码，含环境配置与编译步骤（见 [`gem-5/README.md`](./gem-5/README.md)） |
| [`AI4Research/`](./AI4Research/) | AI4Research 方向的工作记录（目前只有 README） |
| [`docs/`](./docs/) | 课程实验指导与实验要求的 Markdown 版（便于检索、复制代码） |

## 大作业材料

课程发放的原始课件放在仓库根目录，[`docs/`](./docs/) 下有转换好的 Markdown 版本：

| 文件 | 说明 |
| --- | --- |
| [2026课程实验指导.pptx](./2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E6%8C%87%E5%AF%BC.pptx) | 实验环境、工具链与操作步骤 |
| [2026课程实验内容与要求.pptx](./2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E5%86%85%E5%AE%B9%E4%B8%8E%E8%A6%81%E6%B1%82.pptx) | 实验内容、提交要求与评分说明 |
| [docs/2026课程实验指导.md](./docs/2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E6%8C%87%E5%AF%BC.md) | 上述指导课件的 Markdown 版，代码已转为可复制代码块 |
| [docs/2026课程实验内容与要求.md](./docs/2026%E8%AF%BE%E7%A8%8B%E5%AE%9E%E9%AA%8C%E5%86%85%E5%AE%B9%E4%B8%8E%E8%A6%81%E6%B1%82.md) | 上述要求课件的 Markdown 版，含分组、报告与命名规范 |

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
