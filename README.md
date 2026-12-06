# CA_homework

体系结构大作业。

## 目录

| 目录 | 内容 |
| --- | --- |
| [`FP16_GEMM_TensorCore/`](./FP16_GEMM_TensorCore/) | 在 Tensor Core 上逐步优化的 FP16 GEMM（v1–v8），并与 cuBLAS、CUTLASS 对照 |

## 环境

实验在 NVIDIA RTX A6000（SM 8.6）、CUDA 12.8 上完成，代码使用 C++17 / CUDA。
各版本目录中的 `FP16_GEMM_TensorCore_run.sh` 会就地编译并运行；仓库不包含编译产物
（可执行文件、Nsight Compute 的 `.ncu-rep` 报告），需要时按各目录 README 重新生成。
