#!/usr/bin/env bash
# Reproduce the complete Skill validation (GEMM + CONV2D) on one GPU.
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
mkdir -p results

bash validation/gemm/run_all.sh
bash validation/conv2d/run_all.sh

python3 skill/scripts/make_report.py \
    --bench validation/gemm/results/bench_gemm.json \
            validation/conv2d/results/bench_conv2d.json \
    --roofline validation/gemm/results/roofline_gemm_measured.json \
               validation/conv2d/results/roofline_conv2d_measured.json \
    --verify validation/gemm/results/verify_gemm_v5_cpasync.json \
             validation/conv2d/results/verify_conv2d_v5_vec.json \
    --title "Skill v1.0.0 validation (A6000, CUDA 12.8)" \
    --out results/tables_all.md | tee results/tables_all.txt

echo "===== all done ====="
