#!/usr/bin/env bash
# Build and run the controlled 5-way comparison in a single process.
#
#   ./run_compare.sh [M N K [warmup iters rounds]]
#
# By default both the main shape (8064x10752x8192) and the course shape
# (20480x2048x8192) are measured, in the same process.
set -euo pipefail

dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$dir" || exit 1

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
nvcc=/usr/local/cuda/bin/nvcc
cutlass_root=${CUTLASS_ROOT:-/home/zhangshuyi/cutlass}
mkdir -p bin logs

"$nvcc" -O3 -std=c++17 -arch=sm_86 --expt-relaxed-constexpr \
  -I"$cutlass_root/include" -Xptxas=-v \
  driver.cu impl_v8.cu impl_v9.cu impl_v9_wide.cu impl_v6.cu impl_cutlass_default.cu \
  impl_cutlass_best.cu impl_cublas.cu \
  -lcublas -o bin/compare 2>logs/build.log || {
  echo "build failed, see logs/build.log" >&2
  exit 1
}

export BENCH_EXTRA_SHAPE=${BENCH_EXTRA_SHAPE:-"20480 2048 8192"}
./bin/compare "${1:-8064}" "${2:-10752}" "${3:-8192}" \
  "${4:-5}" "${5:-20}" "${6:-3}" comparison.csv \
  | tee logs/comparison.log
