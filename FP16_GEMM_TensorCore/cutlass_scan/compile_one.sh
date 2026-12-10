#!/usr/bin/env bash
# Compile one CUTLASS scan configuration.
# Usage: compile_one.sh <config_id>
set -uo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here" || exit 1

id=${1:?config id required}
line=$(awk -F'\t' -v id="$id" '$1 == id {print; exit}' configs.tsv)
[[ -n "$line" ]] || { echo "unknown config $id" >&2; exit 2; }

IFS=$'\t' read -r cid tb_m tb_n tb_k w_m w_n w_k stages swz acc smem note <<<"$line"

cu=/usr/local/cuda/bin/nvcc
root=${CUTLASS_ROOT:-/home/zhangshuyi/cutlass}
mkdir -p bin logs

"$cu" -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_86 \
  -I"$root/include" -Xptxas=-v \
  -DCFG_TB_M="$tb_m" -DCFG_TB_N="$tb_n" -DCFG_TB_K="$tb_k" \
  -DCFG_WARP_M="$w_m" -DCFG_WARP_N="$w_n" -DCFG_WARP_K="$w_k" \
  -DCFG_STAGES="$stages" -DCFG_SWIZZLE="$swz" -DCFG_ACC="$acc" \
  FP16_GEMM_TensorCore.cu FP16_GEMM_TensorCore_test.cu \
  -o "bin/$cid" >"logs/compile_$cid.log" 2>&1
status=$?
echo "$status" >"logs/compile_status_$cid.txt"
echo "$cid compile_status=$status"
exit 0
