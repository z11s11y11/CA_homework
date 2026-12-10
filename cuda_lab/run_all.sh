#!/usr/bin/env bash
# run_all.sh -- 一键编译并运行全部 GEMM 版本, 输出汇总 (同时写入 result.log)
# 用法: ./run_all.sh [--skip-cpu] [--only-v4]
set -u

export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
cd "$(dirname "$0")"

NVCC="nvcc -O3 -arch=sm_86 -std=c++17"
HOSTFLAGS='-O3 -march=native -fopenmp'
M=${M:-20480}
N=${N:-2048}
K=${K:-8192}

main() {
  echo "###############################################################"
  echo "# CUDA GEMM Lab -- all versions"
  echo "# date        : $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
  echo "# host        : $(hostname)"
  echo "# GPU         : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
  echo "# CUDA        : $(nvcc --version | grep release)"
  echo "# gcc         : $(gcc --version | head -1)"
  echo "# Problem     : M=$M N=$N K=$K FP32"
  echo "# nvcc flags  : $NVCC -Xcompiler \"$HOSTFLAGS\""
  echo "# timing      : cudaEvent, 2 warmup + 5 runs, mean & min reported"
  echo "###############################################################"
  echo

  echo "=== [build] ==="
  set -x
  $NVCC -Xcompiler "$HOSTFLAGS" v1_naive.cu     -o v1_naive     || return 1
  $NVCC -Xcompiler "$HOSTFLAGS" v2_shared.cu    -o v2_shared    || return 1
  $NVCC -Xcompiler "$HOSTFLAGS" v3_blocktile.cu -o v3_blocktile || return 1
  $NVCC -Xcompiler "$HOSTFLAGS" v4_prefetch.cu  -o v4_prefetch  || return 1
  $NVCC -Xcompiler "$HOSTFLAGS" cpu_gemm.cpp    -o cpu_gemm     || return 1
  set +x
  echo "=== [build done] ==="
  echo

  if [ "${1:-}" != "--skip-cpu" ]; then
    echo "=== [run] cpu_gemm ==="
    ./cpu_gemm -m $M -n $N -k $K
  fi

  echo "=== [run] v1_naive ==="
  ./v1_naive -m $M -n $N -k $K

  echo "=== [run] v2_shared ==="
  ./v2_shared -m $M -n $N -k $K

  echo "=== [run] v3_blocktile ==="
  ./v3_blocktile -m $M -n $N -k $K

  echo "=== [run] v4_prefetch ==="
  ./v4_prefetch -m $M -n $N -k $K

}

LOG=result.log
main "${1:-}" 2>&1 | tee "$LOG"
echo
{
  echo "###############################################################"
  echo "# SUMMARY (auto-generated from the measured numbers above)"
  echo "###############################################################"
  python3 summarize.py "$LOG"
} 2>&1 | tee -a "$LOG"
