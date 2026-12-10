#!/usr/bin/env bash
# Compile and run the v9 kernel with the configuration in config.h.
set -euo pipefail

export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.8}
export NVCC="$CUDA_HOME/bin/nvcc"
export PATH="$CUDA_HOME/bin:$PATH"

dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$dir/../run_gemm.sh" "$dir" "$@"
