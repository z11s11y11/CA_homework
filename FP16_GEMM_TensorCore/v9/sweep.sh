#!/usr/bin/env bash
# Compile and benchmark the v9 geometry candidates of variants.tsv.
#
#   ./sweep.sh compile     # only build (parallel)
#   ./sweep.sh run         # only benchmark (serial, 3 repeats)
#   ./sweep.sh all
#
# Environment: REPEATS (3), WARMUP (5), ITERS (20),
#              SHAPE (default "8064 10752 8192"), JOBS (12)
set -uo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here" || exit 1

JOBS=${JOBS:-12}
REPEATS=${REPEATS:-3}
WARMUP=${WARMUP:-5}
ITERS=${ITERS:-20}
SHAPE=${SHAPE:-"8064 10752 8192"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
mkdir -p bin logs

mapfile -t ids < <(awk -F'\t' 'NR > 1 {print $1}' variants.tsv)

build_one() {
  local id=$1
  local line
  line=$(awk -F'\t' -v id="$id" '$1 == id {print; exit}' variants.tsv)
  local cid m nn kk wm wn st gr go fb mb note
  IFS=$'\t' read -r cid m nn kk wm wn st gr go fb mb note <<<"$line"
  /usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas=-v \
    -DV9_CTA_M="$m" -DV9_CTA_N="$nn" -DV9_CTA_K="$kk" \
    -DV9_WARPS_M="$wm" -DV9_WARPS_N="$wn" -DV9_STAGES="$st" \
    -DV9_RASTER_GROUP="$gr" -DV9_RASTER_ORDER="$go" -DV9_MIN_BLOCKS="$mb" \
    -DV9_FRAG_BUFFERS="$fb" \
    FP16_GEMM_TensorCore.cu FP16_GEMM_TensorCore_test.cu \
    -o "bin/$cid" >"logs/build_$cid.log" 2>&1
  echo "$?" >"logs/build_status_$cid.txt"
  echo "$cid build_status=$(cat "logs/build_status_$cid.txt")"
}
export -f build_one

do_compile() {
  printf '%s\n' "${ids[@]}" | xargs -P "$JOBS" -I{} bash -c 'build_one {}' _
}

do_run() {
  : >logs/runs.tsv
  for id in "${ids[@]}"; do
    if [[ ! -x "bin/$id" ]]; then
      printf '%s\tCOMPILE_FAIL\n' "$id" >>logs/runs.tsv
      continue
    fi
    for ((repeat = 1; repeat <= REPEATS; ++repeat)); do
      # shellcheck disable=SC2086
      timeout 600 "./bin/$id" $SHAPE "$WARMUP" "$ITERS" \
        >"logs/run_${id}_r${repeat}.log" 2>&1
      printf '%s\t%d\t%d\n' "$id" "$repeat" "$?" >>logs/runs.tsv
    done
  done
}

case ${1:-all} in
  compile) do_compile ;;
  run)
    do_run
    python3 summarize.py
    ;;
  all)
    do_compile
    do_run
    python3 summarize.py
    ;;
  *)
    echo "usage: $0 {compile|run|all}" >&2
    exit 2
    ;;
esac
