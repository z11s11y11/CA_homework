#!/usr/bin/env bash
# CUTLASS tile/parameter sweep for the RTX A6000.
#
#   ./scan.sh compile        # parallel compile of every row of configs.tsv
#   ./scan.sh run            # serial benchmark of every compiled config
#   ./scan.sh report         # scan_results.csv + scan_summary.md
#   ./scan.sh all            # compile + run + report
#
# Environment overrides: JOBS (default 24), REPEATS (default 3),
# WARMUP (default 5), ITERS (default 20), SHAPE="8064 10752 8192".
set -uo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here" || exit 1

JOBS=${JOBS:-24}
REPEATS=${REPEATS:-3}
WARMUP=${WARMUP:-5}
ITERS=${ITERS:-20}
SHAPE=${SHAPE:-"8064 10752 8192"}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}
export CUTLASS_ROOT=${CUTLASS_ROOT:-/home/zhangshuyi/cutlass}
mkdir -p bin logs

mapfile -t ids < <(awk -F'\t' 'NR > 1 {print $1}' configs.tsv)

do_compile() {
  printf '%s\n' "${ids[@]}" | xargs -P "$JOBS" -I{} bash compile_one.sh {}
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

do_report() {
  python3 aggregate.py
}

case ${1:-all} in
  compile) do_compile ;;
  run) do_run ;;
  report) do_report ;;
  all)
    do_compile
    do_run
    do_report
    ;;
  *)
    echo "usage: $0 {compile|run|report|all}" >&2
    exit 2
    ;;
esac
