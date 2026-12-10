#!/usr/bin/env bash
# profile.sh -- portable Nsight Compute (ncu) wrapper for the operator skill.
#
# Collects SpeedOfLight / Occupancy / LaunchStats for one kernel launch and
# prints a compact text summary.  Raw ncu output is kept for the record.
#
# Usage:
#   ./profile.sh --exe build/gemm_v4 --args "4096 4096 4096 --repeat 5" \
#                --kernel gemm_v4 --out results/ncu_gemm_v4 [--skip 2]
#
#   ./profile.sh --exe ... --sections "SpeedOfLight,Occupancy,MemoryWorkloadAnalysis"
#
# Environment:
#   NCU=/usr/local/cuda/bin/ncu     ncu binary
#   NCU_TMPDIR=/tmp/$USER-ncu       ncu needs a writable lock directory
#
# Exit code: 0 if ncu succeeded, 2 if profiling is not permitted / failed
# (the caller should then fall back to timing-only analysis).

set -uo pipefail

EXE=""
ARGS=""
KERNEL=""
OUT=""
SKIP="${SKIP:-0}"
LAUNCH_COUNT="${LAUNCH_COUNT:-1}"
SECTIONS="SpeedOfLight,Occupancy,LaunchStats"
NCU="${NCU:-/usr/local/cuda/bin/ncu}"
DRY=0

usage() { sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --exe) EXE="$2"; shift 2;;
    --args) ARGS="$2"; shift 2;;
    --kernel) KERNEL="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --skip) SKIP="$2"; shift 2;;
    --launch-count) LAUNCH_COUNT="$2"; shift 2;;
    --sections) SECTIONS="$2"; shift 2;;
    --ncu) NCU="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    -h|--help) usage;;
    *) echo "unknown argument: $1" >&2; usage;;
  esac
done

[[ -n "$EXE" ]] || { echo "error: --exe is required" >&2; usage; }
[[ -x "$EXE" ]] || { echo "error: executable not found: $EXE" >&2; exit 1; }
[[ -n "$OUT" ]] || OUT="$(dirname "$EXE")/ncu_$(basename "$EXE")"
mkdir -p "$OUT"

# ncu creates /tmp/nsight-compute-lock and fails if another user owns it.
export TMPDIR="${NCU_TMPDIR:-/tmp/$(id -un)-ncu}"
mkdir -p "$TMPDIR" 2>/dev/null || true

IFS=',' read -r -a SEC_ARR <<< "$SECTIONS"
SEC_FLAGS=()
for s in "${SEC_ARR[@]}"; do
  [[ -n "$s" ]] && SEC_FLAGS+=(--section "$s")
done

CMD=("$NCU" --target-processes all --kernel-name-base demangled
     --launch-skip "$SKIP" --launch-count "$LAUNCH_COUNT"
     "${SEC_FLAGS[@]}" --print-summary per-kernel)
[[ -n "$KERNEL" ]] && CMD+=(-k "regex:$KERNEL")

read -r -a ARG_ARR <<< "$ARGS"
CMD+=("$EXE" "${ARG_ARR[@]}")

echo "[profile] ${CMD[*]}"
if [[ "$DRY" == "1" ]]; then
  exit 0
fi
if [[ ! -x "$NCU" ]]; then
  echo "[profile] ncu not found at $NCU; profiling skipped" >&2
  exit 2
fi

LOG="$OUT/ncu_raw.txt"
set +e
"${CMD[@]}" > "$LOG" 2>&1
RC=$?
set -e

if [[ $RC -ne 0 ]]; then
  echo "[profile] ncu failed (rc=$RC). Last lines of $LOG:" >&2
  tail -n 25 "$LOG" >&2
  exit 2
fi

echo "[profile] raw log: $LOG"
echo "--------------------------------------------------------------------"
grep -E "Section:|Duration|Compute \(SM\) Throughput|Memory Throughput|DRAM Throughput|L1/TEX Cache Throughput|L2 Cache Throughput|Achieved Occupancy|Theoretical Occupancy|Achieved Active Warps|Registers Per Thread|Block Limit|Waves Per SM|Threads|Grid Size|Block Size" "$LOG" \
  | sed -e 's/[[:space:]]\+$//' | head -n 80
echo "--------------------------------------------------------------------"

# machine-readable one-line summary (best effort, for later aggregation)
python3 - "$LOG" "$OUT/summary.txt" <<'PY'
import re, sys
log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
def grab(pat):
    m = re.search(pat + r"\s+[%a-zA-Z/]*\s+([0-9.]+)", log)
    return m.group(1) if m else "NA"
vals = {
    "duration": grab(r"Duration"),
    "compute_sm_pct": grab(r"Compute \(SM\) Throughput"),
    "memory_pct": grab(r"Memory Throughput"),
    "dram_pct": grab(r"DRAM Throughput"),
    "achieved_occupancy_pct": grab(r"Achieved Occupancy"),
    "theoretical_occupancy_pct": grab(r"Theoretical Occupancy"),
}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for k, v in vals.items():
        f.write("%s=%s\n" % (k, v))
print("summary: " + ", ".join("%s=%s" % (k, v) for k, v in vals.items()))
PY

exit 0
