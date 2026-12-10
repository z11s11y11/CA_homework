#!/usr/bin/env bash
# End-to-end GEMM validation with the operator-optimization skill (v1.0.0).
#   reference -> roofline -> benchmark -> correctness -> measured roofline -> ncu
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
SKILL="$(cd ../../skill/scripts && pwd)"
mkdir -p build results

echo "===== 1/6 GEMM CPU reference (double accumulate) ====="
g++ -O3 -march=native -fopenmp -std=c++17 ref/gemm_ref.cpp -o build/gemm_ref
./build/gemm_ref 4096 4096 4096 --out build/C_ref.bin | tee results/ref_gemm.txt

echo "===== 2/6 roofline (ideal traffic) ====="
python3 "$SKILL/roofline.py" --flops 137438953472 --bytes 201326592 --gpu a6000 \
    --name gemm_4096 --json results/roofline_gemm.json | tee results/roofline_gemm.txt

echo "===== 3/6 compile + benchmark all variants ====="
python3 "$SKILL/benchmark.py" --manifest manifest.json --rebuild \
    --json results/bench_gemm.json --md results/bench_gemm.md | tee results/bench_gemm.txt

echo "===== 4/6 correctness of every variant vs CPU reference ====="
declare -A EXE=(
  [baseline_naive]=build/gemm_baseline
  [v2_smem]=build/gemm_v2_smem
  [v3_reg4x4]=build/gemm_v3_reg
  [v4_128x128_8x8]=build/gemm_v4_vec
  [v5_cpasync]=build/gemm_v5_async
)
for name in baseline_naive v2_smem v3_reg4x4 v4_128x128_8x8 v5_cpasync; do
  ./"${EXE[$name]}" 4096 4096 4096 --repeat 1 --warmup 1 --dump "build/C_${name}.bin" > /dev/null
  python3 "$SKILL/verify.py" --ref build/C_ref.bin --test "build/C_${name}.bin" \
      --dtype float32 --shape 4096,4096 --atol 0.01 --rtol 0.001 \
      --label "gemm_${name}" --json "results/verify_gemm_${name}.json" \
      | tee "results/verify_gemm_${name}.txt"
  rm -f "build/C_${name}.bin"
done

echo "===== 5/6 roofline with measured final kernel time ====="
FINAL_MS=$(python3 - <<'PY'
import json
d = json.load(open("results/bench_gemm.json"))
print(next(v["time_ms"] for v in d["variants"] if v["name"] == "v5_cpasync"))
PY
)
python3 "$SKILL/roofline.py" --flops 137438953472 --bytes 201326592 --gpu a6000 \
    --name gemm_4096 --measured-ms "$FINAL_MS" \
    --json results/roofline_gemm_measured.json | tee results/roofline_gemm_measured.txt

echo "===== 6/6 ncu profile baseline + final (best effort) ====="
set +e
bash "$SKILL/profile.sh" --exe build/gemm_baseline \
    --args "4096 4096 4096 --repeat 2" --kernel "gemm_naive" \
    --out results/ncu_gemm_baseline --skip 1 | tee results/ncu_gemm_baseline.txt
bash "$SKILL/profile.sh" --exe build/gemm_v5_async \
    --args "4096 4096 4096 --repeat 2" --kernel "gemm_v5_async" \
    --out results/ncu_gemm_v5 --skip 1 | tee results/ncu_gemm_v5.txt
set -e

echo "===== GEMM done: results/ ====="
ls -1 results
