#!/usr/bin/env bash
# End-to-end CONV2D validation with the same operator-optimization skill (v1.0.0).
#   reference -> roofline -> benchmark -> correctness -> measured roofline -> ncu
set -euo pipefail
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
SKILL="$(cd ../../skill/scripts && pwd)"
mkdir -p build results

SHAPE=(8 64 64 64 64 3 3 1 1)

echo "===== 1/6 CONV2D CPU reference (double accumulate) ====="
g++ -O3 -march=native -fopenmp -std=c++17 ref/conv_ref.cpp -o build/conv_ref
./build/conv_ref "${SHAPE[@]}" --out build/Y_ref.bin | tee results/ref_conv2d.txt

echo "===== 2/6 roofline (ideal traffic) ====="
python3 "$SKILL/roofline.py" --flops 2415919104 --bytes 16924672 --gpu a6000 \
    --name conv2d_n8c64h64w64k64r3s3 --json results/roofline_conv2d.json \
    | tee results/roofline_conv2d.txt

echo "===== 3/6 compile + benchmark all variants ====="
python3 "$SKILL/benchmark.py" --manifest manifest.json --rebuild \
    --json results/bench_conv2d.json --md results/bench_conv2d.md | tee results/bench_conv2d.txt

echo "===== 4/6 correctness of every variant vs CPU reference ====="
declare -A EXE=(
  [baseline_naive]=build/conv_baseline
  [v2_smem]=build/conv_v2_smem
  [v3_reg4x4]=build/conv_v3_reg
  [v4_reg2ch]=build/conv_v4_reg2
  [v5_vec]=build/conv_v5_vec
)
for name in baseline_naive v2_smem v3_reg4x4 v4_reg2ch v5_vec; do
  ./"${EXE[$name]}" "${SHAPE[@]}" --repeat 1 --warmup 1 --dump "build/Y_${name}.bin" > /dev/null
  python3 "$SKILL/verify.py" --ref build/Y_ref.bin --test "build/Y_${name}.bin" \
      --dtype float32 --shape 8,64,64,64 --atol 0.01 --rtol 0.001 \
      --label "conv2d_${name}" --json "results/verify_conv2d_${name}.json" \
      | tee "results/verify_conv2d_${name}.txt"
  rm -f "build/Y_${name}.bin"
done

echo "===== 5/6 roofline with measured final kernel time ====="
FINAL_MS=$(python3 - <<'PY'
import json
d = json.load(open("results/bench_conv2d.json"))
print(next(v["time_ms"] for v in d["variants"] if v["name"] == "v5_vec"))
PY
)
python3 "$SKILL/roofline.py" --flops 2415919104 --bytes 16924672 --gpu a6000 \
    --name conv2d_n8c64h64w64k64r3s3 --measured-ms "$FINAL_MS" \
    --json results/roofline_conv2d_measured.json | tee results/roofline_conv2d_measured.txt

echo "===== 6/6 ncu profile baseline + final (best effort) ====="
set +e
bash "$SKILL/profile.sh" --exe build/conv_baseline \
    --args "8 64 64 64 64 3 3 1 1 --repeat 2" --kernel "conv2d_naive" \
    --out results/ncu_conv2d_baseline --skip 1 | tee results/ncu_conv2d_baseline.txt
bash "$SKILL/profile.sh" --exe build/conv_v5_vec \
    --args "8 64 64 64 64 3 3 1 1 --repeat 2" --kernel "conv_v5_vec" \
    --out results/ncu_conv2d_v5 --skip 1 | tee results/ncu_conv2d_v5.txt
set -e

echo "===== CONV2D done: results/ ====="
ls -1 results
