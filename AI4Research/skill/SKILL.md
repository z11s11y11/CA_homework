---
name: gpu-operator-optimization
description: >-
  Portable, operator-agnostic GPU (CUDA) kernel optimization workflow. Use when
  asked to analyze, implement, optimize, verify or benchmark any GPU operator
  (GEMM, convolution, attention, reduction, elementwise, ...): parse the
  operator contract, run a roofline bottleneck analysis, select techniques from
  an optimization catalog, build a baseline plus incremental variants, verify
  numerics against a reference, benchmark/profile on real hardware, iterate,
  and emit a reproducible report. Requires only Markdown + Python 3 (stdlib) +
  bash + nvcc/ncu; no agent-specific APIs.
version: 1.0.0
license: MIT
---

# GPU Operator Optimization Skill

A reusable procedure that turns "optimize operator X on GPU Y" into a sequence of
reproducible, measurable steps. The workflow is **operator-independent**: only the
*contract* (shapes, dtype, semantics, reference implementation) changes between
operators; every step, script and decision rule below stays the same.

Validated with this exact version (v1.0.0) on two unrelated operators:
`GEMM C=A×B` and `CONV2D Y=Conv2D(X,W)` under `validation/` — see
`results/skill_validation.md`.

---

## 0. When to use / prerequisites

Use when the goal is a **correct and faster GPU implementation of a numerically
defined operator**, with evidence. Do not use it to tune a full framework, to
change operator semantics, or to compare different algorithms without a shared
reference.

Prerequisites on the target machine:

```bash
export PATH=/usr/local/cuda/bin:$PATH     # nvcc, ncu
nvidia-smi                                # confirm GPU model + free device
export CUDA_VISIBLE_DEVICES=<free gpu>    # never share a GPU during timing
python3 --version                         # 3.8+; only stdlib required
```

Record GPU model, SM count, FP32 peak and HBM bandwidth once; the roofline step
needs them (presets exist for A6000/A100/H100/V100/RTX4090; override otherwise).

---

## 1. Step 1 — Parse the operator contract

Write everything you know into a machine-readable `spec.json` **before** writing
any kernel. Ask the user only for what is missing; otherwise choose documented
defaults (row-major, FP32, deterministic inputs, fixed seed).

```json
{
  "operator": "gemm",
  "expression": "C = A x B",
  "dtype": "float32",
  "layout": "A[M,K] row-major, B[K,N] row-major, C[M,N] row-major",
  "shape": {"M": 4096, "N": 4096, "K": 4096},
  "semantics": "C[i,j] = sum_k A[i,k]*B[k,j]",
  "flops": 137438953472,
  "ideal_bytes": 201326592,
  "reference": "CPU double-precision implementation, ref/",
  "tolerance": {"atol": 1e-2, "rtol": 1e-3}
}
```

Compute the two numbers the rest of the pipeline needs:

- **FLOP** = number of floating-point operations of the *mathematical*
  definition. Do not count address arithmetic. GEMM: `2*M*N*K`.
  Direct CONV: `2*N*K*Hout*Wout*C*R*S`. Reductions: `N`; elementwise: `N`.
- **ideal_bytes** = bytes that must cross DRAM *at least once*:
  every input read once + every output written once. Do **not** include cache
  reuse. GEMM: `4*(M*K + K*N + M*N)` for FP32. CONV: `4*(N*C*H*W +
  K*C*R*S + N*K*Hout*Wout)`.
- Guard: if reads/writes dominate (AI < 1), the operator is intrinsically
  bandwidth-limited; optimization means *removing traffic*, not more math tricks.

Also record the **tolerance** and the **reference** now. A performance win
without a numeric contract is not a result.

---

## 2. Step 2 — Roofline: decide what to optimize

```bash
python3 scripts/roofline.py --flops <FLOP> --bytes <ideal_bytes> --gpu a6000 \
    --name <operator>_<shape> --json results/roofline_<op>.json
```

Outputs:

- `AI = FLOP/Byte`, `machine balance = peak_FLOPs/peak_BW` (ridge point),
- `bound = compute-bound` if `AI >= balance`, else `memory-bound`,
- roofline time `t_min = max(FLOP/peak, bytes/BW)` — the **theoretical floor**,
- ceiling GFLOPS `min(peak, AI*BW)` — never promise more than this,
- latency-risk flag when `t_min` is tiny (< 50 µs by default) or when the grid
  has < 2 waves (pass `--blocks`), because launch/tail effects then dominate,
- a *suggested catalog subset* for the next step.

Once a kernel exists, feed the measured time back in
(`--measured-ms`, and `--measured-dram-bytes` from ncu) to get the achieved
percentage of the roofline and — more importantly — the **real** arithmetic
intensity. A kernel can be "compute-bound on paper" yet memory-bound in
practice because its actual traffic is 5–10× the ideal (uncoalesced access,
no reuse). Compare `achieved AI` with the ridge point to see which one is true.

**Interpretation rules**

| observation | conclusion |
|---|---|
| AI ≥ ridge, achieved FLOPs ≪ peak | compute pipeline underused: ILP/occupancy/instruction mix |
| AI < ridge, achieved BW ≥ 80% peak | genuinely memory-bound: cut bytes or improve coalescing |
| AI < ridge, achieved BW ≪ peak | latency-bound (low occupancy, dependent loads, bank conflicts) |
| measured time < ~50 µs | launch/tail overhead: batch work, enlarge tiles, use graphs |

---

## 3. Step 3 — Choose techniques from the catalog

The catalog is intentionally operator-agnostic. Pick by **bottleneck + symptom**,
not by operator name. Apply **one change at a time**, keep each as a named
variant, and measure the delta.

### 3.1 Catalog

| # | Technique | Applies when | Expected gain | Cost / risk | Key implementation point |
|---|---|---|---|---|---|
| 1 | **Coalesced access** | global loads/stores with stride > 1 elem, or thread-per-output with column access | up to 10–30× vs uncoalesced | none | adjacent threads → adjacent addresses; 32B/128B transactions; prefer SoA |
| 2 | **Shared-memory tiling** | data reused by many threads (GEMM tiles, conv halos, stencils) | 2–20× | smem capacity limits occupancy | load tile cooperatively, `__syncthreads()`, pad by 1–4 floats to break bank conflicts |
| 3 | **Register tiling / thread-level tile** | each thread computes a block of outputs (e.g. 4×4, 8×8) | 1.5–5× | register pressure → lower occupancy | `TM×TN` accumulators, reuse each loaded A/B value TM/TN times; keep accumulators in registers only |
| 4 | **Vectorized loads (float4)** | contiguous, 16B-aligned data | 1.2–2× fewer instructions, better BW | misalignment / tail handling | `reinterpret_cast<float4*>`, alignment assert; handle remainder scalar |
| 5 | **Loop unrolling / ILP** | short inner loops, dependent FMA chains | 1.1–1.5× | code bloat, I-cache | `#pragma unroll`, multiple independent accumulators |
| 6 | **Double buffering / cp.async** | global-latency-bound, enough smem | 1.1–1.5× | complexity, smem ×2 | prefetch tile k+1 while computing k; sm_80+: `cp.async` (16B copies), `commit/wait` |
| 7 | **Constant memory / read-only cache** | small, uniform, read-only data (filters, scalars) | 1.1–1.3× | 64 KB constant limit, serialization on divergent access | `__constant__` if ≤64KB and warp-uniform; else `__ldg` / `const __restrict__` |
| 8 | **Operator fusion** | producer→consumer chains, elementwise epilogue | up to 2× (traffic cut) | code complexity | fuse bias/activation into the store path; keep the reference for verification |
| 9 | **Tiling-parameter search** | after the kernel is structurally good | 5–30% | machine time | sweep block tile / thread tile / BK, pick by measured median, not by intuition |
| 10 | **Increase grid parallelism** | < 2 waves, tail effect, low occupancy | 1.2–2× | extra global traffic | split-K/split-C, smaller output tiles, persistent blocks |
| 11 | **Lower-precision math** | tolerance allows (TF32/BF16/FP16) | 2–10× | **changes numerics** | only with explicit tolerance; document deviation; never silently |
| 12 | **Layout transform** | NHWC vs NCHW, im2col, transposes | 1.2–3× | extra pass memory | fold transform into producer or load path when possible |
| 13 | **Branch-free boundaries** | padding/halo branches in inner loop | 1.05–1.2× | code size | pre-pad input, specialize interior vs border kernels |

### 3.2 Decision rules

```
if measured is available:
    if actual_AI < ridge and BW% > 80:      -> {1,2,8,4,12}   # memory-bound
    elif actual_AI >= ridge and SM% < 80:   -> {3,5,6,11}     # compute pipeline
    else:                                   -> {3,9,10,6}     # mixed / latency
else:
    use roofline `bound` and `suggested_catalog_entries`

if occupancy < 40% and smem is not the limiter: reduce registers / smaller tile
if occupancy < 40% and smem is the limiter:      smaller BK or fewer stages
if DRAM% high and L2 hit low:                    improve reuse/tiling before vectorizing
if ncu reports shared bank conflicts:            pad/skew shared arrays
if duration < 50us or waves < 2:                 increase parallelism (10) before micro-tuning
if correctness tolerance is tight:               never use (11)
```

> **Rule of thumb:** a baseline that is 1 output/thread with strided global
> access is almost always fixed first by (1)+(2); then (3)+(4) raise the
> compute-side efficiency; (6)/(9) are the last 10–30%.

### 3.3 Staging convention

Build the implementation as **separate executables**, not edits in place:

```
baseline/op_baseline.cu        # naive, obviously correct, no tricks
variants/op_v2_smem.cu         # + catalog #2 (and #1)
variants/op_v3_reg.cu          # + #3 (+#4)
variants/op_v4_final.cu        # + #5/#6/#9 as justified
```

Each stage is benchmarked and verified independently, producing
"incremental benefit per technique" evidence and a safe fallback if a later
stage regresses.

---

## 4. Step 4 — Implementation contract (all variants)

To make the scripts work unchanged, every variant follows the same CLI/output
contract:

```
<exe> <shape args...> [--repeat R] [--warmup W] [--dump PATH] [--seed S]
stdout:  time_ms=<avg ms per launch> gflops=<...> checksum=<...>
```

- Time only the kernel loop with `cudaEvent` (warm up first, average R launches).
- Fill inputs deterministically in **both** the CUDA program and the CPU
  reference (same LCG/seed) so no data files are needed for correctness.
- `--dump PATH` writes the raw FP32 output (row-major, no header) for `verify.py`.
- Check every CUDA call; `cudaGetLastError()` after the timed loop.
- Keep `-lineinfo` so `ncu` can map SASS to source.

Minimal timing skeleton:

```cpp
cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
for (int i = 0; i < warmup; ++i) launch();
cudaEventRecord(a);
for (int i = 0; i < repeat; ++i) launch();
cudaEventRecord(b); cudaEventSynchronize(b);
float ms; cudaEventElapsedTime(&ms, a, b);
printf("time_ms=%.6f gflops=%.2f\n", ms / repeat, flops / (ms / repeat) / 1e6);
```

The CPU reference prints/writes the same layout in `double`, rounded to FP32
on output, so `verify.py` compares like with like.

---

## 5. Step 5 — Correctness first

```bash
python3 scripts/verify.py --ref results/ref.bin --test results/opt.bin \
    --dtype float32 --shape 4096,4096 --atol 1e-2 --rtol 1e-3 \
    --label gemm_opt --json results/verify_gemm.json
```

- Compare against an **independent** reference (CPU double precision), not
  against the baseline kernel alone. Also compare baseline vs optimized.
- Report `max_abs`, `max_rel`, `rmse`, number of tolerance violations. PASS
  requires zero violations of `|d| <= atol + rtol*|ref|`.
- For large tensors a few near-zero elements can inflate `max_rel`; the
  mixed-tolerance criterion is the authoritative one. Document the chosen
  tolerance and why.
- Do not benchmark a kernel that has not passed verification.

---

## 6. Step 6 — Benchmark

```bash
python3 scripts/benchmark.py --manifest validation/gemm/manifest.json \
    --json validation/gemm/results/bench.json --md validation/gemm/results/bench.md
```

- The manifest declares variants, nvcc flags, args, FLOP and bytes; the script
  compiles (incremental), runs the binary `--repeat` times *as separate
  processes*, parses `key=value` stdout, and reports median/min/max/CV plus
  derived GFLOPS and effective GB/s.
- Use `--only` while iterating; use `--rebuild` after editing sources.
- Acceptance: CV < 5% (otherwise pin clocks / free the GPU / raise iterations).
- Compute speedup against the naive baseline, and also note the fraction of the
  roofline (`achieved GFLOPS / ceiling GFLOPS`).
- Beware: a 2.4 GFLOP kernel may finish in < 1 ms; use enough repetitions and
  check that `time_ms` is well above event resolution.

---

## 7. Step 7 — Profile and iterate

```bash
bash scripts/profile.sh --exe validation/gemm/build/gemm_v4 \
    --args "4096 4096 4096 --repeat 5" --kernel gemm_v4 \
    --out validation/gemm/results/ncu_v4 --skip 2
```

Reads `SpeedOfLight` (Compute vs Memory %), `Occupancy`, `LaunchStats`.
`profile.sh` sets a private `TMPDIR` because ncu's lock file commonly collides on
shared servers; if counters are forbidden, it exits 2 and you fall back to
timing-only analysis (record this limitation).

Loop:

1. Copy the last variant to a new stage.
2. Add **one** catalog technique justified by the profile.
3. Verify → benchmark → compare delta; keep or revert.
4. Stop when within ~70–80% of the roofline, when the next technique's cost
   outweighs its measured gain, or when the remaining gap needs a different
   algorithm (declare it).
5. Record *every* attempt, including failures (`results/failures.md`).

---

## 8. Step 8 — Report

Use `scripts/make_report.py` to merge JSONs into markdown tables, then write a
short human report containing:

1. Operator contract (shape, dtype, tolerance) and reference definition.
2. Roofline verdict: AI, ridge point, bound, theoretical floor/ceiling.
3. A table per operator: variant → median time, GFLOPS, GB/s, speedup, CV.
4. Correctness evidence: max abs/rel error, PASS/FAIL, tolerance used.
5. Per-technique incremental gain (the optimization chain).
6. ncu evidence (Compute%, Memory%, DRAM%, occupancy) for baseline vs final.
7. Exact reproduction commands and environment (GPU, driver, CUDA, arch).
8. Failures / things that did not help.

```bash
python3 scripts/make_report.py --bench results/bench_*.json \
    --roofline results/roofline_*.json --verify results/verify_*.json \
    --title "Skill validation" --out results/tables.md
```

---

## 9. Generality, portability, reusability

- **Generality**: the only operator-specific artifacts are the `spec.json`
  contract, the kernel source, and the CPU reference. Analysis, catalog,
  verification, benchmarking, profiling and reporting are shared.
- **Portability**: the skill uses only Markdown, Python 3 stdlib, bash, `nvcc`
  and `ncu`. No private agent tool/API is invoked; any agent (or a human) that
  can run shell commands can execute it. Paths are passed explicitly.
- **Reusability**: for a new operator, copy the `validation/<op>/` skeleton,
  replace the contract + reference + kernels, keep `scripts/` and this document
  untouched. The decision rules are phrased in terms of measured bottlenecks,
  never in terms of an operator name.

---

## 10. Worked instantiations (same skill version v1.0.0)

| operator | contract | reference | variants | results |
|---|---|---|---|---|
| GEMM | `C[M,N]=A[M,K]×B[K,N]`, FP32, 4096³ | `validation/gemm/ref/gemm_ref.cpp` (CPU double) | naive → smem tile → register tile + float4 → cp.async | `validation/gemm/results/` |
| CONV2D | `Y=Conv2D(X,W)`, NCHW FP32, N8 C64 H64 W64 K64 R3 S3 s1 p1 | `validation/conv2d/ref/conv_ref.cpp` (CPU double) | naive → smem input tile → register tile + smem weights → vectorized/edge-specialized | `validation/conv2d/results/` |

Both were produced by the same `scripts/` and the same steps; the only changed
files are the contract, the reference and the kernels.

Measured on one RTX A6000 (sm_86, CUDA 12.8), median of 3 process runs:

| operator | naive | final | speedup | final TFLOPS | % of roofline floor |
|---|---:|---:|---:|---:|---:|
| GEMM 4096³ | 63.42 ms | 7.89 ms | **8.03x** | 17.41 | 45.0% |
| CONV2D N8C64H64W64K64R3S3 | 1.551 ms | 0.170 ms | **9.10x** | 14.18 | 36.6% |

All five GEMM variants and all five CONV2D variants pass the mixed-tolerance
check (max tolerance ratio 0.017 and 0.002 respectively). Details, per-step
gains and ncu evidence: `results/skill_validation.md`.

---

## 11. Failure log template

```
| date | operator | variant | technique | symptom | measurement | action |
|------|----------|---------|-----------|---------|-------------|--------|
| ...  | gemm     | v5 cp.async | prefetch | no gain | same time, smem doubled | reverted |
```

Common failure modes: shared-memory bank conflicts (pad), register spills
(check `-Xptxas -v`), occupancy collapse from oversized tiles, uncoalesced
halo loads, ncu permission denied, timing noise from shared GPU.

A real row from the CONV2D validation:

| date | operator | variant | technique | symptom | measurement | action |
|------|----------|---------|-----------|---------|-------------|--------|
| 2026-12-10 | conv2d | v4_reg2ch | 2 channels x 4x4 thread tile | slower than v3 | 0.1970 ms vs 0.1761 ms; 120 regs, 128 threads -> 3 blocks/SM, 25% theoretical occupancy | rejected, kept as negative result; final = v5_vec |

---

## 12. Version history

- **1.0.0** — initial public version. Validated on GEMM 4096³ and CONV2D
  N8C64H64W64K64R3S3; scripts: roofline, benchmark, verify, profile,
  make_report.
