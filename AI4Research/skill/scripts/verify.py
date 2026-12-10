#!/usr/bin/env python3
"""
verify.py -- generic numeric correctness checker.

Compares a reference and a candidate result, either from two files (raw binary
or whitespace-separated text) or from the stdout of two commands.  It is
operator-agnostic: you only provide dtype, element count/shape and tolerances.

Metrics
  max_abs     max |ref - test|
  max_rel     max |ref - test| / max(|ref|, eps)
  rmse        sqrt(mean((ref-test)^2))
  mean_abs    mean |ref - test|
  violations  number of elements failing |d| <= atol + rtol*|ref|

PASS iff violations == 0 (element-wise mixed tolerance, the usual CUDA
correctness test).  Exit code 0 on PASS, 1 on FAIL (disable with --no-fail).

Examples
  # raw float32 dumps
  python3 verify.py --ref C_ref.bin --test C_opt.bin --dtype float32 \
      --shape 4096,4096 --atol 1e-2 --rtol 1e-3 --json verify.json

  # compare the numeric stdout of two programs
  python3 verify.py --ref-cmd "./ref 64 64 64" --test-cmd "./opt 64 64 64" \
      --text --atol 1e-5 --rtol 1e-4

Only the Python standard library is required.
"""

import argparse
import array
import json
import math
import os
import re
import subprocess
import sys

DTYPES = {"float32": "f", "float64": "d", "int32": "i", "int64": "q", "uint32": "I"}
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?nan|[-+]?inf", re.I)


def load_binary(path, dtype):
    arr = array.array(DTYPES[dtype])
    with open(path, "rb") as f:
        data = f.read()
    if len(data) % arr.itemsize != 0:
        raise SystemExit("%s: size %d is not a multiple of %d (%s)"
                         % (path, len(data), arr.itemsize, dtype))
    arr.frombytes(data)
    if sys.byteorder != "little":  # files are written by little-endian GPUs/x86
        arr.byteswap()
    return arr


def load_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        txt = f.read()
    return [float(x) for x in FLOAT_RE.findall(txt)]


def load_cmd(cmd, cwd, timeout):
    p = subprocess.run(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, text=True, timeout=timeout)
    if p.returncode != 0:
        raise SystemExit("command failed (rc=%d): %s\n%s" % (p.returncode, cmd, p.stderr[-2000:]))
    return [float(x) for x in FLOAT_RE.findall(p.stdout)]


def main():
    ap = argparse.ArgumentParser(description="Generic numeric verification")
    ap.add_argument("--ref", help="reference file (raw binary unless --text)")
    ap.add_argument("--test", help="candidate output file")
    ap.add_argument("--ref-cmd", help="command whose stdout contains the reference numbers")
    ap.add_argument("--test-cmd", help="command whose stdout contains the candidate numbers")
    ap.add_argument("--dtype", default="float32", choices=sorted(DTYPES))
    ap.add_argument("--shape", default="", help="comma separated, e.g. 4096,4096 (report only)")
    ap.add_argument("--text", action="store_true", help="input files are text, not raw binary")
    ap.add_argument("--atol", type=float, default=1e-5)
    ap.add_argument("--rtol", type=float, default=1e-5)
    ap.add_argument("--json", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--no-fail", action="store_true", help="always exit 0 (still reports FAIL)")
    ap.add_argument("--cwd", default=".")
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--max-report", type=int, default=5)
    args = ap.parse_args()

    if args.ref_cmd:
        ref = load_cmd(args.ref_cmd, args.cwd, args.timeout)
    elif args.ref:
        ref = load_text(args.ref) if args.text else load_binary(args.ref, args.dtype)
    else:
        raise SystemExit("need --ref or --ref-cmd")

    if args.test_cmd:
        test = load_cmd(args.test_cmd, args.cwd, args.timeout)
    elif args.test:
        test = load_text(args.test) if args.text else load_binary(args.test, args.dtype)
    else:
        raise SystemExit("need --test or --test-cmd")

    if len(ref) != len(test):
        raise SystemExit("element count mismatch: ref=%d test=%d" % (len(ref), len(test)))
    n = len(ref)
    if n == 0:
        raise SystemExit("empty inputs")

    max_abs = 0.0
    max_rel = 0.0
    sum_sq = 0.0
    sum_abs = 0.0
    violations = 0
    max_tol_ratio = 0.0
    worst = []  # (ratio, idx, ref, test, abs, rel)
    eps = 1e-30
    for i in range(n):
        r = float(ref[i])
        t = float(test[i])
        d = abs(r - t)
        denom = max(abs(r), eps)
        rel = d / denom
        tol = args.atol + args.rtol * abs(r)
        ratio = d / tol if tol > 0 else (0.0 if d == 0 else float("inf"))
        if d > max_abs:
            max_abs = d
        if rel > max_rel:
            max_rel = rel
        sum_sq += d * d
        sum_abs += d
        if ratio > max_tol_ratio:
            max_tol_ratio = ratio
        if d > tol:
            violations += 1
        if ratio > 1.0:
            if len(worst) < args.max_report:
                worst.append((ratio, i, r, t, d, rel))
            elif ratio > worst[-1][0]:
                worst[-1] = (ratio, i, r, t, d, rel)
                worst.sort(key=lambda x: -x[0])

    rmse = math.sqrt(sum_sq / n)
    mean_abs = sum_abs / n
    passed = violations == 0
    result = {
        "label": args.label,
        "ref": args.ref or args.ref_cmd,
        "test": args.test or args.test_cmd,
        "dtype": args.dtype,
        "shape": args.shape,
        "numel": n,
        "atol": args.atol,
        "rtol": args.rtol,
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
        "rmse": rmse,
        "mean_abs_error": mean_abs,
        "violations": violations,
        "max_tolerance_ratio": max_tol_ratio,
        "pass": passed,
        "worst_examples": [
            {"index": w[1], "ref": w[2], "test": w[3], "abs": w[4], "rel": w[5], "tol_ratio": w[0]}
            for w in sorted(worst, key=lambda x: -x[0])
        ],
    }

    print("=" * 68)
    print("Verification: %s" % (args.label or os.path.basename(args.test or args.test_cmd or "")))
    print("=" * 68)
    print("elements      : %d (shape %s)" % (n, args.shape or "?"))
    print("tolerance     : atol=%g rtol=%g" % (args.atol, args.rtol))
    print("max abs error : %.6e" % max_abs)
    print("max rel error : %.6e" % max_rel)
    print("rmse          : %.6e" % rmse)
    print("mean abs error: %.6e" % mean_abs)
    print("violations    : %d / %d" % (violations, n))
    print("max tol ratio : %.3f  (<=1 means every element within atol+rtol*|ref|)" % max_tol_ratio)
    for w in result["worst_examples"]:
        print("  worst: idx=%d ref=%.8g test=%.8g abs=%.3e rel=%.3e (tol ratio %.2f)"
              % (w["index"], w["ref"], w["test"], w["abs"], w["rel"], w["tol_ratio"]))
    print("RESULT        : %s" % ("PASS" if passed else "FAIL"))
    print("=" * 68)

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("JSON written to %s" % args.json)

    if not passed and not args.no_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
