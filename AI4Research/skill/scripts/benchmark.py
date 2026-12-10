#!/usr/bin/env python3
"""
benchmark.py -- generic compile + run + parse + repeat benchmark driver.

It knows nothing about GEMM or CONV.  Operator specifics live in a *manifest*
(JSON) that lists variants, their sources, compiler flags, runtime arguments,
and the algorithmic FLOP/byte counts.  The binary is expected to print
`key=value` pairs on stdout (at minimum `time_ms=...`); for example:

    time_ms=1.234 gflops=12345.6 checksum=0.123

For every variant it:
  1. compiles with nvcc (unless the executable is newer than its sources),
  2. runs the executable `--repeat` times (process-level repetition, each run
     should time its own kernel loop with CUDA events),
  3. parses stdout and aggregates min/median/mean/std for every numeric field,
  4. derives GFLOPS and effective bandwidth from the declared flops/bytes,
  5. computes speedup relative to the manifest "baseline" variant,
  6. writes a JSON result file and prints a markdown table.

Manifest schema (paths relative to the manifest file):
{
  "nvcc": "/usr/local/cuda/bin/nvcc",
  "arch": "sm_86",
  "build_dir": "build",
  "common_flags": ["-O3", "-std=c++17", "-lineinfo"],
  "repeat": 5,
  "variants": [
    {"name": "baseline",
     "sources": ["baseline/gemm_baseline.cu"],
     "exe": "build/gemm_baseline",
     "args": ["4096", "4096", "4096"],
     "flops": 137438953472,
     "bytes": 201326592},
    ...
  ]
}

Usage:
  python3 benchmark.py --manifest manifest.json --json results/bench.json
  python3 benchmark.py --manifest manifest.json --only baseline,v2 --rebuild
  python3 benchmark.py --manifest manifest.json --no-build --repeat 3

Only the Python standard library is required.
"""

import argparse
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time

KV_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)")


def run_cmd(cmd, cwd, timeout, label):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise SystemExit("[%s] timeout after %ss: %s" % (label, timeout, " ".join(cmd)))
    dt = time.time() - t0
    if p.returncode != 0:
        sys.stderr.write("[%s] command failed (rc=%d): %s\n%s\n%s\n"
                         % (label, p.returncode, " ".join(cmd),
                            p.stdout[-4000:], p.stderr[-4000:]))
        raise SystemExit(1)
    return p.stdout, p.stderr, dt


def parse_kv(stdout):
    vals = {}
    for k, v in KV_RE.findall(stdout):
        try:
            vals[k] = float(v)
        except ValueError:
            pass
    return vals


def stats(xs):
    if not xs:
        return {}
    return {
        "n": len(xs),
        "min": min(xs),
        "max": max(xs),
        "mean": statistics.fmean(xs),
        "median": statistics.median(xs),
        "stdev": statistics.pstdev(xs) if len(xs) > 1 else 0.0,
    }


def build_variant(v, m, base, force, no_build, dry):
    exe = os.path.normpath(os.path.join(base, v["exe"]))
    sources = [os.path.normpath(os.path.join(base, s)) for s in v["sources"]]
    if no_build:
        if not dry and not os.path.isfile(exe):
            raise SystemExit("missing executable (--no-build): %s" % exe)
        return exe
    if not dry:
        for s in sources:
            if not os.path.isfile(s):
                raise SystemExit("missing source: %s" % s)
    if not force and os.path.isfile(exe) and os.path.getmtime(exe) >= max(
            os.path.getmtime(s) for s in sources):
        print("[build] %-12s up to date: %s" % (v["name"], exe))
        return exe

    nvcc = m.get("nvcc", "nvcc")
    arch = v.get("arch", m.get("arch", "sm_86"))
    flags = list(m.get("common_flags", []))
    flags += list(v.get("extra_flags", []))
    for inc in m.get("include_dirs", []):
        flags += ["-I", os.path.normpath(os.path.join(base, inc))]
    cmd = [nvcc, "-arch=%s" % arch] + flags + ["-o", exe] + sources
    print("[build] " + " ".join(shlex.quote(c) for c in cmd))
    if dry:
        return exe
    os.makedirs(os.path.dirname(exe), exist_ok=True)
    run_cmd(cmd, base, m.get("build_timeout", 600), v["name"])
    return exe


def main():
    ap = argparse.ArgumentParser(description="Generic CUDA benchmark driver")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--json", default=None, help="write aggregated JSON here")
    ap.add_argument("--md", default=None, help="write markdown table here")
    ap.add_argument("--repeat", type=int, default=None, help="process-level repetitions")
    ap.add_argument("--only", default=None, help="comma separated variant names")
    ap.add_argument("--rebuild", action="store_true", help="force recompilation")
    ap.add_argument("--no-build", action="store_true", help="skip compilation")
    ap.add_argument("--timeout", type=float, default=600.0, help="per-run timeout (s)")
    ap.add_argument("--title", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mpath = os.path.abspath(args.manifest)
    base = os.path.dirname(mpath)
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    repeat = args.repeat or m.get("repeat", 5)

    only = set(s.strip() for s in args.only.split(",")) if args.only else None
    variants = [v for v in m["variants"] if not only or v["name"] in only]
    if not variants:
        raise SystemExit("no variants selected")

    results = []
    for v in variants:
        exe = build_variant(v, m, base, args.rebuild, args.no_build, args.dry_run)
        cmd = [exe] + [str(a) for a in v.get("args", [])]
        if args.dry_run:
            print("[run] " + " ".join(shlex.quote(c) for c in cmd))
            continue
        per_run, first_stdout = [], ""
        for r in range(repeat):
            out, err, wall = run_cmd(cmd, base, args.timeout, v["name"])
            if r == 0:
                first_stdout = out
            kv = parse_kv(out)
            if "time_ms" not in kv:
                raise SystemExit("[%s] stdout has no time_ms= field:\n%s\n%s"
                                 % (v["name"], out[-2000:], err[-2000:]))
            kv["_wall_s"] = wall
            per_run.append(kv)

        fields = sorted({k for kv in per_run for k in kv if not k.startswith("_")})
        agg_fields = {k: stats([kv[k] for kv in per_run if k in kv]) for k in fields}
        t = agg_fields["time_ms"]["median"]
        flops = v.get("flops")
        nbytes = v.get("bytes")
        rec = {
            "name": v["name"],
            "description": v.get("description", ""),
            "exe": os.path.relpath(exe, base) if os.path.isabs(exe) else exe,
            "args": v.get("args", []),
            "runs": repeat,
            "raw_runs": per_run,
            "stats": agg_fields,
            "time_ms": t,
            "time_ms_min": agg_fields["time_ms"]["min"],
            "time_ms_max": agg_fields["time_ms"]["max"],
            "time_cv_pct": (100.0 * agg_fields["time_ms"]["stdev"] / t) if t else 0.0,
            "flops": flops,
            "bytes": nbytes,
        }
        if flops:
            rec["gflops"] = flops / (t * 1e6)
            rec["tflops"] = flops / (t * 1e9)
            if "gflops" in agg_fields:
                rec["gflops_self_reported_median"] = agg_fields["gflops"]["median"]
        if nbytes:
            rec["gbps"] = nbytes / (t * 1e6)
        if "checksum" in agg_fields:
            rec["checksum_median"] = agg_fields["checksum"]["median"]
        rec["stdout_sample"] = first_stdout.strip()
        results.append(rec)

    # speedups
    base_name = m.get("baseline")
    baseline = next((r for r in results if r["name"] == base_name), results[0])
    for r in results:
        r["speedup_vs_baseline"] = (baseline["time_ms"] / r["time_ms"]) if r["time_ms"] else None
        r["baseline_name"] = baseline["name"]

    payload = {
        "manifest": os.path.relpath(mpath, base),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "repeat_per_variant": repeat,
        "baseline": baseline["name"],
        "variants": results,
    }

    # ---- markdown table ------------------------------------------------------
    cols = ["variant", "time_ms", "GFLOPS", "GB/s", "speedup", "CV%"]
    lines = []
    title = args.title or m.get("title") or os.path.basename(base)
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in results:
        lines.append("| %s | %.4f | %.1f | %s | %.2fx | %.1f |" % (
            r["name"], r["time_ms"],
            r.get("gflops", 0.0),
            ("%.1f" % r["gbps"]) if "gbps" in r else "-",
            r["speedup_vs_baseline"] or 0.0,
            r["time_cv_pct"]))
    table = "\n".join(lines)
    payload["title"] = title
    payload["table_markdown"] = table

    print()
    print("### %s" % title)
    print(table)
    print()

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print("JSON written to %s" % args.json)
    if args.md:
        with open(args.md, "w", encoding="utf-8") as f:
            f.write("### %s\n\n%s\n" % (title, table))
        print("Markdown written to %s" % args.md)


if __name__ == "__main__":
    main()
