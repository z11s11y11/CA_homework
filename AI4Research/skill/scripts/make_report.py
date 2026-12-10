#!/usr/bin/env python3
"""
make_report.py -- turn benchmark / roofline / verification JSON files into one
markdown report section.  Operator-agnostic: it only consumes the JSON schemas
emitted by benchmark.py, roofline.py and verify.py.

Usage:
  python3 make_report.py \
      --bench results/bench_gemm.json results/bench_conv2d.json \
      --roofline results/roofline_gemm.json results/roofline_conv2d.json \
      --verify results/verify_gemm.json results/verify_conv2d.json \
      --title "Skill validation" --out results/tables.md

Only the Python standard library is required.
"""

import argparse
import json
import os


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f), p


def bench_section(d, path):
    name = d.get("title")
    if not name:
        name = d.get("manifest", os.path.basename(path))
        if os.path.basename(name) == "manifest.json":
            name = os.path.basename(os.path.dirname(os.path.dirname(path)))
    if d.get("baseline"):
        name += " (baseline: %s)" % d["baseline"]
    lines = ["#### `%s`" % name, "",
             "| variant | time (ms) | GFLOPS | GB/s | speedup vs %s | CV%% |"
             % d.get("baseline", "baseline"),
             "|---|---:|---:|---:|---:|---:|"]
    for v in d["variants"]:
        lines.append("| %s | %.4f | %.1f | %s | %.2fx | %.1f |" % (
            v["name"], v["time_ms"], v.get("gflops", 0.0),
            ("%.1f" % v["gbps"]) if "gbps" in v else "-",
            v.get("speedup_vs_baseline") or 0.0, v.get("time_cv_pct", 0.0)))
    return "\n".join(lines)


def roofline_section(d, path):
    lines = ["#### %s" % (d.get("name") or os.path.basename(path)), "",
             "| metric | value |", "|---|---:|",
             "| arithmetic intensity | %.2f FLOP/Byte |" % d["arithmetic_intensity_flop_per_byte"],
             "| machine balance (ridge) | %.2f FLOP/Byte |" % d["machine_balance_flop_per_byte"],
             "| bottleneck | **%s** |" % d["bound"],
             "| roofline time | %.4f ms |" % d["roofline_time_ms"],
             "| ceiling | %.1f GFLOPS |" % d["ceiling_gflops"]]
    e = d.get("efficiency") or {}
    if e:
        lines.append("| measured | %.4f ms -> %.1f GFLOPS, %.1f GB/s |"
                     % (e["measured_ms"], e["achieved_tflops"] * 1e3, e["achieved_bw_gbs"]))
        lines.append("| efficiency | %.1f%% of roofline, %.1f%% of peak FLOPs |"
                     % (e["pct_of_roofline_time"], e["pct_of_peak_tflops"]))
    return "\n".join(lines)


def verify_section(d, path):
    return ("| %s | %d | %.3e | %.3e | %.3e | %s |" % (
        d.get("label") or os.path.basename(path), d["numel"], d["max_abs_error"],
        d["max_rel_error"], d["rmse"], "PASS" if d["pass"] else "**FAIL**"))


def main():
    ap = argparse.ArgumentParser(description="Aggregate benchmark JSON into markdown")
    ap.add_argument("--bench", nargs="*", default=[])
    ap.add_argument("--roofline", nargs="*", default=[])
    ap.add_argument("--verify", nargs="*", default=[])
    ap.add_argument("--title", default="Results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = ["## %s" % args.title, ""]

    if args.bench:
        out += ["### Benchmarks", ""]
        for p in args.bench:
            d, path = load(p)
            out += [bench_section(d, path), ""]

    if args.roofline:
        out += ["### Roofline analysis", ""]
        for p in args.roofline:
            d, path = load(p)
            out += [roofline_section(d, path), ""]

    if args.verify:
        out += ["### Correctness vs reference", "",
                "| case | elements | max abs | max rel | rmse | result |",
                "|---|---:|---:|---:|---:|---|"]
        for p in args.verify:
            d, path = load(p)
            out.append(verify_section(d, path))
        out.append("")

    text = "\n".join(out)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
        print("\nMarkdown written to %s" % args.out)


if __name__ == "__main__":
    main()
