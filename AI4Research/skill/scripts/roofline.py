#!/usr/bin/env python3
"""
roofline.py -- generic roofline / bottleneck analysis for a GPU operator.

Given the *algorithmic* FLOP count and the *minimum* DRAM traffic (bytes that
must cross the HBM interface at least once), this script reports:

  * arithmetic intensity  AI = FLOP / Byte
  * machine balance       B  = peak_FLOP/s / peak_Byte/s   (ridge point)
  * bound                 compute-bound | memory-bound
  * roofline time         t_min = max(FLOP/peak_FLOPs, Byte/peak_BW)
  * predicted ceiling     min(peak_GFLOPS, AI * peak_BW)
  * (optional) efficiency vs. an actually measured time / DRAM traffic

It also flags latency/launch-bound risk for tiny grids or sub-50us kernels.

Only the Python standard library is used.  Works for any operator (GEMM, CONV,
attention, elementwise, reduction, ...) because it only consumes FLOP and byte
counts, not operator-specific code.

Examples
--------
  # GEMM 4096^3 FP32 on A6000
  python3 roofline.py --flops 137438953472 --bytes 201326592 --gpu a6000

  # CONV2D, plus a measured time to compute achieved efficiency
  python3 roofline.py --flops 2415919104 --bytes 16924672 --gpu a6000 \
      --measured-ms 0.52 --name conv2d_n8c64h64w64k64r3s3

  # custom machine, JSON output
  python3 roofline.py --flops 1e9 --bytes 1e8 --peak-tflops 20 --peak-bw-gbs 900 \
      --json out/roofline.json
"""

import argparse
import json
import math
import sys

# Reference FP32 (non-tensor-core) peaks.  Values are vendor spec sheets /
# known measurements; override with --peak-tflops/--peak-bw-gbs when in doubt.
GPU_PRESETS = {
    "a6000": {"gpu": "NVIDIA RTX A6000", "peak_tflops": 38.7, "peak_bw_gbs": 768.0, "sm_count": 84},
    "a5000": {"gpu": "NVIDIA RTX A5000", "peak_tflops": 27.8, "peak_bw_gbs": 768.0, "sm_count": 84},
    "a100":  {"gpu": "NVIDIA A100 SXM",  "peak_tflops": 19.5, "peak_bw_gbs": 1555.0, "sm_count": 108},
    "h100":  {"gpu": "NVIDIA H100 SXM",  "peak_tflops": 67.0, "peak_bw_gbs": 3350.0, "sm_count": 132},
    "v100":  {"gpu": "NVIDIA V100 SXM",  "peak_tflops": 15.7, "peak_bw_gbs": 900.0, "sm_count": 80},
    "rtx4090": {"gpu": "NVIDIA RTX 4090", "peak_tflops": 82.6, "peak_bw_gbs": 1008.0, "sm_count": 128},
}


def analyze(args):
    peak_flops = args.peak_tflops * 1e12
    peak_bw = args.peak_bw_gbs * 1e9
    if args.flops <= 0 or args.bytes <= 0:
        raise SystemExit("--flops and --bytes must both be > 0")

    ai = args.flops / args.bytes
    balance = peak_flops / peak_bw
    t_compute = args.flops / peak_flops            # seconds
    t_memory = args.bytes / peak_bw                # seconds
    t_min = max(t_compute, t_memory)
    bound = "compute-bound" if ai >= balance else "memory-bound"
    ceiling_tflops = min(args.peak_tflops, ai * args.peak_bw_gbs / 1e3)

    out = {
        "name": args.name,
        "gpu": {"preset": args.gpu, "peak_tflops": args.peak_tflops,
                "peak_bw_gbs": args.peak_bw_gbs, "sm_count": args.sm_count},
        "workload": {"flops": args.flops, "bytes": args.bytes},
        "arithmetic_intensity_flop_per_byte": ai,
        "machine_balance_flop_per_byte": balance,
        "ridge_point": {"ai_flop_per_byte": balance, "gflops_at_ridge": args.peak_tflops * 1e3},
        "bound": bound,
        "roofline_time_ms": t_min * 1e3,
        "time_compute_roof_ms": t_compute * 1e3,
        "time_memory_roof_ms": t_memory * 1e3,
        "ceiling_gflops": ceiling_tflops * 1e3,
        "ceiling_utilization_pct": 100.0 * ceiling_tflops / args.peak_tflops,
        "efficiency": {},
        "latency_risk": False,
        "notes": [],
    }

    # --- latency / launch-overhead heuristic ---------------------------------
    if t_min * 1e3 < args.latency_threshold_ms:
        out["latency_risk"] = True
        out["notes"].append(
            "roofline time %.4f ms < %.2f ms: kernel launch/tail effects can dominate; "
            "classify as latency-bound risk and measure with many iterations."
            % (t_min * 1e3, args.latency_threshold_ms))
    if args.blocks and args.sm_count:
        waves = args.blocks / float(args.sm_count)
        out["waves"] = waves
        if waves < 2.0:
            out["latency_risk"] = True
            out["notes"].append(
                "only %.2f blocks per SM (waves<2): occupancy/tail effects likely; "
                "increase grid parallelism (split-K, smaller output tiles)." % waves)

    # --- measured efficiency -------------------------------------------------
    if args.measured_ms and args.measured_ms > 0:
        measured_s = args.measured_ms / 1e3
        achieved_flops = args.flops / measured_s
        achieved_tflops = achieved_flops / 1e12
        # If the user measured real DRAM traffic, use it; else use minimum bytes.
        eff_bytes = args.measured_dram_bytes if args.measured_dram_bytes else args.bytes
        achieved_bw = eff_bytes / measured_s / 1e9
        eff_ai = args.flops / eff_bytes
        out["efficiency"] = {
            "measured_ms": args.measured_ms,
            "achieved_tflops": achieved_tflops,
            "achieved_bw_gbs": achieved_bw,
            "achieved_ai_flop_per_byte": eff_ai,
            "pct_of_roofline_time": 100.0 * t_min / measured_s,
            "pct_of_peak_tflops": 100.0 * achieved_tflops / args.peak_tflops,
            "pct_of_peak_bw": 100.0 * achieved_bw / args.peak_bw_gbs,
            "dram_traffic_source": "measured" if args.measured_dram_bytes else "minimum",
        }
        if achieved_tflops > args.peak_tflops * 1.05:
            out["notes"].append(
                "achieved TFLOPS exceeds FP32 peak by >5%: the kernel probably uses "
                "TF32/tensor cores or the peak preset is wrong; re-check the peak value.")
        if args.measured_dram_bytes and eff_ai < balance and achieved_bw > 0.8 * args.peak_bw_gbs:
            out["notes"].append(
                "actual AI %.1f < ridge %.1f and DRAM BW is near peak: genuinely memory-bound. "
                "Reduce traffic (fusion/tiling/reuse) before touching the math pipeline." % (eff_ai, balance))
        if args.measured_dram_bytes and eff_ai >= balance:
            out["notes"].append(
                "with real traffic the kernel is compute-bound (AI %.1f >= ridge %.1f): "
                "optimize instruction mix/occupancy rather than bytes." % (eff_ai, balance))

    out["suggested_catalog_entries"] = suggest_catalog(ai, balance, out)
    return out


def suggest_catalog(ai, balance, out):
    """Map the bottleneck to entries of the SKILL.md optimization catalog."""
    tips = []
    if ai < balance:
        tips += ["coalescing", "shared-memory-tiling", "vectorized-loads",
                 "operator-fusion", "read-only-cache"]
    else:
        tips += ["register-tiling", "loop-unrolling", "shared-memory-tiling",
                 "double-buffering/cp.async", "occupancy-tuning"]
    if ai < 1.0:
        tips.append("reduce-traffic-first (fusion / on-the-fly recompute)")
    if out.get("latency_risk"):
        tips.append("increase-grid-parallelism (split-K / smaller tiles)")
    # de-duplicate, keep order
    seen, uniq = set(), []
    for t in tips:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def render_text(r):
    w = r["workload"]
    e = r["efficiency"]
    lines = []
    lines.append("=" * 68)
    lines.append("Roofline analysis: %s" % (r["name"] or "(unnamed)"))
    lines.append("=" * 68)
    lines.append("GPU                 : %s (peak %.1f TFLOPS FP32, %.1f GB/s, %d SMs)"
                 % (r["gpu"]["gpu"], r["gpu"]["peak_tflops"], r["gpu"]["peak_bw_gbs"], r["gpu"]["sm_count"]))
    lines.append("Work                : %.4g FLOP, %.4g Byte (minimum DRAM traffic)"
                 % (w["flops"], w["bytes"]))
    lines.append("Arithmetic intensity: %.2f FLOP/Byte" % r["arithmetic_intensity_flop_per_byte"])
    lines.append("Machine balance     : %.2f FLOP/Byte (ridge point)" % r["machine_balance_flop_per_byte"])
    lines.append("Bottleneck          : %s" % r["bound"].upper())
    lines.append("Roofline time       : %.6f ms  (compute roof %.6f ms, memory roof %.6f ms)"
                 % (r["roofline_time_ms"], r["time_compute_roof_ms"], r["time_memory_roof_ms"]))
    lines.append("Ceiling             : %.1f GFLOPS (%.1f%% of peak)"
                 % (r["ceiling_gflops"], r["ceiling_utilization_pct"]))
    if e:
        lines.append("-" * 68)
        lines.append("Measured            : %.4f ms -> %.1f GFLOPS, %.1f GB/s (traffic: %s)"
                     % (e["measured_ms"], e["achieved_tflops"] * 1e3, e["achieved_bw_gbs"],
                        e["dram_traffic_source"]))
        lines.append("Efficiency          : %.1f%% of roofline time, %.1f%% of peak FLOPs, %.1f%% of peak BW"
                     % (e["pct_of_roofline_time"], e["pct_of_peak_tflops"], e["pct_of_peak_bw"]))
    lines.append("Suggested catalog   : %s" % ", ".join(r["suggested_catalog_entries"]))
    if r["notes"]:
        lines.append("-" * 68)
        for n in r["notes"]:
            lines.append("[note] " + n)
    lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="Generic roofline / bottleneck analysis")
    ap.add_argument("--flops", type=float, required=True, help="algorithmic FLOP count")
    ap.add_argument("--bytes", type=float, required=True,
                    help="minimum DRAM bytes that must move (inputs read once + outputs written once)")
    ap.add_argument("--gpu", default="a6000", choices=sorted(GPU_PRESETS), help="hardware preset")
    ap.add_argument("--peak-tflops", type=float, default=None, help="override FP32 peak TFLOPS")
    ap.add_argument("--peak-bw-gbs", type=float, default=None, help="override peak HBM GB/s")
    ap.add_argument("--sm-count", type=int, default=None)
    ap.add_argument("--name", default="")
    ap.add_argument("--measured-ms", type=float, default=None, help="actually measured kernel time")
    ap.add_argument("--measured-dram-bytes", type=float, default=None,
                    help="actual DRAM traffic from ncu (dram__bytes.sum), if available")
    ap.add_argument("--blocks", type=int, default=None, help="grid size (blocks), for waves estimate")
    ap.add_argument("--latency-threshold-ms", type=float, default=0.05)
    ap.add_argument("--json", default=None, help="write JSON result to this path")
    args = ap.parse_args()

    preset = GPU_PRESETS[args.gpu]
    if args.peak_tflops is None:
        args.peak_tflops = preset["peak_tflops"]
    if args.peak_bw_gbs is None:
        args.peak_bw_gbs = preset["peak_bw_gbs"]
    if args.sm_count is None:
        args.sm_count = preset["sm_count"]

    result = analyze(args)
    result["gpu"]["gpu"] = preset["gpu"]
    sys.stdout.write(render_text(result))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("JSON written to %s" % args.json)


if __name__ == "__main__":
    main()
