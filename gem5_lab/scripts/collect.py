#!/usr/bin/env python3
"""从 gem5 的 stats.txt 中抽取 GEMM 实验关心的指标，汇总成 CSV / JSON / Markdown。

用法：
    python3 scripts/collect.py gem5_lab/results
    python3 scripts/collect.py gem5_lab/results -o gem5_lab/results/summary.csv \
                                               -j gem5_lab/results/summary.json

每个 run 目录命名约定为：
    <binary>__<cache_profile>__<cpu>
例如：
    gemm_blocked__l1d32k_l2_512k_l3_4m__TimingSimple

注意：gem5 本身不输出 hitRate，只有 overallHits / overallMisses，
本脚本自行计算命中率。
"""
import argparse
import csv
import json
import os
import re
import sys

# 每行形如:  "system.cpu.numCycles   33758402   # Number of cpu cycles ..."
# 注意：行尾还有注释，因此不能锚定到行尾。
LINE_RE = re.compile(r"^(\S+)\s+(-?[\d.eE+\-]+)")

# stats.txt 里的原始 key
RAW_KEYS = {
    "simSeconds": "simSeconds",
    "system.cpu.numCycles": "numCycles",
    "simInsts": "numInsts",  # 等价于 system.cpu.commitStats0.numInsts
    "system.cpu.ipc": "ipc",
    "system.cpu.cpi": "cpi",
    "system.cpu.dcache.overallHits::total": "l1d_hits",
    "system.cpu.dcache.overallMisses::total": "l1d_misses",
    "system.cpu.icache.overallHits::total": "l1i_hits",
    "system.cpu.icache.overallMisses::total": "l1i_misses",
    "system.l2cache.overallHits::total": "l2_hits",
    "system.l2cache.overallMisses::total": "l2_misses",
    "system.l3cache.overallHits::total": "l3_hits",
    "system.l3cache.overallMisses::total": "l3_misses",
    "system.mem_ctrl.dram.numReads::total": "dram_reads",
    "system.mem_ctrl.dram.bytesRead::total": "dram_bytes_read",
}

M, N, K = 128, 128, 80
FLOPS = 2.0 * M * N * K


def parse_stats(path):
    stats = {}
    with open(path, "r", errors="replace") as f:
        for line in f:
            m = LINE_RE.match(line.strip())
            if m:
                try:
                    stats[m.group(1)] = float(m.group(2))
                except ValueError:
                    # 少数统计量可能是 nan（例如无流量时的带宽）
                    stats[m.group(1)] = None
    return stats


def hit_rate(hits, misses):
    total = (hits or 0) + (misses or 0)
    if total <= 0:
        return None
    return (hits or 0) / total


def meta_from_name(name):
    parts = name.split("__")
    binary = parts[0] if parts else name
    profile = parts[1] if len(parts) > 1 else ""
    cpu = parts[2] if len(parts) > 2 else ""
    return binary, profile, cpu


def collect(root):
    rows = []
    for name in sorted(os.listdir(root)):
        run_dir = os.path.join(root, name)
        stats_path = os.path.join(run_dir, "stats.txt")
        if not os.path.isfile(stats_path):
            continue
        stats = parse_stats(stats_path)
        if "system.cpu.numCycles" not in stats:
            continue
        binary, profile, cpu = meta_from_name(name)
        row = {"run": name, "binary": binary, "cache_profile": profile,
               "cpu": cpu}
        for key, short in RAW_KEYS.items():
            row[short] = stats.get(key)
        row["l1d_hit_rate"] = hit_rate(row["l1d_hits"], row["l1d_misses"])
        row["l1i_hit_rate"] = hit_rate(row["l1i_hits"], row["l1i_misses"])
        row["l2_hit_rate"] = hit_rate(row["l2_hits"], row["l2_misses"])
        row["l3_hit_rate"] = hit_rate(row["l3_hits"], row["l3_misses"])
        sec = row.get("simSeconds")
        row["GFLOPS"] = (FLOPS / sec / 1e9) if sec else None
        rows.append(row)
    return rows


def fmt(v, nd=4):
    if v is None:
        return "-"
    if isinstance(v, float):
        if v == 0:
            return "0"
        if abs(v) >= 1e6 or abs(v) < 1e-3:
            return "%.4e" % v
        return ("%." + str(nd) + "f") % v
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("-o", "--out")
    ap.add_argument("-j", "--json")
    args = ap.parse_args()

    rows = collect(args.root)
    if not rows:
        print("没有找到可解析的 stats.txt：%s" % args.root)
        return 1

    cols = ["run", "binary", "cache_profile", "cpu", "simSeconds", "numCycles",
            "numInsts", "ipc", "l1d_hit_rate", "l2_hit_rate", "l3_hit_rate",
            "l1d_misses", "l2_misses", "dram_reads", "GFLOPS"]

    if args.out:
        with open(args.out, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for r in rows:
                w.writerow([fmt(r.get(c), 6) for c in cols])
        print("已写出 CSV: %s" % args.out)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(rows, f, indent=2)
        print("已写出 JSON: %s" % args.json)

    header = ["run", "simSeconds", "numCycles", "ipc", "l1d_hit_rate",
              "l2_hit_rate", "l3_hit_rate", "GFLOPS"]
    print("\t".join(header))
    for r in rows:
        print("\t".join([str(r["run"])] + [fmt(r.get(c)) for c in header[1:]]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
