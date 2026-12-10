import csv, io, os, sys

TAGS = [("v1", "v1_naive"), ("v2", "v2_shared"), ("v4", "v4_prefetch")]


def load(tag):
    rows, started = [], False
    fn = "ncu_%s_raw.txt" % tag
    if not os.path.exists(fn):
        return {}
    with open(fn, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith('"ID"'):
                started = True
            if started and (line.startswith('"0"') or line.startswith('"ID"')):
                rows.append(line)
    if not rows:
        return {}
    rdr = csv.reader(io.StringIO("".join(rows)))
    hdr = next(rdr)
    out = {}
    for r in rdr:
        d = dict(zip(hdr, r))
        met, val, unit = d.get("Metric Name", ""), d.get("Metric Value", ""), d.get("Metric Unit", "")
        if met:
            out[met] = (val, unit)
        elif d.get("Section Name", "").startswith("SpeedOfLight") and d.get("Rule Name") == "SOLBottleneck":
            out["_sol"] = (d.get("Rule Description", ""), "")
    return out


def num(v):
    try:
        return float(v.replace(",", ""))
    except Exception:
        return None


def main():
    data = {t: load(t) for t, _ in TAGS}
    names = {t: n for t, n in TAGS}

    def g(tag, k):
        return data[tag].get(k, ("-", ""))[0]

    rows_def = [
        ("Duration (ms)", "Duration", 1e6, "%.3f"),
        ("Compute (SM) Throughput (%)", "Compute (SM) Throughput", 1, "%.2f"),
        ("Memory Throughput (%)  [max of pipes]", "Memory Throughput", 1, "%.2f"),
        ("L1/TEX Cache Throughput (%)", "L1/TEX Cache Throughput", 1, "%.2f"),
        ("L2 Cache Throughput (%)", "L2 Cache Throughput", 1, "%.2f"),
        ("DRAM Throughput (%)", "DRAM Throughput", 1, "%.2f"),
        ("L1/TEX Hit Rate (%)", "L1/TEX Hit Rate", 1, "%.2f"),
        ("L2 Hit Rate (%)", "L2 Hit Rate", 1, "%.2f"),
        ("Achieved Occupancy (%)", "Achieved Occupancy", 1, "%.2f"),
        ("Theoretical Occupancy (%)", "Theoretical Occupancy", 1, "%.2f"),
        ("Achieved Active Warps/SM", "Achieved Active Warps Per SM", 1, "%.2f"),
        ("Block Limit Registers", "Block Limit Registers", 1, "%.0f"),
        ("Block Limit Shared Mem", "Block Limit Shared Mem", 1, "%.0f"),
        ("Block Limit Warps", "Block Limit Warps", 1, "%.0f"),
        ("SM Frequency (GHz)", "SM Frequency", 1e9, "%.3f"),
        ("DRAM Frequency (GHz)", "DRAM Frequency", 1e9, "%.3f"),
        ("Elapsed Cycles", "Elapsed Cycles", 1, "%.0f"),
    ]

    out = []
    out.append("| 指标 | " + " | ".join(names[t] for t, _ in TAGS) + " |")
    out.append("|---|" + "---|" * len(TAGS))
    for label, key, scale, fmt in rows_def:
        cells = []
        for t, _ in TAGS:
            v = num(g(t, key))
            cells.append(fmt % (v / scale) if v is not None else "-")
        out.append("| %s | %s |" % (label, " | ".join(cells)))

    print("\n".join(out))
    print()
    for t, _ in TAGS:
        print("[%s] SOL 结论: %s" % (names[t], data[t].get("_sol", ("", ""))[0]))
        print()


if __name__ == "__main__":
    main()
