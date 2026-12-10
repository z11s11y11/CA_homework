#!/usr/bin/env python3
"""汇总 result.log 中所有 ---- RESULT <name> ---- 块, 输出对比表。
只读取真实测得的数值, 不做任何估计或改写。
"""
import re
import sys

PEAK_TFLOPS = 38.7           # RTX A6000 FP32 峰值 (38.7 TFLOPS)
PEAK_GFLOPS = PEAK_TFLOPS * 1000.0


def parse(path):
    blocks = {}
    cur = None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"^---- RESULT (\S+) ----", line)
            if m:
                cur = m.group(1)
                blocks[cur] = {}
                continue
            if line.startswith("---- END"):
                cur = None
                continue
            if cur is not None:
                m = re.match(r"^(\w[\w ()%]*(?:\(\w+\))?)\s*:\s*([-\d.eE+]+)", line)
                if m:
                    try:
                        blocks[cur][m.group(1).strip()] = float(m.group(2))
                    except ValueError:
                        pass
    return blocks


def main():
    blocks = parse(sys.argv[1] if len(sys.argv) > 1 else "result.log")
    order = [("v1_naive", "v1 全局内存直访 (baseline)"),
             ("v2_shared", "v2 + 共享内存分块"),
             ("v3_blocktile", "v3 + 寄存器分块/线程 tile"),
             ("v4_prefetch", "v4 + float4 + 双缓冲预取")]
    base = blocks.get("v1_naive", {}).get("mean_ms")
    peak = blocks.get("v1_naive", {}).get("GFLOPS(mean)")

    print("| 版本 | 优化手段 | 耗时 mean (ms) | 耗时 min (ms) | GFLOPS (mean) | 相对 v1 加速比 | 占 A6000 FP32 峰值 | 相对误差 (Frobenius) |")
    print("|---|---|---|---|---|---|---|---|")
    for key, desc in order:
        b = blocks.get(key)
        if not b:
            continue
        t = b.get("mean_ms")
        tm = b.get("min_ms")
        g = b.get("GFLOPS(mean)")
        sp = (base / t) if (base and t) else None
        pk = (g / PEAK_GFLOPS * 100.0) if g else None
        err = b.get("rel_fro_err")
        print("| %s | %s | %.2f | %.2f | %.1f | %s | %s | %s |" % (
            key, desc, t, tm, g,
            ("%.2fx" % sp) if sp else "-",
            ("%.2f%%" % pk) if pk else "-",
            ("%.2e" % err) if err is not None else "-"))

    # CPU
    cpu_n = blocks.get("cpu_naive_ijk", {})
    cpu_o = blocks.get("cpu_opt_ikj", {})
    if cpu_n:
        t = cpu_n.get("time_ms")
        g = cpu_n.get("GFLOPS")
        print()
        print("CPU naive (i-j-k, OpenMP): %.2f ms, %.2f GFLOPS" % (t, g))
        v1t = blocks.get("v1_naive", {}).get("mean_ms")
        v4t = blocks.get("v4_prefetch", {}).get("mean_ms")
        if v1t:
            print("  GPU v1 相对 CPU naive 加速比: %.1fx" % (t / v1t))
        if v4t:
            print("  GPU v4 相对 CPU naive 加速比: %.1fx" % (t / v4t))
        if cpu_o:
            print("CPU opt (i-k-j, OpenMP): %.2f ms, %.2f GFLOPS" % (
                cpu_o.get("time_ms"), cpu_o.get("GFLOPS")))


if __name__ == "__main__":
    main()
