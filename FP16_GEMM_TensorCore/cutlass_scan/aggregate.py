#!/usr/bin/env python3
"""Aggregate the CUTLASS scan logs into scan_results.csv / scan_runs.csv.

Inputs : configs.tsv, logs/compile_<id>.log, logs/run_<id>_r<k>.log
Outputs: scan_runs.csv     one row per (config, repeat)
         scan_results.csv  one row per config (mean/min/max over repeats)
         scan_summary.md   markdown table sorted by mean TFLOPS
"""

import csv
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

SWIZZLE = {
    "0": "Identity<>",
    "1": "Horizontal",
    "2": "Identity<2>",
    "3": "Identity<3>",
    "4": "Identity<4>",
}
ACC = {"0": "f16", "1": "f32"}


def read_configs():
    configs = []
    with open(os.path.join(HERE, "configs.tsv")) as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            configs.append(row)
    return configs


def compile_info(cid):
    status_path = os.path.join(HERE, "logs", "compile_status_%s.txt" % cid)
    log_path = os.path.join(HERE, "logs", "compile_%s.log" % cid)
    status = None
    if os.path.exists(status_path):
        status = open(status_path).read().strip()
    registers = ""
    spill = ""
    error = ""
    if os.path.exists(log_path):
        text = open(log_path, errors="replace").read()
        found = re.findall(r"Used (\d+) registers", text)
        if found:
            registers = max(int(value) for value in found)
        spills = re.findall(r"(\d+) bytes spill stores", text)
        if spills:
            spill = max(int(value) for value in spills)
        for line in text.splitlines():
            if "error:" in line or "Error" in line:
                error = line.strip()
                break
    return status, registers, spill, error


def run_info(cid, repeat):
    path = os.path.join(HERE, "logs", "run_%s_r%d.log" % (cid, repeat))
    if not os.path.exists(path):
        return None
    text = open(path, errors="replace").read()
    row = {
        "time_ms": "",
        "tflops": "",
        "validation": "FAIL",
        "error": "",
    }
    match = re.search(r"Time: ([\d.]+) ms", text)
    if match:
        row["time_ms"] = float(match.group(1))
    match = re.search(r"Performance: ([\d.]+) TFLOPS", text)
    if match:
        row["tflops"] = float(match.group(1))
    if "Validation: PASS" in text:
        row["validation"] = "PASS"
    for line in text.splitlines():
        if "CUDA error" in line or "Mismatch" in line or "error" in line.lower():
            row["error"] = line.strip()[:160]
            break
    return row


def main():
    configs = read_configs()
    runs = []
    results = []

    for cfg in configs:
        cid = cfg["id"]
        status, registers, spill, compile_error = compile_info(cid)
        valid_times = []
        valid_tflops = []
        validations = []
        error = ""
        for repeat in (1, 2, 3, 4, 5):
            info = run_info(cid, repeat)
            if info is None:
                continue
            runs.append(
                {
                    "config_id": cid,
                    "repeat": repeat,
                    "time_ms": info["time_ms"],
                    "tflops": info["tflops"],
                    "validation": info["validation"],
                    "error": info["error"],
                }
            )
            if isinstance(info["time_ms"], float):
                valid_times.append(info["time_ms"])
            if isinstance(info["tflops"], float):
                valid_tflops.append(info["tflops"])
            validations.append(info["validation"])
            if info["error"] and not error:
                error = info["error"]

        compiled = status == "0"
        if not compiled:
            state = "COMPILE_FAIL"
        elif not valid_times:
            state = "RUN_FAIL"
        elif all(value == "PASS" for value in validations):
            state = "OK"
        else:
            state = "VALIDATION_FAIL"

        results.append(
            {
                "config_id": cid,
                "tb_m": cfg["tb_m"],
                "tb_n": cfg["tb_n"],
                "tb_k": cfg["tb_k"],
                "warp_m": cfg["warp_m"],
                "warp_n": cfg["warp_n"],
                "warp_k": cfg["warp_k"],
                "stages": cfg["stages"],
                "swizzle": SWIZZLE.get(cfg["swizzle"], cfg["swizzle"]),
                "accum": ACC.get(cfg["acc"], cfg["acc"]),
                "smem_kb": cfg["smem_kb"],
                "registers": registers,
                "spill_bytes": spill,
                "time_ms": round(statistics.mean(valid_times), 3) if valid_times else "",
                "time_ms_min": round(min(valid_times), 3) if valid_times else "",
                "time_ms_max": round(max(valid_times), 3) if valid_times else "",
                "tflops": round(statistics.mean(valid_tflops), 3) if valid_tflops else "",
                "tflops_min": round(min(valid_tflops), 3) if valid_tflops else "",
                "tflops_max": round(max(valid_tflops), 3) if valid_tflops else "",
                "repeats": len(valid_times),
                "validation": "PASS" if state == "OK" else "FAIL",
                "status": state,
                "note": cfg["note"],
                "error": error or compile_error,
            }
        )

    result_fields = [
        "config_id", "tb_m", "tb_n", "tb_k", "warp_m", "warp_n", "warp_k",
        "stages", "swizzle", "accum", "smem_kb", "registers", "spill_bytes",
        "time_ms", "time_ms_min", "time_ms_max", "tflops", "tflops_min",
        "tflops_max", "repeats", "validation", "status", "note", "error",
    ]
    with open(os.path.join(HERE, "scan_results.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=result_fields)
        writer.writeheader()
        writer.writerows(results)

    with open(os.path.join(HERE, "scan_runs.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["config_id", "repeat", "time_ms", "tflops",
                        "validation", "error"])
        writer.writeheader()
        writer.writerows(runs)

    ok = [row for row in results if row["status"] == "OK"]
    ok.sort(key=lambda row: row["tflops"], reverse=True)
    lines = [
        "| rank | config | TB | warp | stages | swizzle | acc | regs | smem/KiB | mean TFLOPS | min TFLOPS | mean ms |",
        "| ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for rank, row in enumerate(ok, start=1):
        lines.append(
            "| {} | {} | {}x{}x{} | {}x{}x{} | {} | {} | {} | {} | {} | {:.2f} | {:.2f} | {:.3f} |".format(
                rank, row["config_id"], row["tb_m"], row["tb_n"], row["tb_k"],
                row["warp_m"], row["warp_n"], row["warp_k"], row["stages"],
                row["swizzle"], row["accum"], row["registers"], row["smem_kb"],
                row["tflops"], row["tflops_min"], row["time_ms"]))

    failed = [row for row in results if row["status"] != "OK"]
    lines.append("")
    lines.append("failed / rejected: %d" % len(failed))
    for row in failed:
        lines.append(
            "- {} {}x{}x{} warp {}x{}x{} stages {}: {} {}".format(
                row["config_id"], row["tb_m"], row["tb_n"], row["tb_k"],
                row["warp_m"], row["warp_n"], row["warp_k"], row["stages"],
                row["status"], row["error"]))
    with open(os.path.join(HERE, "scan_summary.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")

    print("configs: %d  ok: %d  failed: %d" % (len(results), len(ok), len(failed)))
    for row in ok[:10]:
        print("  {} {:>8.2f} TFLOPS  {}x{}x{} warp {}x{}x{} s{} {}".format(
            row["config_id"], row["tflops"], row["tb_m"], row["tb_n"],
            row["tb_k"], row["warp_m"], row["warp_n"], row["warp_k"],
            row["stages"], row["swizzle"]))


if __name__ == "__main__":
    sys.exit(main())
