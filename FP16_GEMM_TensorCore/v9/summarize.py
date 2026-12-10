#!/usr/bin/env python3
"""Summarise the v9 geometry sweep (logs/run_<id>_r<k>.log) into sweep_results.csv."""

import csv
import os
import re
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))


def read_variants():
    with open(os.path.join(HERE, "variants.tsv")) as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def registers(cid):
    path = os.path.join(HERE, "logs", "build_%s.log" % cid)
    if not os.path.exists(path):
        return "", ""
    text = open(path, errors="replace").read()
    used = re.findall(r"Used (\d+) registers", text)
    spill = re.findall(r"(\d+) bytes spill stores", text)
    return (max(int(v) for v in used) if used else "",
            max(int(v) for v in spill) if spill else "")


def main():
    rows = []
    for variant in read_variants():
        cid = variant["id"]
        times, tflops, validations = [], [], []
        error = ""
        for repeat in (1, 2, 3, 4):
            path = os.path.join(HERE, "logs", "run_%s_r%d.log" % (cid, repeat))
            if not os.path.exists(path):
                continue
            text = open(path, errors="replace").read()
            match = re.search(r"Time: ([\d.]+) ms", text)
            if match:
                times.append(float(match.group(1)))
            match = re.search(r"Performance: ([\d.]+) TFLOPS", text)
            if match:
                tflops.append(float(match.group(1)))
            validations.append("PASS" if "Validation: PASS" in text else "FAIL")
            for line in text.splitlines():
                if "CUDA error" in line or "Mismatch" in line:
                    error = line.strip()[:120]
                    break
        regs, spill = registers(cid)
        status = "OK" if tflops and all(v == "PASS" for v in validations) else "FAIL"
        rows.append(
            dict(
                config_id=cid,
                cta="{}x{}x{}".format(variant["cta_m"], variant["cta_n"],
                                      variant["cta_k"]),
                warps="{}x{}".format(variant["warps_m"], variant["warps_n"]),
                stages=variant["stages"],
                raster="{}/{}".format(variant["raster_group"],
                                      variant["raster_order"]),
                min_blocks=variant["min_blocks"],
                registers=regs,
                spill_bytes=spill,
                time_ms=round(statistics.mean(times), 3) if times else "",
                time_ms_min=round(min(times), 3) if times else "",
                tflops=round(statistics.mean(tflops), 2) if tflops else "",
                tflops_min=round(min(tflops), 2) if tflops else "",
                tflops_max=round(max(tflops), 2) if tflops else "",
                repeats=len(times),
                validation="PASS" if status == "OK" else "FAIL",
                status=status,
                note=variant["note"],
                error=error,
            ))

    fields = list(rows[0].keys())
    with open(os.path.join(HERE, "sweep_results.csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    ok = sorted([row for row in rows if row["status"] == "OK"],
                key=lambda row: row["tflops"], reverse=True)
    print("{:5s} {:13s} {:7s} {:6s} {:6s} {:5s} {:>7s} {:>7s} {:>7s}".format(
        "id", "cta", "warps", "stages", "raster", "regs", "mean", "min", "max"))
    for row in ok:
        print("{:5s} {:13s} {:7s} {:6s} {:6s} {:5s} {:7.2f} {:7.2f} {:7.2f}".format(
            row["config_id"], row["cta"], row["warps"], row["stages"],
            row["raster"], str(row["registers"]), row["tflops"],
            row["tflops_min"], row["tflops_max"]))
    for row in rows:
        if row["status"] != "OK":
            print("FAIL %s: %s" % (row["config_id"], row["error"]))


if __name__ == "__main__":
    main()
