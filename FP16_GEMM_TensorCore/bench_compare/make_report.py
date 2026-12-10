#!/usr/bin/env python3
"""Render comparison.csv into the markdown tables used by comparison.md."""

import csv
import os
from collections import OrderedDict

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    rows = list(csv.DictReader(open(os.path.join(HERE, "comparison.csv"))))
    shapes = OrderedDict()
    for row in rows:
        key = (int(row["shape_m"]), int(row["shape_n"]), int(row["shape_k"]))
        shapes.setdefault(key, []).append(row)

    for (m, n, k), entries in shapes.items():
        names = []
        for entry in entries:
            if entry["impl"] not in names:
                names.append(entry["impl"])

        stats = OrderedDict()
        best = 0.0
        for name in names:
            values = [float(e["tflops"]) for e in entries
                      if e["impl"] == name and e["tflops"] not in ("NA", "")]
            validations = [e["validation"] for e in entries if e["impl"] == name]
            if not values:
                stats[name] = None
                continue
            stats[name] = dict(
                values=values,
                mean=sum(values) / len(values),
                worst=min(values),
                best=max(values),
                validation=("PASS" if all(v == "PASS" for v in validations)
                            else "FAIL"),
            )
            best = max(best, stats[name]["mean"])

        print("\n### shape %dx%dx%d\n" % (m, n, k))
        print("| 实现 | " + " | ".join("round%d" % (i + 1) for i in
                                       range(len(next(iter(
                                           [s for s in stats.values() if s]))["values"])))
              + " | mean TFLOPS | max | min | 相对最优 | 校验 |")
        print("| --- | " + " | ".join("---:" for _ in range(
            len(next(iter([s for s in stats.values() if s]))["values"]))) +
            " | ---: | ---: | ---: | ---: | --- |")
        for name, stat in stats.items():
            if stat is None:
                print("| %s | 不支持该形状 | | | | | | | |" % name)
                continue
            values = " | ".join("%.2f" % value for value in stat["values"])
            print("| %s | %s | %.2f | %.2f | %.2f | %.1f%% | %s |" % (
                name, values, stat["mean"], stat["best"], stat["worst"],
                100.0 * stat["mean"] / best, stat["validation"]))

        supported = [(name, stat) for name, stat in stats.items()
                     if stat is not None]
        supported.sort(key=lambda item: item[1]["mean"], reverse=True)
        if supported:
            top = supported[0]
            print("\n最高：%s %.2f TFLOPS (mean) / %.2f (min)" % (
                top[0], top[1]["mean"], top[1]["worst"]))
            for name, stat in supported[1:]:
                print("- %s: %+.1f%% vs %s" % (
                    name, 100.0 * (stat["mean"] / top[1]["mean"] - 1.0),
                    top[0]))


if __name__ == "__main__":
    main()
