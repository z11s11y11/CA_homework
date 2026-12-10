#!/usr/bin/env python3
"""Generate the CUTLASS configuration sweep for the RTX A6000 (SM 8.6).

Column layout of configs.tsv:
  id  tb_m tb_n tb_k  warp_m warp_n warp_k  stages  swizzle  acc  smem_kb  note

swizzle: 0 Identity<>  1 Horizontal  2 Identity<2>  3 Identity<3>  4 Identity<4>
acc    : 0 FP16 accumulation, 1 FP32 accumulation
smem_kb: predicted per-CTA shared memory, (tb_m + tb_n) * tb_k * 2 * stages
"""

import itertools

CONFIGS = []


def add(tb, warp, stages, swz=0, acc=0, note=""):
    CONFIGS.append(
        dict(tb=tb, warp=warp, stages=stages, swz=swz, acc=acc, note=note))


# ---------------------------------------------------------------- 128x128x32
for warp in [(64, 64, 32), (32, 64, 32), (64, 32, 32)]:
    for st in (2, 3, 4, 5):
        add((128, 128, 32), warp, st)
for st in (3, 4):
    add((128, 128, 32), (32, 32, 32), st)

# ---------------------------------------------------------------- 256x128x32
for st in (2, 3, 4):
    add((256, 128, 32), (64, 64, 32), st)
for warp in [(32, 64, 32), (64, 32, 32)]:
    for st in (3, 4):
        add((256, 128, 32), warp, st)
add((256, 128, 32), (64, 128, 32), 3)

# ---------------------------------------------------------------- 128x256x32
for st in (2, 3, 4):
    add((128, 256, 32), (64, 64, 32), st)
for warp in [(64, 32, 32), (32, 64, 32)]:
    for st in (3, 4):
        add((128, 256, 32), warp, st)

# ---------------------------------------------------------------- 256x64x32
for st in (2, 3, 4):
    add((256, 64, 32), (64, 64, 32), st)
for warp in [(32, 64, 32), (64, 32, 32), (32, 32, 32)]:
    for st in (3, 4):
        add((256, 64, 32), warp, st)

# ---------------------------------------------------------------- 64x256x32
for st in (2, 3, 4):
    add((64, 256, 32), (64, 64, 32), st)
for warp in [(32, 64, 32), (64, 32, 32)]:
    for st in (3, 4):
        add((64, 256, 32), warp, st)

# ---------------------------------------------------------------- 128x128x64
for warp in [(64, 64, 64), (32, 64, 64), (64, 64, 32), (64, 32, 64)]:
    for st in (2, 3):
        add((128, 128, 64), warp, st)

# ---------------------------------------------------------------- 256x128x64
for warp in [(64, 64, 64), (64, 64, 32)]:
    add((256, 128, 64), warp, 2)
# deliberately over the 99 KiB limit, kept to document the failure mode
add((256, 128, 64), (64, 64, 64), 3, note="expected smem-overflow")
add((256, 128, 64), (64, 64, 64), 4, note="expected smem-overflow")

# ---------------------------------------------------------------- 256x64x64
for warp in [(64, 64, 64), (64, 64, 32)]:
    add((256, 64, 64), warp, 2)
add((256, 64, 64), (64, 64, 64), 3, note="expected smem-overflow")

# ---------------------------------------------------------------- 64x128x32
for warp in [(64, 64, 32), (32, 64, 32), (64, 32, 32)]:
    for st in (3, 4, 5):
        add((64, 128, 32), warp, st)

# ---------------------------------------------------------------- 128x64x32
for warp in [(64, 64, 32), (32, 64, 32), (64, 32, 32)]:
    for st in (3, 4, 5):
        add((128, 64, 32), warp, st)

# ------------------------------------------- non power of two threadblock tile
for warp in [(64, 64, 32), (32, 64, 32), (64, 32, 32)]:
    for st in (3, 4):
        add((192, 128, 32), warp, st)
for warp in [(64, 64, 32), (64, 32, 32)]:
    for st in (3, 4):
        add((128, 192, 32), warp, st)
for warp in [(64, 64, 32), (96, 64, 32)]:
    for st in (3, 4):
        add((192, 192, 32), warp, st)
# warp_m = 96 is a multiple of the 16-row MMA instruction but not of 64
add((192, 128, 32), (96, 64, 32), 3, note="warp_m=96")

# ---------------------------------------------------------------- 256x256x32
for st in (2, 3):
    add((256, 256, 32), (64, 64, 32), st)

# ---------------------------------------------------------------- write out
rows = []
for index, cfg in enumerate(CONFIGS, start=1):
    tb = cfg["tb"]
    warp = cfg["warp"]
    smem_kb = (tb[0] + tb[1]) * tb[2] * 2 * cfg["stages"] / 1024.0
    rows.append(
        "{id}\t{tb0}\t{tb1}\t{tb2}\t{w0}\t{w1}\t{w2}\t{st}\t{swz}\t{acc}\t"
        "{smem:.0f}\t{note}".format(
            id="c{:03d}".format(index), tb0=tb[0], tb1=tb[1], tb2=tb[2],
            w0=warp[0], w1=warp[1], w2=warp[2], st=cfg["stages"],
            swz=cfg["swz"], acc=cfg["acc"], smem=smem_kb, note=cfg["note"]))

print("id\ttb_m\ttb_n\ttb_k\twarp_m\twarp_n\twarp_k\tstages\tswizzle\tacc\t"
      "smem_kb\tnote")
print("\n".join(rows))
