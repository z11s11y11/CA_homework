#!/bin/bash
# 编译 gem5_lab 下的三个 GEMM 版本（x86 静态可执行文件），并做原生正确性校验。
#
# 用法（在 gem5 源码根目录，即 ~/CA_homework/gem-5 下执行）：
#     bash ../gem5_lab/scripts/build.sh
# 或在本目录执行：
#     bash scripts/build.sh
set -eu

LAB_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="$LAB_DIR/src"
BIN_DIR="$LAB_DIR/bin"
mkdir -p "$BIN_DIR"

# 说明：
#  -static            gem5 SE 模式要求静态链接的 x86 可执行文件
#  -O2                常规优化等级
#  -fno-tree-vectorize 关闭自动向量化：三个版本只差在循环顺序/数据布局/分块，
#                    关掉向量化后差异完全来自访存行为，便于观察 cache 指标
CFLAGS="-O2 -fno-tree-vectorize -static -Wall -Wextra"

for prog in gemm_baseline gemm_looporder gemm_blocked; do
    echo "==> 编译 $prog"
    gcc $CFLAGS "$SRC_DIR/$prog.c" -o "$BIN_DIR/$prog"
done

echo ""
echo "==> 原生运行三个版本，交叉验证 checksum"
for prog in gemm_baseline gemm_looporder gemm_blocked; do
    "$BIN_DIR/$prog" > "$BIN_DIR/$prog.native.txt"
    printf '%-14s ' "$prog"
    grep -E '^(checksum|c00)' "$BIN_DIR/$prog.native.txt" | tr '\n' ' '
    echo ""
done

echo ""
echo "==> 比较 checksum 是否完全一致"
ref=$(grep '^checksum' "$BIN_DIR/gemm_baseline.native.txt" | awk '{print $2}')
ok=1
for prog in gemm_looporder gemm_blocked; do
    cur=$(grep '^checksum' "$BIN_DIR/$prog.native.txt" | awk '{print $2}')
    if [ "$cur" != "$ref" ]; then
        echo "!! $prog 的 checksum ($cur) 与 baseline ($ref) 不一致"
        ok=0
    fi
done
if [ "$ok" = "1" ]; then
    echo "✅ 三个版本 checksum 完全一致（浮点结果逐位相同）"
fi
