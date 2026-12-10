#!/bin/bash
# gem5_lab 第二轮实验：让 cache 容量/替换策略真正起作用。
#
# 第一轮发现：工作集（A 40KB + BT 40KB + C 64KB ≈ 144KB）完全放得进
# 512KB 的 L2，因此 LRU/Random/RRIP/FIFO 的结果完全一样。第二轮刻意把
# L2 或 L1D 压到工作集以下，制造容量缺失与冲突缺失，使替换策略有意义。
#
# 在仓库根目录（~/CA_homework）执行：
#     bash gem5_lab/scripts/run_sweep2.sh
set -u

LAB_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO_DIR="$(cd "$LAB_DIR/.." && pwd)"
cd "$REPO_DIR"

GEM5="$REPO_DIR/gem-5/build/ALL/gem5.opt"
CONFIG="$LAB_DIR/configs/run_gemm.py"
BIN="$LAB_DIR/bin"
RES="$LAB_DIR/results"
mkdir -p "$RES"

run() {
    local binary="$1"; local profile="$2"; shift 2
    local cpu="TimingSimple"
    if [ "$#" -gt 0 ] && [[ "$1" == cpu=* ]]; then cpu="${1#cpu=}"; shift; fi
    local name="${binary}__${profile}__${cpu}"
    local outdir="$RES/$name"
    rm -rf "$outdir"
    echo "----------------------------------------------------------------"
    echo "[run] $name"
    "$GEM5" --outdir="$outdir" "$CONFIG" \
        --binary "$BIN/$binary" --cpu "$cpu" "$@" > "$outdir.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "!! 失败 rc=$rc 见 $outdir.log"
    else
        local sim_sum native_sum
        sim_sum=$(grep '^checksum' "$outdir.log" | awk '{print $2}')
        native_sum=$(grep '^checksum' "$BIN/$binary.native.txt" | awk '{print $2}')
        if [ "$sim_sum" = "$native_sum" ]; then
            echo "[ok ] checksum 一致: $sim_sum"
        else
            echo "[!! ] checksum 不一致 sim=$sim_sum native=$native_sum"
        fi
    fi
}

# ============================================================================
# G. L2 容量扫描（baseline 程序，L1D 固定 32KiB/8way，关掉 L3）
#    目的：观察容量缺失随 L2 增大的变化，以及 144KB 工作集对应的拐点
# ============================================================================
echo "############ G. L2 容量扫描（baseline） ############"
for s in 32KiB 64KiB 128KiB 256KiB 512KiB 1MiB; do
    tag="l2_$(echo "$s" | tr 'A-Z' 'a-z')"
    run gemm_baseline "l1d32k_${tag}" --l1d_size 32KiB --l1_assoc 8 \
        --l2_size "$s" --l2_assoc 8 --l3_size 0
done

# ============================================================================
# H. L1D 容量扫描（baseline，L2 固定 512KiB，关掉 L3）
#    关键点：B 矩阵 80x128 float = 40KB，正好卡在 32KiB 与 64KiB 之间
# ============================================================================
echo "############ H. L1D 容量扫描（baseline） ############"
for s in 8KiB 16KiB 32KiB 48KiB 64KiB 128KiB; do
    tag="l1d_$(echo "$s" | tr 'A-Z' 'a-z')"
    run gemm_baseline "${tag}_l2_512k" --l1d_size "$s" --l1_assoc 8 \
        --l2_size 512KiB --l2_assoc 8 --l3_size 0
done

# ============================================================================
# I. L1D 相联度扫描（baseline，L1D 8KiB 故意做小以制造冲突缺失）
# ============================================================================
echo "############ I. 相联度扫描（L1D 8KiB） ############"
for a in 1 2 4; do
    run gemm_baseline "l1d8k_assoc$a" --l1d_size 8KiB --l1_assoc "$a" \
        --l2_size 512KiB --l2_assoc 8 --l3_size 0
done

# ============================================================================
# J. 替换策略对比（把 L2 压到 64KiB < 工作集 144KB，制造容量缺失）
#    L1D 32KiB/8way 也小于 B 的 40KB，两级都会发生替换
# ============================================================================
echo "############ J. 替换策略对比（L2=64KiB 受限） ############"
for r in LRU Random RRIP BRRIP FIFO MRU LIP; do
    run gemm_baseline "l1d32k_l2_64k_rp$r" --l1d_size 32KiB --l1_assoc 8 \
        --l2_size 64KiB --l2_assoc 8 --l3_size 0 \
        --l1d_rp "$r" --l1i_rp "$r" --l2_rp "$r"
done

# ============================================================================
# K. 软件优化在「够大的 L1D」下的表现（looporder 与 blocked 各配 64KiB L1D）
# ============================================================================
echo "############ K. 软件优化 + 64KiB L1D ############"
for prog in gemm_looporder gemm_blocked; do
    run "$prog" "l1d_64kib_l2_512k" --l1d_size 64KiB --l1_assoc 8 \
        --l2_size 512KiB --l2_assoc 8 --l3_size 0
done

echo ""
echo "############ 汇总 ############"
python3 "$LAB_DIR/scripts/collect.py" "$RES" -o "$RES/summary.csv" -j "$RES/summary.json"
