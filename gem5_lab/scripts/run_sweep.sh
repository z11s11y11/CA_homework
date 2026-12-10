#!/bin/bash
# gem5_lab 全部实验的一键运行脚本。
#
# 在仓库根目录（~/CA_homework）执行：
#     bash gem5_lab/scripts/run_sweep.sh
#
# 约定：
#   GEM5   gem5 编译产物（build/ALL/gem5.opt，支持全部 ISA）
#   CONFIG gem5 SE 配置脚本
#   BIN    被测 x86 静态可执行文件目录
#   RES    结果根目录，每个 run 一个子目录（内含 stats.txt / config.ini）
#
# run 目录命名约定：<binary>__<cache_profile>__<cpu>，collect.py 依赖该命名。
set -u

LAB_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REPO_DIR="$(cd "$LAB_DIR/.." && pwd)"
cd "$REPO_DIR"

GEM5="$REPO_DIR/gem-5/build/ALL/gem5.opt"
CONFIG="$LAB_DIR/configs/run_gemm.py"
BIN="$LAB_DIR/bin"
RES="$LAB_DIR/results"

if [ ! -x "$GEM5" ]; then
    echo "!! 找不到 gem5: $GEM5"
    exit 1
fi
if [ ! -x "$BIN/gemm_baseline" ]; then
    echo "!! 先运行 bash gem5_lab/scripts/build.sh 编译可执行文件"
    exit 1
fi
mkdir -p "$RES"

# 通用运行函数：run <binary> <cache_profile> <extra args...>
run() {
    local binary="$1"
    local profile="$2"
    shift 2
    local cpu="TimingSimple"
    # 若第三个参数形如 cpu=O3 则作为 CPU 模型
    if [ "$#" -gt 0 ] && [[ "$1" == cpu=* ]]; then
        cpu="${1#cpu=}"
        shift
    fi

    local name="${binary}__${profile}__${cpu}"
    local outdir="$RES/$name"
    rm -rf "$outdir"
    echo "----------------------------------------------------------------"
    echo "[run] $name"
    echo "[cmd] $GEM5 --outdir=$outdir $CONFIG --binary $BIN/$binary --cpu $cpu $*"
    "$GEM5" --outdir="$outdir" "$CONFIG" \
        --binary "$BIN/$binary" --cpu "$cpu" "$@" \
        > "$outdir.log" 2>&1
    local rc=$?
    if [ $rc -ne 0 ]; then
        echo "!! 运行失败 (rc=$rc)，见 $outdir.log"
    else
        # 正确性：把被测程序的输出与原生运行结果比对
        if grep -q "checksum" "$outdir.log"; then
            local sim_sum native_sum
            sim_sum=$(grep '^checksum' "$outdir.log" | awk '{print $2}')
            native_sum=$(grep '^checksum' "$BIN/$binary.native.txt" | awk '{print $2}')
            if [ "$sim_sum" = "$native_sum" ]; then
                echo "[ok ] checksum 与原生一致: $sim_sum"
            else
                echo "[!! ] checksum 不一致 sim=$sim_sum native=$native_sum"
            fi
        fi
    fi
}

# ============================================================================
# A. 硬件优化（一）：缓存层次 —— 固定 baseline 程序，逐级加 cache
# ============================================================================
echo "############ A. 缓存层次对 baseline 的影响 ############"
run gemm_baseline "nocache"            --l1d_size 0 --l2_size 0 --l3_size 0
run gemm_baseline "l1_32k_l2_256k"     --l1d_size 32KiB --l1i_size 32KiB --l1_assoc 8 \
                                       --l2_size 256KiB --l2_assoc 8 --l3_size 0
run gemm_baseline "l1_32k_l2_512k_l3_4m" --l1d_size 32KiB --l1i_size 32KiB --l1_assoc 8 \
                                       --l2_size 512KiB --l2_assoc 8 --l3_size 4MiB --l3_assoc 16
run gemm_baseline "l1_64k_l2_1m_l3_8m" --l1d_size 64KiB --l1i_size 32KiB --l1_assoc 8 \
                                       --l2_size 1MiB --l2_assoc 8 --l3_size 8MiB --l3_assoc 16

# ============================================================================
# B. 软件优化 —— 固定 32K L1 / 512K L2 / 4M L3，比较三种实现
# ============================================================================
echo "############ B. 软件优化（固定缓存层次） ############"
run gemm_looporder "l1_32k_l2_512k_l3_4m" --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB
run gemm_blocked   "l1_32k_l2_512k_l3_4m" --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB

# ============================================================================
# C. 硬件优化（二）：替换策略 —— 固定 blocked + 3 级缓存，只换 L2/L3 的 RP
# ============================================================================
echo "############ C. 替换策略对比 ############"
run gemm_blocked "l3_4m_rpRandom" --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB \
                                  --l2_rp Random --l3_rp Random
run gemm_blocked "l3_4m_rpRRIP"   --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB \
                                  --l2_rp RRIP   --l3_rp RRIP
run gemm_blocked "l3_4m_rpBRRIP"  --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB \
                                  --l2_rp BRRIP  --l3_rp BRRIP
run gemm_blocked "l3_4m_rpFIFO"   --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB \
                                  --l2_rp FIFO   --l3_rp FIFO

# ============================================================================
# D. 硬件优化（三）：L1D 容量 / 相联度扫描 —— 固定 blocked 程序
# ============================================================================
echo "############ D. L1D 容量与相联度扫描 ############"
run gemm_blocked "l1d8k"   --l1d_size 8KiB  --l1_assoc 8 --l2_size 512KiB --l3_size 4MiB
run gemm_blocked "l1d16k"  --l1d_size 16KiB --l1_assoc 8 --l2_size 512KiB --l3_size 4MiB
run gemm_blocked "l1d64k"  --l1d_size 64KiB --l1_assoc 8 --l2_size 512KiB --l3_size 4MiB
run gemm_blocked "l1d128k" --l1d_size 128KiB --l1_assoc 8 --l2_size 512KiB --l3_size 4MiB
run gemm_blocked "l1d32k_assoc1" --l1d_size 32KiB --l1_assoc 1 --l2_size 512KiB --l3_size 4MiB
run gemm_blocked "l1d32k_assoc2" --l1d_size 32KiB --l1_assoc 2 --l2_size 512KiB --l3_size 4MiB

# ============================================================================
# E. 处理器结构差异：TimingSimple（顺序）vs O3（乱序）
# ============================================================================
echo "############ E. CPU 模型对比 ############"
run gemm_baseline "l1_32k_l2_512k_l3_4m" cpu=O3 --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB
run gemm_blocked  "l1_32k_l2_512k_l3_4m" cpu=O3 --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB

# ============================================================================
# F. 软硬结合：最优软件实现 + 最优缓存层次
# ============================================================================
echo "############ F. 软硬结合 ############"
run gemm_blocked "l1_64k_l2_1m_l3_8m" --l1d_size 64KiB --l1i_size 32KiB --l1_assoc 8 \
                                      --l2_size 1MiB --l2_assoc 8 --l3_size 8MiB --l3_assoc 16

# ============================================================================
# 汇总
# ============================================================================
echo ""
echo "############ 汇总 ############"
python3 "$LAB_DIR/scripts/collect.py" "$RES" \
    -o "$RES/summary.csv" -j "$RES/summary.json"
