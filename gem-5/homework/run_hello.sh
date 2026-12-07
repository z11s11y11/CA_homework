#!/bin/bash
# ============================================================
# 一键跑通 gem5 自带示例（Hello world）并验证环境
# 用法：bash homework/run_hello.sh [gem5 编译目标]
#      默认编译目标 build/X86/gem5.opt，可传 build/ALL/gem5.opt
# 在 gem5 源码根目录（例如 ~/CA_homework/gem-5）下执行
# ============================================================
set -u

GEM5_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$GEM5_DIR" || exit 1

GEM5_BIN="${1:-build/X86/gem5.opt}"

echo "==> gem5 源码目录: $GEM5_DIR"
echo "==> 编译目标    : $GEM5_BIN"

# 1) 检查编译产物
if [ ! -x "$GEM5_BIN" ]; then
    echo "!! 未找到 $GEM5_BIN，先编译："
    echo "   source venv_gem5/bin/activate && scons ${GEM5_BIN%%.*} -j\$(nproc)"
    exit 1
fi

# 2) 检查自带 hello 二进制
if [ ! -x tests/test-progs/hello/bin/x86/linux/hello ]; then
    echo "!! 缺少 tests/test-progs/hello/bin/x86/linux/hello"
    exit 1
fi

# 3) 运行示例，并把输出存档到 homework/logs/
mkdir -p homework/logs
LOG="homework/logs/hello_$(basename "$(dirname "$GEM5_BIN")").log"
echo "==> 运行 configs/learning_gem5/part1/simple.py （日志: $LOG）"
"$GEM5_BIN" configs/learning_gem5/part1/simple.py 2>&1 | tee "$LOG"

# 4) 判定是否成功
if grep -q "Hello world!" "$LOG"; then
    echo ""
    echo "✅ 示例运行成功：输出中包含 Hello world!"
    grep "Exiting @" "$LOG"
else
    echo ""
    echo "❌ 未看到 Hello world!，请查看日志 $LOG"
    exit 1
fi
