"""gem5 x86 SE 模式配置脚本：单核 + 可配置 cache 层次 + 可配置替换策略。

本脚本由 gem5 自带的 configs/learning_gem5/part1/two_level.py 改写而来，
`/home/zhangshuyi/CA_homework/gem5_lab` 下使用。主要扩展：

  * L1 I/D、L2、L3 的容量 / 相联度 / 各段延迟都可以从命令行覆盖；
       --l1i_size --l1d_size --l2_size --l3_size
       --l1_assoc --l2_assoc --l3_assoc
  * 每级 cache 的替换策略可独立选择（LRU / Random / RRIP / BRRIP / FIFO ...）；
       --l1d_rp --l1i_rp --l2_rp --l3_rp
  * --l2_size 0 表示不要该级 cache（用于「无 cache」基线）；
  * --cpu 可选 TimingSimple / O3，用于比较流水线结构的影响；
  * --binary 指定在 gem5 中运行的 x86 静态可执行文件。

用法示例（在 gem5 源码根目录执行）：

  build/ALL/gem5.opt --outdir=gem5_lab/results/xxx \\
      gem5_lab/configs/run_gemm.py \\
      --binary gem5_lab/bin/gemm_blocked \\
      --l1d_size 32KiB --l2_size 512KiB --l3_size 4MiB \\
      --l2_rp RRIP
"""

import argparse
import os
import sys

import m5
from m5.objects import *


# ----------------------------------------------------------------------------
# 替换策略名字 -> gem5 SimObject 类
# ----------------------------------------------------------------------------
REPLACEMENT_POLICIES = {
    "LRU": LRURP,
    "FIFO": FIFORP,
    "Random": RandomRP,
    "MRU": MRURP,
    "LFU": LFURP,
    "LIP": LIPRP,
    "BIP": BIPRP,
    "RRIP": RRIPRP,
    "BRRIP": BRRIPRP,
    "DRRIP": DRRIPRP,
    "NRU": NRURP,
    "SHiP": SHiPRP,
    "TreePLRU": TreePLRURP,
    "WeightedLRU": WeightedLRURP,
}


def rp(name):
    if name not in REPLACEMENT_POLICIES:
        raise SystemExit(
            "未知替换策略 %r，可选：%s"
            % (name, ", ".join(sorted(REPLACEMENT_POLICIES)))
        )
    return REPLACEMENT_POLICIES[name]()


# ----------------------------------------------------------------------------
# Cache 模板：直接继承 Cache，只给默认参数
# ----------------------------------------------------------------------------
class L1Cache(Cache):
    assoc = 8
    tag_latency = 1
    data_latency = 1
    response_latency = 1
    mshrs = 16
    tgts_per_mshr = 20


class L1ICache(L1Cache):
    size = "32KiB"

    def connectCPU(self, cpu):
        self.cpu_side = cpu.icache_port

    def connectBus(self, bus):
        self.mem_side = bus.cpu_side_ports


class L1DCache(L1Cache):
    size = "32KiB"

    def connectCPU(self, cpu):
        self.cpu_side = cpu.dcache_port

    def connectBus(self, bus):
        self.mem_side = bus.cpu_side_ports


class L2Cache(Cache):
    size = "512KiB"
    assoc = 8
    tag_latency = 10
    data_latency = 10
    response_latency = 10
    mshrs = 32
    tgts_per_mshr = 12

    def connectCPUSideBus(self, bus):
        self.cpu_side = bus.mem_side_ports

    def connectMemSideBus(self, bus):
        self.mem_side = bus.cpu_side_ports


class L3Cache(Cache):
    size = "4MiB"
    assoc = 16
    tag_latency = 20
    data_latency = 20
    response_latency = 20
    mshrs = 64
    tgts_per_mshr = 12

    def connectCPUSideBus(self, bus):
        self.cpu_side = bus.mem_side_ports

    def connectMemSideBus(self, bus):
        self.mem_side = bus.cpu_side_ports


# ----------------------------------------------------------------------------
def build_system(args):
    system = System()

    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = args.cpu_clock
    system.clk_domain.voltage_domain = VoltageDomain()

    system.mem_mode = "timing"
    system.mem_ranges = [AddrRange(args.mem_size)]

    if args.cpu == "O3":
        system.cpu = X86O3CPU()
    elif args.cpu == "TimingSimple":
        system.cpu = X86TimingSimpleCPU()
    else:
        raise SystemExit("未知 CPU 模型 %r" % args.cpu)
    system.cpu.clk_domain = system.clk_domain

    # ---------------- L1 / L2 / L3 按需搭建 ----------------
    use_l1 = args.l1d_size != "0"
    use_l2 = args.l2_size != "0"
    use_l3 = args.l3_size != "0"

    system.membus = SystemXBar()
    system.system_port = system.membus.cpu_side_ports

    if use_l1:
        system.cpu.icache = L1ICache()
        system.cpu.icache.size = args.l1i_size
        system.cpu.icache.assoc = args.l1_assoc
        system.cpu.icache.replacement_policy = rp(args.l1i_rp)

        system.cpu.dcache = L1DCache()
        system.cpu.dcache.size = args.l1d_size
        system.cpu.dcache.assoc = args.l1_assoc
        system.cpu.dcache.replacement_policy = rp(args.l1d_rp)

        system.cpu.icache.connectCPU(system.cpu)
        system.cpu.dcache.connectCPU(system.cpu)

        system.l2bus = L2XBar()
        system.cpu.icache.connectBus(system.l2bus)
        system.cpu.dcache.connectBus(system.l2bus)
    else:
        # 无 cache：CPU 直接挂 membus
        system.cpu.icache_port = system.membus.cpu_side_ports
        system.cpu.dcache_port = system.membus.cpu_side_ports

    if use_l2:
        system.l2cache = L2Cache()
        system.l2cache.size = args.l2_size
        system.l2cache.assoc = args.l2_assoc
        system.l2cache.replacement_policy = rp(args.l2_rp)
        # 下游是 L3（若使能）或 membus
        system.l2cache.cpu_side = system.l2bus.mem_side_ports

        if use_l3:
            system.l3bus = L2XBar()
            system.l2cache.mem_side = system.l3bus.cpu_side_ports

            system.l3cache = L3Cache()
            system.l3cache.size = args.l3_size
            system.l3cache.assoc = args.l3_assoc
            system.l3cache.replacement_policy = rp(args.l3_rp)
            system.l3cache.cpu_side = system.l3bus.mem_side_ports
            system.l3cache.mem_side = system.membus.cpu_side_ports
        else:
            system.l2cache.mem_side = system.membus.cpu_side_ports
    elif use_l3:
        raise SystemExit("--l3_size 需要同时给出 --l2_size")

    # ---------------- x86 中断控制器 ----------------
    system.cpu.createInterruptController()
    system.cpu.interrupts[0].pio = system.membus.mem_side_ports
    system.cpu.interrupts[0].int_requestor = system.membus.cpu_side_ports
    system.cpu.interrupts[0].int_responder = system.membus.mem_side_ports

    # ---------------- 内存控制器 ----------------
    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = DDR3_1600_8x8()
    system.mem_ctrl.dram.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.mem_side_ports

    # ---------------- 负载 ----------------
    system.workload = SEWorkload.init_compatible(args.binary)
    process = Process()
    process.cmd = [args.binary] + args.prog_args
    system.cpu.workload = process
    system.cpu.createThreads()

    return system


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="要运行的 x86 静态可执行文件")
    parser.add_argument("--cpu", default="TimingSimple",
                        choices=["TimingSimple", "O3"])
    parser.add_argument("--cpu_clock", default="2GHz")
    parser.add_argument("--mem_size", default="512MiB")

    parser.add_argument("--l1i_size", default="32KiB")
    parser.add_argument("--l1d_size", default="32KiB")
    parser.add_argument("--l2_size", default="512KiB")
    parser.add_argument("--l3_size", default="4MiB")
    parser.add_argument("--l1_assoc", type=int, default=8)
    parser.add_argument("--l2_assoc", type=int, default=8)
    parser.add_argument("--l3_assoc", type=int, default=16)

    parser.add_argument("--l1i_rp", default="LRU")
    parser.add_argument("--l1d_rp", default="LRU")
    parser.add_argument("--l2_rp", default="LRU")
    parser.add_argument("--l3_rp", default="LRU")

    parser.add_argument("prog_args", nargs="*", help="被测程序自身的参数")
    args = parser.parse_args()

    if not os.path.exists(args.binary):
        raise SystemExit("找不到可执行文件: %s" % args.binary)

    system = build_system(args)
    root = Root(full_system=False, system=system)
    m5.instantiate()

    print("=== gem5 SE: %s (cpu=%s, l1d=%s, l2=%s, l3=%s, l2_rp=%s) ==="
          % (os.path.basename(args.binary), args.cpu, args.l1d_size,
             args.l2_size, args.l3_size, args.l2_rp))
    exit_event = m5.simulate()
    print("Exiting @ tick %d because %s"
          % (m5.curTick(), exit_event.getCause()))


if __name__ == "__m5_main__":
    main()
