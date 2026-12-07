"""在 gem5 SE（系统调用模拟）模式下运行任意 x86 可执行文件。

用法（在 gem5 源码根目录执行）：
    build/X86/gem5.opt homework/run_my_program.py <可执行文件路径> [程序参数...]
例如：
    build/X86/gem5.opt homework/run_my_program.py homework/hello
    build/X86/gem5.opt homework/run_my_program.py tests/test-progs/hello/bin/x86/linux/hello

说明：本脚本由 gem5 自带的 configs/learning_gem5/part1/simple.py 改写而来，
只是把「写死的 hello 路径」换成了命令行参数，其余系统结构保持一致
（TimingSimpleCPU + 1GHz + SystemXBar + DDR3-1600，无 cache）。
"""

import sys

import m5
from m5.objects import *


def build_system(binary, args):
    system = System()

    system.clk_domain = SrcClockDomain()
    system.clk_domain.clock = "1GHz"
    system.clk_domain.voltage_domain = VoltageDomain()

    system.mem_mode = "timing"
    system.mem_ranges = [AddrRange("512MiB")]

    # 单核、时序简单 CPU；若想更快可用 X86AtomicSimpleCPU
    system.cpu = X86TimingSimpleCPU()

    system.membus = SystemXBar()
    system.cpu.icache_port = system.membus.cpu_side_ports
    system.cpu.dcache_port = system.membus.cpu_side_ports

    system.cpu.createInterruptController()
    # x86 专有：中断控制器需要连到内存总线
    system.cpu.interrupts[0].pio = system.membus.mem_side_ports
    system.cpu.interrupts[0].int_requestor = system.membus.cpu_side_ports
    system.cpu.interrupts[0].int_responder = system.membus.mem_side_ports

    system.mem_ctrl = MemCtrl()
    system.mem_ctrl.dram = DDR3_1600_8x8()
    system.mem_ctrl.dram.range = system.mem_ranges[0]
    system.mem_ctrl.port = system.membus.mem_side_ports

    system.system_port = system.membus.cpu_side_ports

    # SE 模式：把 Linux 用户态程序直接喂给 CPU
    system.workload = SEWorkload.init_compatible(binary)

    process = Process()
    process.cmd = [binary] + args
    system.cpu.workload = process
    system.cpu.createThreads()

    return system


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)

    binary = sys.argv[1]
    prog_args = sys.argv[2:]

    system = build_system(binary, prog_args)
    root = Root(full_system=False, system=system)
    m5.instantiate()

    print(f"Beginning simulation!  (binary={binary})")
    exit_event = m5.simulate()
    print(f"Exiting @ tick {m5.curTick()} because {exit_event.getCause()}")


if __name__ == "__m5_main__":
    main()
