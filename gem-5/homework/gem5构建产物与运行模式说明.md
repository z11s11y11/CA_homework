# gem5 的编译产物与 SE / FS 运行模式

本文解释 gem5 里两个最容易混淆、又完全不在同一层的东西：

- **`build/ALL/gem5.opt`**——你用的是**哪个模拟器二进制**、它支持**哪些指令集**（编译期决定）
- **SE / FS**——这个二进制**以什么方式模拟**一个系统（运行期由配置脚本决定）

一句话：左边决定「工具」，右边决定「怎么用工具」。

---

## 1. `build/<ISA>/gem5.opt` 到底是什么

`build/ALL/gem5.opt` 是一个**文件路径**，拆成三段看：

```text
build/  ALL/                 gem5.opt
  │      │                     │
  │      │                     └─ 优化档位：opt / fast / debug
  │      └─ 编译目标 ISA：X86 / ARM / RISCV / ALL（ALL = 所有 ISA 都编进去）
  └─ scons 的输出目录
```

### 1.1 为什么路径里要带 ISA

因为 **gem5 的 ISA 支持在编译期就固化了**。x86 的指令译码器、寄存器描述、伪指令、系统调用表都是通过代码生成（ISA 描述文件 → 生成的 C++ 译码器）后编译进二进制的，不是运行时加载的插件。

所以不同 ISA 就是**不同的可执行文件**：

| 编译产物 | 能跑什么 | 特点 |
| --- | --- | --- |
| `build/X86/gem5.opt` | 只能跑 x86 的 workload | 编译量小 |
| `build/ARM/gem5.opt` | 只能跑 ARM | 需要 ARM 程序 |
| `build/RISCV/gem5.opt` | 只能跑 RISC-V | 需要 RISC-V 程序 |
| `build/ALL/gem5.opt` | x86 / ARM / RISC-V 都能跑 | 编译量最大，最省事 |

用 `build/X86/gem5.opt` 去跑 ARM 的配置，实际报错是这样（不是「ISA not supported」这种提示，而是 Python 侧找不到 SimObject 类）：

```text
NameError: name 'ArmTimingSimpleCPU' is not defined

At:
  configs/learning_gem5/part1/simple-arm.py(43): <module>
  src/python/m5/main.py(687): main
```

原因：`build/X86` 生成的 `m5.objects` 里根本没有 `ArmTimingSimpleCPU` 这个类。**看到 `NameError: name 'XxxTimingSimpleCPU' is not defined`，第一反应就应该是「编译目标 ISA 不对」**。

### 1.2 三个优化档位

| 后缀 | 含义 | 什么时候用 |
| --- | --- | --- |
| `gem5.opt` | 开优化，保留调试符号和断言 | **日常实验用这个** |
| `gem5.fast` | 开优化，编译掉断言 | 跑很长的程序，追求速度（统计结果基本一致） |
| `gem5.debug` | 关优化，打开全部断言和调试信息 | 调试 gem5 自身（很慢） |

### 1.3 这个目录里还有什么

除了 `gem5.opt`，`build/<ISA>/` 下还会有：

- `m5`、`m5.objects` 等 Python 模块（所以配置脚本里 `import m5`、`from m5.objects import *` 能用）
- 大量 `.o`、`.py.cc`（被嵌入的 Python 源码）、ISA 译码器等中间产物

所以 **不要只拷 `gem5.opt` 一个文件到别处运行**，配置脚本需要同目录的 Python 模块；正确做法是整目录保留，或直接 `scons` 重新编。

---

## 2. SE 与 FS：两种完全不同的模拟方式

| | **SE（System-call Emulation）** | **FS（Full System，全系统）** |
| --- | --- | --- |
| 模拟范围 | 单个用户态进程的指令流 | 整机：bootloader + Linux kernel + 设备 + MMU/TLB + 中断 |
| 输入 | 一个**静态链接**的 ELF | kernel（`vmlinux`）+ disk image |
| 操作系统 | 不模拟，由 gem5 代劳系统调用 | 真的启动一个 Linux |
| 能跑未修改的程序吗 | 只能跑单个静态程序 | 能，整机启动后随便跑（多进程、驱动、网络） |
| 速度 | 快（秒级~分钟级） | 慢（启动 OS 就要几十秒到几分钟） |
| 配置写法 | `SEWorkload` + `Process.cmd`，`Root(full_system=False)` | `board.set_workload(WorkloadResource(...))`，`full_system=True` |
| 典型用途 | 微架构研究、benchmark 性能分析 | OS 交互、页表、设备、多核一致性 |

---

## 3. SE 模式详解

### 3.1 它是怎么工作的

你给 gem5 一个可执行文件，gem5 从程序入口开始**逐条模拟用户态指令**；一旦碰到 `syscall` 指令，**不走真实内核**，而是由 gem5 自己扮演操作系统去处理：

- `write(fd, buf, n)` → 调用宿主机的 `write`，于是你能在终端看到 Hello world
- `exit_group(status)` → 直接结束仿真，打印 `Exiting @ tick ...`

实现代码在 `src/sim/syscall_emul.cc` / `syscall_emul.hh`（里面是几十个 syscall 的模拟实现）。

### 3.2 配置三要素

```python
system.workload = SEWorkload.init_compatible(binary)   # ① SE 的 workload 类型
process = Process()
process.cmd = [binary]                                 # ② 直接喂一个 ELF
system.cpu.workload = process
system.cpu.createThreads()
root = Root(full_system=False, system=system)          # ③ full_system=False → SE
```

（完整可抄的例子：`configs/learning_gem5/part1/simple.py`；参数化版本：本目录 `run_my_program.py`）

### 3.3 SE 的硬性限制

1. **程序必须静态链接**：`gcc hello.c -o hello -static`。
   gem5 不模拟动态链接器，也不加载 `ld.so`，动态链接的程序会在入口处就挂掉。
2. **没有真实 MMU/页表遍历**、没有中断和异常的真实语义（TLB 类统计在 SE 下意义有限）。
3. **没有设备模型**，不能模拟磁盘、网卡、驱动。
4. 多进程语义支持有限（`fork`/`clone`/线程等复杂场景不保证正确）。
5. `/proc`、`/sys` 这类依赖真实内核的东西不可靠。

所以你在 SE 下常看到这些**无害**警告，正好对应上面的限制：

```text
warn: ignoring syscall rseq(...)                 # 性能相关 syscall，直接忽略
warn: ignoring syscall mprotect(...)
warn: readlink() called on '/proc/self/exe' may yield unexpected results
```

### 3.4 什么时候该用 SE

- 只关心**程序在某种微架构上的指令数、周期数、cache 行为、分支预测**
- 要对比不同 CPU 模型 / cache 配置对同一程序的影响
- 快速迭代（改配置 → 几秒出 `stats.txt`）

课程里的「在 x86 架构下的 SE 模型上进行性能评估」就是这一路。

---

## 4. FS 模式详解

FS 模式模拟**一整台机器**：gem5 从 bootloader 开始，加载 Linux kernel，挂载 disk image，然后你在里面可以正常登录、跑任意程序。

### 4.1 需要什么

- 一个 kernel（`vmlinux`）
- 一个 disk image（内含 rootfs）
- 通常还需要 bootloader（x86 用 `x86-boot`/`m5` 相关配置）

### 4.2 怎么跑（stdlib 方式）

gem5 21.1 之后推荐用 **gem5 stdlib**（`m5.objects` 之上的高层封装 + `Resource` 机制自动下载/缓存资源）：

```python
from gem5.prebuilt.demo.x86_demo_board import X86DemoBoard
from gem5.resources.resource import obtain_resource
from gem5.simulate.simulator import Simulator

board = X86DemoBoard()                      # 预置的 x86 板级配置
workload = obtain_resource(
    "x86-ubuntu-24.04-boot-with-systemd",   # 首次运行会自动下载 kernel/disk
    resource_version="5.0.0",
)
board.set_workload(workload)               # ← FS：整机启动 Ubuntu
simulator = Simulator(board=board)
simulator.run()
```

（这段就是 `configs/example/gem5_library/x86-ubuntu-run.py` 的原文）

同一个 `X86DemoBoard` 也支持 SE 写法：`board.set_se_binary_workload(binary)`。stdlib 的 SE 例子见 `configs/example/gem5_library/arm-hello.py`（会下载 `arm-hello64-static` 资源）。

本仓库这一版本可直接用的脚本（在 `configs/example/gem5_library/` 下）：

```bash
build/ALL/gem5.opt configs/example/gem5_library/x86-ubuntu-run.py
build/ALL/gem5.opt configs/example/gem5_library/arm-ubuntu-run.py
build/ALL/gem5.opt configs/example/gem5_library/riscv-ubuntu-run.py
```

> 注意两个坑：
> 1. 这些脚本首次运行要**联网下载** kernel / disk image（资源缓存在 `~/.cache/gem5`），服务器必须带代理：`export http_proxy=http://127.0.0.1:33301; export https_proxy=$http_proxy`。
> 2. `configs/example/fs.py` 在这个版本里**已弃用**，直接跑会 `fatal` 提示去 `configs/deprecated/example/`；老教程里的 `fs.py` 用法不要再照抄。

### 4.3 FS 的代价

启动一次 Linux 就要几十秒到几分钟的仿真时间，跑完整 workload 可能几小时。所以**FS 适合研究 OS 级别的行为，不适合做大量微架构对比实验**。

---

## 5. 怎么快速判断一个配置脚本是哪种模式

看三处即可：

```bash
# ① Root(...) 的 full_system 参数：False → SE，True → FS
grep -n "full_system" configs/learning_gem5/part1/simple.py

# ② 是 SEWorkload/Process 还是 WorkloadResource/kernel
grep -n "SEWorkload\|WorkloadResource\|set_workload\|set_se_binary_workload" <config>.py
```

| 看到这些 | 结论 |
| --- | --- |
| `Root(full_system=False, ...)` + `SEWorkload` + `Process().cmd` | **SE** |
| `Root(full_system=True, ...)` + `WorkloadResource` / `set_workload(...)` + kernel/disk | **FS** |

---

## 6. 常见混淆点

**Q：`build/ALL` 是「同时模拟所有 ISA」吗？**
不是。ALL 只是把**所有 ISA 的支持代码都编进同一个二进制**，运行时仍然只跑一个 workload，用的是该 workload 自己的 ISA。一个仿真进程里不会同时混跑 x86 和 ARM。

**Q：SE 模式需要 kernel 和 disk image 吗？**
不需要。SE 只需要一个静态 ELF。需要 kernel/disk 的必然是 FS。

**Q：我的程序在 SE 下跑不起来，报找不到 `ld-linux`/`libc.so`？**
说明编译时没加 `-static`。SE 没有动态链接器。

**Q：`gem5.opt` 和 `gem5.fast` 跑出来的统计会差很多吗？**
功能上一致，`fast` 只是关掉了断言（assert/panic 之类检查），跑得更快；做最终数据时用 `opt` 更稳妥。

**Q：`build/X86` 能跑 `simple-arm.py` 吗？**
不能，会报 `NameError: name 'ArmTimingSimpleCPU' is not defined`（见 1.1）。换 `build/ALL` 或编 `build/ARM`。

**Q：`gem5.opt` 能直接拷到另一台机器跑吗？**
最好整目录带（需要同目录的 `m5`、`m5.objects` Python 模块），且目标机器架构/glibc 要兼容；更稳妥是重新 `scons` 编译。

---

## 7. 相关文档

- [`如何跑通gem5示例程序.md`](./如何跑通gem5示例程序.md)：从 clone 到编译到跑通 Hello World 的完整步骤、常见报错
- gem5 官方文档：
  - 编译：<https://www.gem5.org/documentation/general_docs/building>
  - SE / FS 概念：<https://www.gem5.org/documentation/general_docs/>
  - learning_gem5 教程：<https://www.gem5.org/documentation/learning_gem5/part1/simple_config/>

---

## 附：本文内容的验证方式

在 gem5 v25.1.0.1（仓库 `gem-5/`）上实际跑过：

```bash
# SE 模式（x86）跑通，输出 Hello world!
build/ALL/gem5.opt configs/learning_gem5/part1/simple.py

# 同一个 SE 配置换成 ARM / RISC-V（需要 build/ALL）
build/ALL/gem5.opt configs/learning_gem5/part1/simple-arm.py
build/ALL/gem5.opt configs/learning_gem5/part1/simple-riscv.py

# 用只含 x86 的构建跑 ARM 配置 → 复现 1.1 里的 NameError
build/X86/gem5.opt configs/learning_gem5/part1/simple-arm.py
```
