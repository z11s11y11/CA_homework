# 如何跑通 gem5 示例程序

本文档记录在**课程服务器**（Ubuntu 24.04）上从零跑通 gem5 自带 Hello World 示例的完整过程，所有命令均已实测通过。

- 仓库地址：<https://github.com/z11s11y11/CA_homework.git>
- 仓库根目录：`~/CA_homework`
- gem5 源码目录：`~/CA_homework/gem-5`
- 本文档所在目录：`~/CA_homework/gem-5/homework/`

---

## 0. 结论速览（复制即用）

```bash
# 0) 让服务器走代理（拉 GitHub / pip 需要，已写入 ~/.bashrc，可省略）
export http_proxy=http://127.0.0.1:33301
export https_proxy=http://127.0.0.1:33301

# 1) 拉取仓库
cd ~
git clone https://github.com/z11s11y11/CA_homework.git

# 2) 建虚拟环境 + 装依赖
cd ~/CA_homework/gem-5
python3 -m venv venv_gem5
source venv_gem5/bin/activate
pip install -r requirements.txt

# 3) 编译（课程文档推荐 ALL；只想跑 x86 可把 ALL 换成 X86）
scons build/ALL/gem5.opt -j$(nproc)

# 4) 跑示例
build/ALL/gem5.opt configs/learning_gem5/part1/simple.py
```

看到下面三行即成功：

```text
Beginning simulation!
Hello world!
Exiting @ tick 502030000 because exiting with last active thread context
```

本目录还提供了一个一键脚本，自动做「检查产物 → 跑示例 → 判定是否成功 → 存档日志」：

```bash
cd ~/CA_homework/gem-5
bash homework/run_hello.sh                        # 默认用 build/X86/gem5.opt
bash homework/run_hello.sh build/ALL/gem5.opt     # 指定编译目标
```

---

## 1. 服务器环境（实测）

| 项目 | 值 |
| --- | --- |
| 操作系统 | Ubuntu 24.04.4 LTS (Noble) |
| 内核 | 6.8.0-136-generic x86_64 |
| CPU | 2 × Intel Xeon Gold 6330 @ 2.00GHz，共 112 逻辑核 |
| 内存 | 629 GiB |
| 磁盘可用 | 约 100 GB（编译产物占几 GB，注意留足空间） |
| gcc / g++ | 13.3.0 |
| Python | 3.12.3（`/usr/bin/python3`） |
| SCons | 4.5.2（`/usr/bin/scons`） |
| git | 2.43.0 |
| gem5 版本 | **v25.1.0.1**（源码 HEAD `99fa5ad`） |
| 出网方式 | **必须走代理** `http://127.0.0.1:33301`（已由连接脚本写入 `~/.bashrc`） |

编译所需系统依赖（`build-essential`、`scons`、`python3-dev`、`m4`、`zlib1g-dev`、`libprotobuf-dev`、`protobuf-compiler`、`libgoogle-perftools-dev`）**服务器上已全部装好，无需 sudo 安装**。

> 服务器上这台机器只有普通用户权限（没有 sudo 也能编过），所以第 2 步用 venv 而不是 `sudo pip install`。

---

## 2. 第 1 步：拉取仓库

### 2.1 先确认代理可用

服务器在内网，直连 GitHub 会超时，**必须**先带代理：

```bash
export http_proxy=http://127.0.0.1:33301
export https_proxy=http://127.0.0.1:33301
```

验证（返回 `200` 即通，返回 `000`/超时说明代理没起）：

```bash
curl -sS -m 15 -o /dev/null -w "%{http_code}\n" https://github.com/
```

> `~/.bashrc` 里已有这两行 `export`，新开的终端会自动生效；但在脚本或非交互式 `ssh` 命令里最好显式 export 一次。

### 2.2 clone

```bash
cd ~
git clone https://github.com/z11s11y11/CA_homework.git
```

目录结构（只列相关部分）：

```text
~/CA_homework/
├── gem-5/                      # gem5 源码（注意目录名是 gem-5，不是 gem5）
│   ├── SConstruct
│   ├── build_opts/
│   ├── configs/learning_gem5/  # 官方 learning_gem5 示例配置
│   ├── src/
│   ├── tests/test-progs/hello/bin/x86/linux/hello   # 预编译好的 hello（x86）
│   └── requirements.txt
├── FP16_GEMM_TensorCore/       # 大作业 CUDA 部分
├── docs/                       # 实验指导/要求的 Markdown 版
└── README.md
```

> 说明：`gem-5/` 就是 gem5 模拟器源码（v25.1.0.1）。`gem-5/homework/` 是本次新增的目录（未提交到 git，`git status` 里会显示为 untracked），用来放本文档、一键脚本和示例程序。

---

## 3. 第 2 步：Python 虚拟环境 + 依赖

Ubuntu 24.04 的 pip 受 PEP 668（externally-managed-environment）保护，**直接 `pip install` 会报错**：

```text
error: externally-managed-environment
× This environment is externally managed
```

所以要建 venv：

```bash
cd ~/CA_homework/gem-5
python3 -m venv venv_gem5
source venv_gem5/bin/activate
pip install -r requirements.txt      # mypy / pre-commit 等开发依赖
```

> `requirements.txt` 里是 `mypy==1.19.0`、`pre-commit==4.5.0`，属于 lint/开发工具；编译本身对它们不是硬依赖，但按仓库 README 装一遍可以避免后续 `scons` 检查/预提交钩子报错。
> 装完以后**每次编译前都要 `source venv_gem5/bin/activate`**（README 的流程如此）。实测不激活 venv、直接用系统 `/usr/bin/scons` 也能编过，但按 README 走最稳。

---

## 4. 第 3 步：编译 gem5

### 4.1 编译命令

```bash
cd ~/CA_homework/gem-5
source venv_gem5/bin/activate
scons build/ALL/gem5.opt -j$(nproc)          # 课程文档推荐目标：ALL = 全部 ISA
```

如果**只想跑 x86**，用 X86 目标编译量小得多，但也只能跑 x86 程序：

```bash
scons build/X86/gem5.opt -j$(nproc)
```

三个编译目标的区别：

| 目标 | 含义 | 适用 |
| --- | --- | --- |
| `gem5.opt` | 开优化、保留调试符号 | **日常实验用这个** |
| `gem5.fast` | 开优化、关断言 | 跑长程序求速度 |
| `gem5.debug` | 关优化、开全部断言 | 调试 gem5 自身 |

`build/ALL` 会编译所有 ISA（x86/ARM/RISC-V/SPARC/MIPS/Power/...），所以 `configs/learning_gem5/part1/simple-arm.py`、`simple-riscv.py` 也能直接跑；`build/X86` 只能跑 x86 的程序。

### 4.2 编译产物

- 编译成功后在 `build/<ISA>/` 下得到 `gem5.opt` 可执行文件，例如 `build/ALL/gem5.opt`、`build/X86/gem5.opt`。
- 单个编译目标的目录通常有几个 GB 到十 GB 量级（`ALL` 比单独一个 ISA 大得多），里面是 `.o`、`.py.cc`（嵌入的 Python）、ISA 译码器等中间产物。注意留足磁盘空间。
- 首次编译耗时取决于核数，`-j$(nproc)` 用满机器并行即可；`ALL` 要编所有 ISA，明显比 `X86` 慢。

编译过程是**增量**的：中途中断（Ctrl-C、断网、ssh 断开）后重新执行同一条 `scons` 命令会从断点继续，不会全部重来。

### 4.3 编译期间的正常提示

```text
Checking for C header file Python.h... yes
[     CXX] X86/sim/dvfs_handler.cc -> X86/sim/dvfs_handler.o
[   EMBED PY] src/dev/x86/I8237.py -> X86/dev/x86/I8237.py.cc
[  ISA DESC] src/arch/x86/isa/main.isa -> ...
scons: done building targets.
```

最后一行出现 `scons: done building targets.` 且 `build/ALL/gem5.opt`（或 `build/X86/gem5.opt`）存在，就算编译成功。

---

## 5. 第 4 步：跑示例程序

### 5.1 官方 Hello World（SE 模式）

```bash
cd ~/CA_homework/gem-5
build/ALL/gem5.opt configs/learning_gem5/part1/simple.py
```

> 用 `build/X86` 编的就换成 `build/X86/gem5.opt`，脚本完全一样。

**实测输出**（`simple.py`，X86 目标）：

```text
Global frequency set at 1000000000000 ticks per second
warn: No dot file generated. Please install pydot to generate the dot file and pdf.
src/mem/dram_interface.cc:690: warn: DRAM device capacity (8192 Mbytes) does not match the address range assigned (512 Mbytes)
src/base/statistics.hh:279: warn: One of the stats is a legacy stat. Legacy stat is a stat that does not belong to any statistics::Group. Legacy stat is deprecated.
src/base/remote_gdb.cc:418: warn: Sockets disabled, not accepting gdb connections
gem5 Simulator System.  https://www.gem5.org
gem5 is copyrighted software; use the --copyright option for details.

gem5 version 25.1.0.1
gem5 started Dec  7 2026 11:08:21
gem5 executing on <hostname>, pid 2891999
command line: ./build/X86/gem5.opt configs/learning_gem5/part1/simple.py

info: Standard input is not a terminal, disabling listeners.
Beginning simulation!
Hello world!
Exiting @ tick 502030000 because exiting with last active thread context
```

**判定成功**：出现 `Hello world!`，并且有一行 `Exiting @ tick ... because exiting with last active thread context`（表示客户程序正常退出）。这正是实验指导 2.3 节要求的验证方式。

### 5.2 这些警告要不要管？

| 输出 | 含义 | 处理 |
| --- | --- | --- |
| `No dot file generated. Please install pydot ...` | 没装 pydot，不生成系统结构图 | 无害；想消除可 `pip install pydot` |
| `DRAM device capacity (8192 Mbytes) does not match the address range assigned (512 Mbytes)` | 示例只给了 512 MiB 地址空间，而 `DDR3_1600_8x8` 这个 DRAM 模型总容量是 8 GiB | 无害，示例故意如此 |
| `One of the stats is a legacy stat ...` | gem5 内部旧版统计项提示 | 无害 |
| `Sockets disabled, not accepting gdb connections` | 没开 gdb 远程调试端口 | 无害（需要调试时加 `--debug-flags` / `--remote-gdb-port`） |
| `Standard input is not a terminal, disabling listeners` | 非交互终端 | 无害 |

---

## 6. 其他自带示例（均已实测）

| 配置脚本 | ISA | 实测结果 |
| --- | --- | --- |
| `configs/learning_gem5/part1/simple.py` | X86 | `Hello world!`，退出 tick `502,030,000` |
| `configs/learning_gem5/part1/two_level.py` | X86 | `Hello world!`，退出 tick `58,016,000`（加了 L1/L2 cache，跑的周期更少） |
| `configs/learning_gem5/part2/hello_goodbye.py` | X86 | 退出 tick `10,944,163`；退出原因里是 `Goodbye hello!! Goodbye hello!! ...`（`GoodbyeObject` 的 100 B buffer 反复写入 `hello!!`，所以这条“退出原因”字符串被截断到约 100 字符，属正常现象） |
| `configs/learning_gem5/part1/simple-arm.py` | ARM | `Hello world!`，退出 tick `375,575,000`（需 `build/ALL` 或 `build/ARM`） |
| `configs/learning_gem5/part1/simple-riscv.py` | RISC-V | `Hello world!`，退出 tick `494,473,000`（需 `build/ALL` 或 `build/RISCV`） |

命令形式与 5.1 完全一致：

```bash
build/ALL/gem5.opt configs/learning_gem5/part1/two_level.py
build/ALL/gem5.opt configs/learning_gem5/part2/hello_goodbye.py
build/ALL/gem5.opt configs/learning_gem5/part1/simple-arm.py
```

> 自带的多 ISA hello 二进制都在 `tests/test-progs/hello/bin/<isa>/linux/` 下（`x86/hello`、`arm/hello`、`riscv/hello` 等），所以 ARM/RISC-V 示例不用自己交叉编译就能直接验证。

---

## 7. 运行输出：`m5out/` 目录

每次运行都会在**当前工作目录**下生成/覆盖 `m5out/`：

| 文件 | 内容 |
| --- | --- |
| `m5out/config.ini` | 本次仿真的全部参数（CPU 类型、频率、内存、cache 等），复现实验靠它 |
| `m5out/config.json` | 同上，JSON 版，方便脚本解析 |
| `m5out/stats.txt` | **仿真统计结果**（性能分析主要看这个） |
| `m5out/citations.bib` | 引用文献 |

`simple.py` 实测 `stats.txt` 关键字段：

```text
simSeconds                                   0.000502   # 模拟的客户机时间（秒）
simTicks                                    502030000   # 模拟的 tick 数（1 tick = 1 ps）
hostSeconds                                      0.10   # 宿主机真实耗时（秒）
simInsts                                         6372   # 模拟的指令数
system.cpu.numCycles                           502030   # 模拟的 CPU 周期数
```

几个常用字段的用法：

- IPC = `simInsts / system.cpu.numCycles`（本例 `6372 / 502030 ≈ 0.0127`；注意 1 GHz 下 `simTicks / 1000` 才是周期数，别拿 `simTicks` 直接除）
- `simSeconds` 与 `hostSeconds` 的比值 → 模拟加速比，可估算跑大程序要多久
- `system.cpu.*` → cache 命中率、分支预测等（`two_level.py` 之类的配置才有 cache 统计）

如果想保留多次实验的结果，用 `--outdir` 或 `-d`：

```bash
build/ALL/gem5.opt --outdir=m5out_hello configs/learning_gem5/part1/simple.py
```

或用 `-r <检查点目录>` 从 checkpoint 恢复（restore）继续跑。**注意：不加 `--outdir` 时每次运行都会覆盖上一个 `m5out/`。**

---

## 8. 跑自己写的程序（实验 2.5/2.6 会用到）

gem5 的 SE（system-call emulation）模式可以直接跑 Linux 用户态可执行文件，但**必须静态链接**（gem5 不模拟动态链接器），x86 上：

```bash
gcc hello.c -o hello -static
```

本目录已提供示例程序 `hello.c` 和一个参数化的配置脚本 `run_my_program.py`：

```bash
cd ~/CA_homework/gem-5
gcc homework/hello.c -o homework/hello -static
build/ALL/gem5.opt homework/run_my_program.py homework/hello
```

实测输出（`build/X86/gem5.opt`）：

```text
src/sim/syscall_emul.cc:86: warn: ignoring syscall rseq(...)
src/sim/mem_state.cc:443: info: Increasing stack size by one page.
src/sim/syscall_emul.hh:1127: warn: readlink() called on '/proc/self/exe' may yield unexpected results in various settings.
      Returning '/home/<user>/CA_homework/gem-5/homework/hello'
src/sim/syscall_emul.cc:86: warn: ignoring syscall mprotect(...)
Hello gem5 from my own program!
sum = 4999950000
Exiting @ tick 76825241000 because exiting with last active thread context
```

这里的 `ignoring syscall rseq/mprotect` 与 `readlink('/proc/self/exe')` 是 SE 模式的常见提示，**不影响结果**（rseq/mprotect 是性能相关的系统调用，gem5 不模拟）。

想换成自己的程序，只要改路径即可：

```bash
build/ALL/gem5.opt homework/run_my_program.py /path/to/your_program arg1 arg2
```

`run_my_program.py` 与官方 `simple.py` 的系统结构完全一致（TimingSimpleCPU @1GHz + SystemXBar + DDR3-1600 + 512MiB），只是把程序路径从命令行取。

> 交叉编译 ARM/RISC-V 程序（实验 2.5）：
> ```bash
> aarch64-linux-gnu-gcc test.c -o test -static
> riscv64-linux-gnu-gcc -o test test.c -static
> ```
> 但这些交叉编译器**本机未安装**，需要时再 `sudo apt install gcc-aarch64-linux-gnu gcc-riscv64-linux-gnu`。

---

## 9. 常见问题（FAQ）

**Q1：`git clone` 一直卡住 / `Could not resolve host: github.com`**
没走代理。先 `export http_proxy=http://127.0.0.1:33301` 和 `export https_proxy=http://127.0.0.1:33301`，再 `curl -sS -o /dev/null -w "%{http_code}\n" https://github.com/` 确认返回 200。
如果代理端口不通（比如 ssh 隧道断了），重新执行桌面上的 `连接服务器.command` 建立连接。

**Q2：`pip install` 报 `externally-managed-environment`**
Ubuntu 24.04 的 PEP 668 限制。必须先 `python3 -m venv venv_gem5 && source venv_gem5/bin/activate`（见第 3 步），不要用 `--break-system-packages` 硬装。

**Q3：`scons: command not found`**
服务器已全局安装 `scons` 4.5.2，正常不会遇到。若在别的容器里，`sudo apt install scons`。

**Q4：编译很慢 / 想更快**
- `-j` 用满核数：`scons build/X86/gem5.opt -j$(nproc)`
- 只跑 x86 就编 `build/X86`，不要编 `build/ALL`（ALL 要多编 ARM/RISC-V/SPARC 等）
- 多次编译是增量的，别删 `build/` 目录

**Q5：`-j` 开太大把内存打满？**
gem5 编译时单个编译单元内存占用较高，内存小的机器把 `-j` 降到 `nproc/2` 或更低，否则可能 OOM。

**Q6：磁盘会不会不够？**
编译产物（`build/`）会占几 GB 到十几 GB，`ALL` 最大。清理可用 `scons -c build/X86`，或直接删 `build/` 下不再需要的目标（下次编译会重来）。

**Q7：用 `build/X86/gem5.opt` 跑 ARM 示例失败**
实际报错是 `NameError: name 'ArmTimingSimpleCPU' is not defined` —— 该构建只编了 x86，`m5.objects` 里没有 ARM 的 SimObject 类。改用 `build/ALL/gem5.opt` 或单独 `scons build/ARM/gem5.opt`。原理见 [`gem5构建产物与运行模式说明.md`](./gem5构建产物与运行模式说明.md)。

**Q8：`Exiting @ tick ...` 那行的 cause 含义**
- `because exiting with last active thread context` → 客户程序正常退出（**成功**）
- `because m5_exit instruction encountered` → 跑了伪指令 `m5_exit`
- `because simulate() limit reached` → 达到 `--max-tick` 等上限
- `because an error occurred` → 出错，看日志里第一个 `panic:`/`fatal:`

**Q9：机器重启 / ssh 重连后继续**
编译产物和 venv 都在磁盘上，重新登录后只需 `cd ~/CA_homework/gem-5 && source venv_gem5/bin/activate` 再 `scons ...`（增量）或直接跑 `build/ALL/gem5.opt`。

---

## 10. 本目录文件说明

| 文件 | 作用 |
| --- | --- |
| `如何跑通gem5示例程序.md` | 本文档 |
| `gem5构建产物与运行模式说明.md` | 概念说明：`build/<ISA>/gem5.opt` 是什么、SE 与 FS 模式的区别与选型 |
| `run_hello.sh` | 一键跑通脚本：检查编译产物 → 跑 `simple.py` → 校验 `Hello world!` → 日志存到 `logs/` |
| `run_my_program.py` | 参数化的 SE 模式配置，用来跑自己的 x86 可执行文件 |
| `hello.c` | 示例 C 程序（`gcc hello.c -o hello -static`） |
| `logs/` | 一键脚本保存的运行日志（如 `hello_X86.log`） |
