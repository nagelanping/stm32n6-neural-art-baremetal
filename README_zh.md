# STM32N6 Neural-ART 裸机架构研究与底层实测

[English](README.md)

本仓库记录针对 **STM32N657 Neural-ART NPU**（`NUCLEO-N657X0-Q` 开发板，Cortex-M55 + Helium MVE + Neural-ART NPU，纯内部 SRAM 运行）的系统性底层研究与工程验证。实验脱离 ST Edge AI 编译器生成的网络封装代码（`network.c`）与预编译微码表（`network_ecblobs.h`），直接通过 `ll_aton` 与寄存器接口驱动流引擎、算术单元、卷积阵列、内部路由矩阵及硬件 Epoch Controller。

文内全部延迟数据均在实体 STM32N657 芯片上测得（Cortex-M55 600 MHz DWT 周期计数，预热 8 次后连续测量 64 次取均值，并配合硬件与编译器内存屏障）。全部硬件输出结果均在板端参考实现与主机独立复算中完成逐字节比对，所有配置下误差均为 0 字节。

---

## 研究脉络与主要成果

实验按硬件抽象层级逐步深入，覆盖从单算子解锁到多步自主并发调度的完整路径：

1. **裸机 `ARITH_ACC_V2` 原语与片内多级 LIF 流水线**：直接配置算术单元，启用常规 TFLite/ONNX 前端未暴露的有符号 INT8 硬件比较与按位逻辑运算；通过片内路由矩阵（`STRSWITCH`）串联三级算术单元，在单次硬件触发内完成膜电位衰减、突触累加、阈值发放与软重置，避免中间张量落盘。
2. **零重配快触发、MPU 属性配置与 VOS1 时钟释放**：利用硬件控制寄存器中“清流水线状态”与“清配置寄存器”分离的机制，将单次触发开销压缩至亚微秒级；结合 Cortex-M55 MPU 将共享 SRAM 设为非缓存属性以消除 Cache 维护开销，并在 VOS1 规格上限内将 NPU 与 AXISRAM3–6 提升至 800 MHz / 600 MHz。
3. **裸机 `CONV_ACC_V2` 通用 INT8 矩阵乘与原位动态改权**：沿输入通道维级联全部四个卷积加速器，在零生成代码条件下构建通用 INT8 矩阵乘（GEMM）；推导并验证权重与激活的物理分块布局公式，使 CPU 能够在不重打包、不重配 NPU 的前提下，以 O(1) 复杂度原位更新 SRAM 中的单个突触权重。
4. **单 Epoch 全硬件融合递归 SNN（`4×CONVACC → 3×ARITH`）**：将四路卷积级联输出的突触电流流直接接入三级 LIF 算术管线，在单次硬件触发内同步产出脉冲张量与下一拍膜电位，实现零中间电流落盘且无需插入 `RECBUF`。
5. **手写 `EPOCHCTRL` 硬件微码与 Cortex-M55 真实并发**：手工编码 5,388 字节微码程序（657 条指令，经 ST `ecasm` 往返反汇编逐字节验证），由片内 Epoch Controller 状态机在 CPU 仅需 16.7 ns 发起启动后，自主连续推进 16 步乒乓递归 SNN。通过将 NPU 数据区与 CPU 工作区分别隔离在 `AXISRAM3–5` 与 `AXISRAM2`，实测 Cortex-M55 Helium MVE 与 Neural-ART 达到 99.91% 的时间并发重叠率。

---

## 单 Epoch 全硬件融合递归 SNN 数据流

融合架构通过九个流引擎驱动四路级联卷积单元与三级算术单元，在片内形成单次触发的连续数据流。硬件内部流控机制可直接吸收阈值分支与软重置分支之间的一级路径深度差，无需额外配置 `RECBUF`：

```mermaid
flowchart LR
    S_in["STRENG 4–7（输入脉冲 S_prev）"] --> CA["CONVACC 0→1→2→3<br/>沿 K 维 24-bit 部分和级联"]
    W_in["STRENG 2（打包权重 W）"] --> CA
    CA -->|"I_syn（片内直连流）"| A0["ARITH 0：衰减与积分<br/>V_cand = sat((3V + 4I_syn) >> 2)"]
    V_in["STRENG 0（膜电位 V_prev）"] --> A0
    T_in["STRENG 1（阈值 V_th）"] --> A1["ARITH 1：阈值比较<br/>S_next = (V_cand >= V_th) ? 1 : 0"]
    A0 -->|"STRSWITCH 广播"| A1
    A0 -->|"STRSWITCH 广播"| A2["ARITH 2：软重置<br/>V_next = sat(V_cand - 64*S_next)"]
    A1 -->|"STRSWITCH 广播"| A2
    A1 --> S_out["STRENG 8（输出脉冲 S_next）"]
    A2 --> V_out["STRENG 9（输出膜电位 V_next）"]
```

---

## 实板性能基准（`NUCLEO-N657X0-Q`，CPU 600 MHz）

除特别注明外，VOS1 组均在 **CPU 600 MHz / NPU 800 MHz / AXISRAM3–6 600 MHz** 与 MPU `Normal Non-Cacheable` 共享内存条件下测得。

### 1. 逐元素片内 LIF 原语（4,096 INT8 神经元）

| 计算任务 | 实现路径 | NPU / AXISRAM 时钟 | 周期（600 MHz） | 单次耗时 | 相对 MVE |
|---|---|---|---:|---:|---:|
| 2 级融合（衰减 + 发放） | Cortex-M55 标量（`-O3`） | — | 72,256.8 | 120.43 µs | 0.18× |
| 2 级融合（衰减 + 发放） | Cortex-M55 Helium MVE | — | 13,327.4 | 22.21 µs | 1.00× |
| 2 级融合（衰减 + 发放） | NPU 快触发 + MPU NC | 300 / 400 MHz | 9,101.3 | 15.17 µs | 1.46× |
| 2 级融合（衰减 + 发放） | **NPU 快触发 + MPU NC（VOS1）** | **800 / 600 MHz** | **3,628.0** | **6.05 µs** | **3.67×** |
| 3 级完整 LIF（双输出） | Cortex-M55 Helium MVE | — | 15,569.2 | 25.95 µs | 1.00× |
| 3 级完整 LIF（双输出） | **NPU 3 级 DAG（VOS1）** | **800 / 600 MHz** | **5,297.0** | **8.83 µs** | **2.94×** |

### 2. 裸机 `CONV_ACC_V2` INT8 GEMM（四路级联，VOS1 800 / 600 MHz）

| 矩阵尺寸（`M×K×N`） | M55 标量 | Helium MVE | NPU 标准重配 | NPU 快触发 | 有效吞吐 |
|---|---:|---:|---:|---:|---:|
| `24×37×29`（非对齐） | 320.55 µs | 78.81 µs | 14.91 µs | **2.86 µs** | 18.02 GOPS |
| `64×64×64` | 3,175.45 µs | 506.40 µs | 21.85 µs | **7.22 µs** | 72.63 GOPS |
| `256×64×64` | — | — | 36.13 µs | **22.76 µs** | 92.16 GOPS |
| `512×64×64` | — | — | 56.90 µs | **43.52 µs** | 96.39 GOPS |
| `1024×64×64` | — | — | 98.49 µs | **85.16 µs** | **98.51 GOPS** |

在 `64×64×64` 矩阵的 16 步在线学习闭环中，CPU 每步依据权重索引公式在 SRAM 原位修改 64 个突触耗时 **20.66 µs**，配合 **7.23 µs** 的 NPU 矩阵乘，端到端闭环均值为 **27.84 µs/步**（累计 1,024 次突触更新全部 0 误差）。

### 3. 4,096 神经元递归 SNN 演进对照（完整突触计算 + LIF 更新）

| 阶段 / 架构 | NPU / AXISRAM 时钟 | 平均耗时 / 步 | 说明 |
|---|---|---:|---|
| 编译器基线（`network.c` + 标量更新） | 300 / 400 MHz | 197.76 µs | 稀疏度动态路由基线 |
| 快触发 + M55 Helium MVE 路由 | 300 / 400 MHz | 48.83 µs | 相对基线提速 4.05×，128 步签名 `0xe590295f` |
| Cortex-M55 Helium MVE（完整 GEMM + LIF） | — | 173.03 µs | 稠密 64×64×64 纯 CPU 参考实现 |
| **裸机 `4×CONVACC → 3×ARITH`（CPU 乒乓）** | **800 / 600 MHz** | **10.47 µs** | 16 步闭环总计 167.57 µs，0 B `network.c` |
| **裸机 `EPOCHCTRL` 自主微码（16 步）** | **800 / 600 MHz** | **9.95 µs** | 16 步总计 159.20 µs，CPU 仅 16.7 ns 启动 |

### 4. Cortex-M55 Helium MVE 与 `EPOCHCTRL` 自主并发

在 Epoch Controller 于 `AXISRAM3–5` 自主推进全部 16 步递归 SNN 的同时，Cortex-M55 在 `AXISRAM2` 并行执行可校验的 Helium MVE INT8 矩阵点积任务：

| NPU / AXISRAM 时钟 | NPU 独立耗时 ($T_{\text{npu}}$) | CPU 独立耗时 ($T_{\text{cpu}}$) | 并发总耗时 ($T_{\text{both}}$) | 时间重叠率 |
|---|---:|---:|---:|---:|
| 300 / 400 MHz | 420.58 µs | 440.98 µs（376,832 MAC） | **441.34 µs** | **99.914%** |
| 800 / 600 MHz | 159.20 µs | 173.91 µs（155,648 MAC） | **174.05 µs** | **99.912%** |

---

## 核心硬件机制发现

1. **物理张量与权重打包规律**：四路级联 `CONV_ACC_V2` 按 16×16 通道块（`[N/16][K/16][16 out][16 in]`）读取权重流，激活与输出按 16 通道平面（`[C/16][M][16]`）组织。该映射与编译器生成的权重镜像逐字节一致，使运行期 O(1) 原位改权成为可能。
2. **末级直出 INT8 与 `CONV → ARITH` 融合**：编译器常规路径由卷积阵列输出 INT16 再交由算术单元重定量化；实板验证末级 `CONV_ACC_V2` 可直接完成右移饱和并输出 INT8 流，经 `STRSWITCH` 直连 `ARITH_ACC_V2`，省去中间 SRAM 读写且无需 `RECBUF`。
3. **硬件比较与逻辑/按位取反语义**：五种 `ARITH` 比较算子在有符号 INT8 流上原生输出 `0x01`/`0x00`，与二值脉冲表示天然一致；初始化 `ARITH_NOT_X` 后清零 `LOGICALOP` 位，可将同一硬件单元从逻辑非（`!x`）切换为按位取反（`~x`）。
4. **Epoch Controller 寻址与轮询行为**：微码指令中的单元编号对应相对于 NPU 基地址的 4 KiB 寄存器页索引，而非运行库枚举值；`Poll` 指令的 32 位定时字段直接影响轮询间隔而非单纯的最大超时上限，沿用参考值 `100` 可避免额外等待开销。

完整架构原理解析见 [docs/architecture_zh.md](docs/architecture_zh.md)，异构稀疏动态路由实测见 [docs/recurrent-snn-report_zh.md](docs/recurrent-snn-report_zh.md)。

---

## 仓库结构

| 路径 | 说明 |
|---|---|
| [src/primitives/primitives.c](src/primitives/primitives.c) | 裸机 `ARITH_ACC_V2` 测试套件（19 项逐字节验证、2/3 级 LIF 融合、MPU 与 VOS1 时钟基准） |
| [src/conv_gemm/conv_baremetal.c](src/conv_gemm/conv_baremetal.c) | 裸机四路级联 `CONV_ACC_V2` 通用 INT8 GEMM、打包/解包与双时钟基准 |
| [src/conv_fused/conv_fused.c](src/conv_fused/conv_fused.c) | 大 `M` 吞吐扩展、O(1) 原位动态改权闭环与单 Epoch `4×CONVACC → 3×ARITH` 融合 SNN |
| [src/ec_autonomous/ec_autonomous.c](src/ec_autonomous/ec_autonomous.c) | 手写 `EPOCHCTRL` 微码生成器、16 步自主递归 SNN 与 M55 Helium 并发实测 |
| [src/recurrent_snn/loop_fast.c](src/recurrent_snn/loop_fast.c) | 4,096 神经元递归 SNN 异构动态路由与零重配快触发实现 |
| [scripts/](scripts/) | 主机端 Python 校验脚本（`read_report.py`、`read_conv_gemm.py`、`read_conv_fused.py`、`read_ec_autonomous.py`），通过 SWD HOTPLUG 读取 SRAM 并独立复算 |
| [docs/architecture_zh.md](docs/architecture_zh.md) | Neural-ART 裸机架构与流式编程指南（[English](docs/architecture.md)） |
| [docs/recurrent-snn-report_zh.md](docs/recurrent-snn-report_zh.md) | 异构递归 SNN 深度优化报告（[English](docs/recurrent-snn-report.md)） |

---

## 构建与复现

本仓库仅包含原创应用代码、验证脚本与文档。在标准的 `NUCLEO-N657X0-Q` STM32CubeMX FullSecure FSBL 工程中引入以下本地依赖即可编译运行：

- **STM32CubeN6**（实测版本 v1.4.1），启用 RIF HAL（`HAL_RIF_MODULE_ENABLED`）
- **ST Edge AI Core**（实测版本 v4.1.0）底层驱动源文件（`ll_aton.c`、`ll_aton_runtime.c`、`ll_aton_util.c`、`mcu_cache.c`）
- **Arm GNU Toolchain**（实测版本 16.2），面向 Cortex-M55 编译（`-mcpu=cortex-m55 -mfpu=fpv5-d16 -mfloat-abi=hard -mcmse -O3`）

在工程中择一引入 `src/` 下的实验源码并在 `main()` 中调用 `probe()`，编译后转换为裸二进制镜像下载至内部 `AXISRAM2`（`0x34180400`），再使用 `scripts/` 中对应脚本读取并校验板端结果：

```bash
arm-none-eabi-objcopy -O binary Template_FSBL.elf image.bin
od -An -tx4 -N8 image.bin
stm32_programmer_cli -c port=SWD -w image.bin 0x34180400 -v -g 0x34180400
python3 scripts/read_ec_autonomous.py --elf Template_FSBL.elf
```

## 许可协议

本仓库中的原创源码与文档采用 [MIT License](LICENSE) 开源。第三方厂商头文件与库（STM32CubeN6 HAL、ST Edge AI `ll_aton`）未在此分发，仍受各自原始协议约束。
