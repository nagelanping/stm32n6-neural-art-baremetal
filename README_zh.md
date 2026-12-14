# STM32N6 Neural-ART 裸机硬件原语与异构 SNN 实战

[English](README.md)

面向 **STM32N657 Neural-ART NPU**（`NUCLEO-N657X0-Q`，Cortex-M55 + Helium MVE + Neural-ART NPU）的底层裸机编程与异构计算实验。项目脱离自动生成的 `network.c`，直接通过 `ll_aton` C API 与寄存器宏驱动 NPU 硬件单元。

文内全部性能数据均在 **STM32N657 实体开发板**（纯内部 SRAM，CPU 600 MHz DWT 周期计数）上实测，并与 Cortex-M55 软件参考实现完成 **4,096 字节逐字节比对（0 误差）**。

---

## 核心特性

- **零编译器生成代码（0 B `network.c`）**：纯手写 `ll_aton` 原语直接配置 `ARITH_ACC_V2`、`STREAM_ENG_V2` 与 `STRSWITCH`，解锁常规模型前端未开放的硬件比较（`GE/EQ/LT/LE/GT`）与位逻辑（`AND/OR/XOR/NOT`）算子。
- **片内多级 DAG 流式融合（零中间 SRAM 落盘）**：
  - **2 级片内融合**：`ARITH#0 (AFFINE: 0.75*V + I_syn)` → `ARITH#1 (GE: >= V_th)`，直接产出 `0/1` 脉冲张量。
  - **3 级完整 LIF 神经元（分支广播 + 双输出）**：`ARITH#0` 输出同时广播给 `ARITH#1 (GE)` 与 `ARITH#2 (软重置: V_cand - 64*S)`，单次硬件触发同步写回脉冲 `S` 与下一拍膜电位 `V_next`，无需插入 `RECBUF` 且无死锁。
- **0.12 µs 零重配快触发**：通过快照 `CTRL` 配置位并仅置 `CLR=1`（保留配置而非 `CONFCLR`），将单次触发开销压缩至 **74 个 CPU 周期（0.12 µs）**。
- **4,096 神经元 6.05 µs / 8.83 µs（最高快于 600 MHz Helium MVE 3.67×）**：配合 Cortex-M55 MPU `Normal Non-Cacheable` 共享内存与 VOS1 规格内提频（**NPU 800 MHz / AXISRAM3–6 600 MHz**），2 级融合压至 **6.05 µs**（677 M elements/s），3 级完整双输出 LIF 压至 **8.83 µs**（2.15 ns/神经元），同时释放 Cortex-M55 异步并发。
- **M55 Helium + NPU 异构递归 SNN**：在 4,096 神经元递归 SNN 中按脉冲稀疏度动态路由 CPU SIMD 与 NPU，端到端提速 **4.05×**（197.76 µs → 48.83 µs/步），128 步混合序列签名完全一致（`0xe590295f`）。

---

## 片内三级完整 LIF 硬件流图

单次触发在 NPU 片内完成膜电位衰减、突触累加、阈值比较发放与软重置，零中间张量落盘：

```mermaid
flowchart LR
    S0["STRENG 0 (V)"] --> A0["ARITH 0: AFFINE<br/>V_cand = sat((3V + 4I) >> 2)"]
    S1["STRENG 1 (I_syn)"] --> A0
    S2["STRENG 2 (V_th)"] --> A1["ARITH 1: X_GE_Y<br/>S = (V_cand >= V_th) ? 1 : 0"]
    A0 -->|"STRSWITCH 广播"| A1
    A0 -->|"STRSWITCH 广播"| A2["ARITH 2: AFFINE<br/>V_next = sat(V_cand - 64*S)"]
    A1 -->|"STRSWITCH 广播"| A2
    A1 --> S8["STRENG 8 (脉冲 S)"]
    A2 --> S9["STRENG 9 (膜电位 V_next)"]
```

---

## 实板性能基准（NUCLEO-N657X0-Q，4,096 INT8 神经元）

全部计时为预热 8 次后连续 64 次均值（CPU 600 MHz，DWT `CYCCNT` 配合 `__DSB()` 与编译器内存屏障），每项均通过 **0 / 4,096 字节误差校验**。

### 1. 两级片内融合：`S = (sat_i8((3*V + 4*I_syn) >> 2) >= V_th)`

| 实现方式 | NPU / AXISRAM 时钟 | 共享区属性 | 周期（600 MHz） | 单次耗时 | 相对标量 | 相对 MVE |
|---|---|---|---:|---:|---:|---:|
| Cortex-M55 标量（`-O3`） | — | Cacheable | 72,256.8 | 120.43 µs | 1.00× | 0.18× |
| Cortex-M55 Helium MVE（`arm_mve.h`） | — | Cacheable | 13,327.4 | 22.21 µs | 5.42× | 1.00× |
| NPU 手搓 2 级（标准 `LL_*_Init` 重配） | 300 / 400 MHz | Cacheable | 20,482.5 | 34.14 µs | 3.53× | 0.65× |
| NPU 手搓 2 级（零重配快触发） | 300 / 400 MHz | Cacheable | 13,485.2 | 22.48 µs | 5.36× | 0.99× |
| NPU 手搓 2 级（快触发 + MPU NC） | 300 / 400 MHz | Non-Cacheable | 9,101.3 | 15.17 µs | 7.94× | 1.46× |
| **NPU 手搓 2 级（快触发 + MPU NC + VOS1 提频）** | **800 / 600 MHz** | **Non-Cacheable** | **3,628.0** | **6.05 µs** | **19.91×** | **3.67×** |

### 2. 三级完整 LIF（泄漏累加 + 阈值发放 + 软重置双输出）

| 实现方式 | NPU / AXISRAM 时钟 | 共享区属性 | 周期（600 MHz） | 单次耗时 | 相对 MVE |
|---|---|---|---:|---:|---:|
| Cortex-M55 Helium MVE | — | Cacheable | 15,569.2 | 25.95 µs | 1.00× |
| NPU 3 级 DAG（零重配快触发） | 300 / 400 MHz | Cacheable | 19,066.0 | 31.78 µs | 0.82× |
| NPU 3 级 DAG（快触发 + MPU NC） | 300 / 400 MHz | Non-Cacheable | 13,602.6 | 22.67 µs | 1.14× |
| **NPU 3 级 DAG（快触发 + MPU NC + VOS1 提频）** | **800 / 600 MHz** | **Non-Cacheable** | **5,297.0** | **8.83 µs** | **2.94×** |

---

## 实板硬件要点

1. **硬件比较原生输出 `0x01 / 0x00`**：5 种 `ARITH` 比较算子（`EQ/LT/LE/GT/GE`）直接处理有符号 `int8_t` 流，真值输出 `0x01`、假值输出 `0x00`，与二值脉冲张量天然对齐。
2. **`ARITH_NOT_X` 与 `CTRL.LOGICALOP`**：`LL_Arithacc_Init()` 对 `ARITH_NOT_X` 默认置位 `LOGICALOP = 1`，表现为逻辑非 `!x`；初始化后手动清零 `LOGICALOP = 0`，即切换为按位取反 `~x`。两种模式均实测 0 误差。
3. **非对称深度片内 DAG 广播**：3 级 LIF 中 `ARITH#0` 同时扇出至 `ARITH#1` 与 `ARITH#2`，硬件内部流控可直接吸收 1 级流水延迟差，无需额外插入 `RECBUF`。
4. **软复位保留配置**：`ATON_DISABLE_CLR` 宏基于默认值 `CTRL_DT` 写入，会清除 `STRENG` 的 `DIR`/`SIZE0` 位；快触发须先快照 `CTRL & ~(EN | CLR)` 再叠加 `CLR` / `EN`。

更多底层细节见 [docs/architecture_zh.md](docs/architecture_zh.md)，递归 SNN 动态路由实测见 [docs/recurrent-snn-report_zh.md](docs/recurrent-snn-report_zh.md)。

---

## 复现方式

本仓库仅包含原创应用代码与文档，不附带第三方 SDK 文件。在标准的 NUCLEO-N657X0-Q CubeMX FullSecure FSBL 工程中引入本地 STM32CubeN6（HAL + `stm32n6xx_hal_rif.c`）与 ST Edge AI Core（`ll_aton.c`、`ll_aton_runtime.c`、`ll_aton_util.c`、`mcu_cache.c`），编译 [src/primitives/primitives.c](src/primitives/primitives.c) 并在 `main()` 中调用 `probe()` 即可：

```bash
arm-none-eabi-objcopy -O binary Template_FSBL.elf hw_primitives.bin
od -An -tx4 -N8 hw_primitives.bin
stm32_programmer_cli -c port=SWD -w hw_primitives.bin 0x34180400 -v -g 0x34180400
python3 scripts/read_report.py Template_FSBL.elf
```
