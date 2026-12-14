# Neural-ART 裸机流式编程架构笔记

[English](architecture.md)

基于 **STM32N657（NUCLEO-N657X0-Q）** 脱离编译器生成代码、直接通过 `ll_aton` 驱动 Neural-ART 硬件单元的实板工程要点。

## 1. 平台前置条件（电源、RAMCFG、RIFSC）

在任意 Neural-ART 单元访问 `AXISRAM3..6` 之前，必须完成三步平台初始化：

1. 使能 `RAMCFG` 时钟并清除目标 SRAM 关断位（`RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD`），同时在 `RCC->MEMENR` 中使能对应内存时钟。
2. 使能 NPU 时钟并执行一次复位脉冲（`__HAL_RCC_NPU_FORCE_RESET()` / `RELEASE_RESET()`）。
3. 通过 RIFSC 为 NPU 总线主设备与外设从接口配置安全 + 特权属性（`HAL_RIF_RIMC_ConfigMasterAttributes` 配合 `RIF_MASTER_INDEX_NPU`，`HAL_RIF_RISC_SetSlaveSecureAttributes` 配合 `RIF_RISC_PERIPH_INDEX_NPU`）。

遗漏任一步通常表现为 DMA 静默挂起或输出缓冲区全零。

## 2. 1D `STRENG` 极简配置（`raw = 1`）

对于长度为 `N` 的连续 1D `int8_t` 张量，`LL_Streng_TensorInitTypeDef` 无需构造 4D 形状或通道步长：

- `dir = 0`（内存 → 流矩阵）或 `1`（流矩阵 → 内存）
- `raw = 1`，`frame_tot_cnt = 1`
- `offset_start = 0`，`offset_end = N`，`offset_limit = N + 64`
- `nbits_in = 8`，`nbits_out = 8`，`align_right = 0`，`nbits_unsigned = 0`

使能顺序应始终遵循**从下游到上游**（输出 `STRENG` → 下游 `ARITH` → 上游 `ARITH` → 输入 `STRENG`），完成后轮询输出 `STRENG` 的 `RUNNING` 位（`ATON_STRENG_CTRL_RUNNING_LSB`）。

## 3. `ARITH` 原语与 `LOGICALOP` 语义

- **定点 `AFFINE`**：`A_scalar` 与 `B_scalar` 为有符号 16 位整数（`[-32768, 32767]`）。若要无溢出地计算 `0.75 * V + 1.0 * I_syn`，可取 `shift_o = 14`、`A_scalar = 12288`、`B_scalar = 16384`、`saturation_o = 1`、`rounding_o = 0`，等价于 `sat_i8((3*V + 4*I_syn) >> 2)`。
- **硬件比较（`EQ`、`LT`、`LE`、`GT`、`GE`）**：配置 `inbytes_x = 0`、`outbytes_x = 1`、`inbytes_y = 0`、`outbytes_y = 1`、`outbytes_o = 1`、`dualinput = 1`，输出为 `0x01`（真）/ `0x00`（假）。
- **逻辑非与按位取反（`ARITH_NOT_X`）**：`LL_Arithacc_Init()` 会显式置位 `ATON_ARITH_CTRL.LOGICALOP = 1`，使 `ARITH_NOT_X` 表现为逻辑非 `!x`；初始化后调用 `ATON_ARITH_CTRL_SET_LOGICALOP(..., 0)` 清零该位，同一硬件单元即切换为按位取反 `~x`。

## 4. 零重配快触发

标准 `LL_ATON_DisableUnits_Init()` 会触发 `CONFCLR`，清空全部配置寄存器导致下次调用被迫完整重配。对于张量地址固定的重复调用场景：

1. 一次性完成 `ARITH`、`STRENG` 与 `STRSWITCH` 配置。
2. 读取各单元 `CTRL` 寄存器并掩去 `~(EN_MASK | CLR_MASK)` 后缓存。
3. 每步执行：按从下游到上游写入 `snap | EN_MASK` → `__DSB()` → 轮询输出 `STRENG` `RUNNING` 位 → 写入 `snap | CLR_MASK` 并等待 `CLR` 自清零。

**不可在快触发路径中调用 `ATON_DISABLE_CLR` 宏**：该宏基于复位默认值 `CTRL_DT` 写入，会覆盖 `STRENG` 的 `DIR` 与 `SIZE0` 配置位。

## 5. 消除 Cache 维护开销与 VOS1 规格内提频

- **MPU Non-Cacheable 区域**：通过 ARMv8.1-M 的 `HAL_MPU_ConfigMemoryAttributes` / `HAL_MPU_ConfigRegion` 将 `AXISRAM4` 共享区（`0x34270000`–`0x3427FFFF`，64 KB）设为 `INNER_OUTER(MPU_NOT_CACHEABLE)`，彻底省去每步 `SCB_CleanDCache_by_Addr` 与 `SCB_InvalidateDCache_by_Addr`，300 MHz 下 2 级融合耗时由 `22.48 µs` 降至 `15.17 µs`。
- **VOS1（0.8 V）安全提频**：CubeMX 默认模板将 `IC6`（NPU）分频至 `300 MHz`、`IC11`（AXISRAM3–6）分频至 `400 MHz`。在 VOS1 额定上限内（CPU ≤ 600 MHz，AXI ≤ 400 MHz，NPU ≤ 800 MHz，AXISRAM3–6 ≤ 600 MHz），配置 `PLL2 = 800 MHz` → `IC6 = PLL2 / 1 = 800 MHz` 且 `IC11 = PLL1 / 2 = 600 MHz`，可将 2 级融合压缩至 **6.05 µs**，3 级完整 LIF 压缩至 **8.83 µs**。
