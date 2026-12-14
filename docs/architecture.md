# Bare-Metal Neural-ART Streaming Architecture Notes

[中文版](architecture_zh.md)

Engineering notes distilled from silicon bring-up on **STM32N657 (NUCLEO-N657X0-Q)** using `ll_aton` directly without compiler-generated epoch tables.

## 1. Platform Prerequisites (Power, RAMCFG, RIFSC)

Before any Neural-ART unit can access `AXISRAM3..6`, three platform steps are mandatory:

1. Enable `RAMCFG` clock and clear the SRAM shutdown bit (`RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD`) alongside `RCC->MEMENR`.
2. Enable NPU clock and toggle NPU reset (`__HAL_RCC_NPU_FORCE_RESET()` / `RELEASE_RESET()`).
3. Configure RIFSC master & slave attributes so the NPU bus master holds Secure + Privileged access (`HAL_RIF_RIMC_ConfigMasterAttributes` with `RIF_MASTER_INDEX_NPU` and `HAL_RIF_RISC_SetSlaveSecureAttributes` with `RIF_RISC_PERIPH_INDEX_NPU`).

Omitting any step causes silent DMA stalls or zero-filled output buffers.

## 2. Minimal 1D `STRENG` Configuration (`raw = 1`)

For contiguous 1D `int8_t` tensors of length `N`, `LL_Streng_TensorInitTypeDef` does not require 4D tensor geometry:

- `dir = 0` (memory → switch) or `1` (switch → memory)
- `raw = 1`, `frame_tot_cnt = 1`
- `offset_start = 0`, `offset_end = N`, `offset_limit = N + 64`
- `nbits_in = 8`, `nbits_out = 8`, `align_right = 0`, `nbits_unsigned = 0`

Always enable units from **downstream to upstream** (output `STRENG` → downstream `ARITH` → upstream `ARITH` → input `STRENG`), and wait on the output `STRENG` `RUNNING` bit (`ATON_STRENG_CTRL_RUNNING_LSB`).

## 3. `ARITH` Unit Primitives & `LOGICALOP`

- **Fixed-point `AFFINE`**: `A_scalar` and `B_scalar` are signed 16-bit (`[-32768, 32767]`). To compute `0.75 * V + 1.0 * I_syn` without overflow, choose `shift_o = 14`, `A_scalar = 12288`, `B_scalar = 16384`, `saturation_o = 1`, `rounding_o = 0`, which evaluates `sat_i8((3*V + 4*I_syn) >> 2)` identically to integer arithmetic shifts.
- **Comparison (`EQ`, `LT`, `LE`, `GT`, `GE`)**: Set `inbytes_x = 0`, `outbytes_x = 1`, `inbytes_y = 0`, `outbytes_y = 1`, `outbytes_o = 1`, `dualinput = 1`. Output is `0x01` (true) / `0x00` (false).
- **Logical vs Bitwise NOT (`ARITH_NOT_X`)**: `LL_Arithacc_Init()` explicitly sets `ATON_ARITH_CTRL.LOGICALOP = 1`, making `ARITH_NOT_X` evaluate `!x`. Clearing `LOGICALOP = 0` via `ATON_ARITH_CTRL_SET_LOGICALOP(..., 0)` restores true bitwise inversion `~x`.

## 4. Zero-Reconfiguration Fast Trigger

Standard `LL_ATON_DisableUnits_Init()` issues `CONFCLR`, erasing all configuration registers and forcing full re-initialization on the next call. For repeated invocations over fixed tensor addresses:

1. Configure `ARITH`, `STRENG`, and `STRSWITCH` once.
2. Snapshot each unit's `CTRL` register masked with `~(EN_MASK | CLR_MASK)`.
3. Per step: write `snap | EN_MASK` downstream-to-upstream → `__DSB()` → poll output `STRENG` `RUNNING` → write `snap | CLR_MASK` and wait for `CLR` self-clear.

Do **not** call `ATON_DISABLE_CLR` in the fast path: it writes `CTRL_DT | CLR_MASK`, overwriting `STRENG` `DIR` and `SIZE0` fields.

## 5. Eliminating Cache Overhead & VOS1 Clock Scaling

- **MPU Non-Cacheable Region**: Marking `0x34270000`–`0x3427FFFF` (64 KB in `AXISRAM4`) as `INNER_OUTER(MPU_NOT_CACHEABLE)` via ARMv8.1-M `HAL_MPU_ConfigMemoryAttributes` / `HAL_MPU_ConfigRegion` eliminates `SCB_CleanDCache_by_Addr` and `SCB_InvalidateDCache_by_Addr` entirely, cutting 2-stage latency from `22.48 µs` to `15.17 µs` at 300 MHz.
- **VOS1 Clock Scaling (0.8 V)**: CubeMX templates default `IC6` (NPU) to `300 MHz` and `IC11` (AXISRAM3–6) to `400 MHz`. Within VOS1 datasheet limits (CPU ≤ 600 MHz, AXI ≤ 400 MHz, NPU ≤ 800 MHz, AXISRAM3–6 ≤ 600 MHz), configuring `PLL2 = 800 MHz` → `IC6 = PLL2 / 1 = 800 MHz` and `IC11 = PLL1 / 2 = 600 MHz` brings 2-stage fusion to **6.05 µs** and 3-stage full LIF to **8.83 µs**.
