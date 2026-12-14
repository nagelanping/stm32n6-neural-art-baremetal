# STM32N6 Neural-ART Bare-Metal Primitives & Heterogeneous SNN

[中文版](README_zh.md)

Low-level bare-metal exploration of the **STM32N657 Neural-ART NPU** (`NUCLEO-N657X0-Q`, Cortex-M55 + Helium MVE + Neural-ART NPU), bypassing auto-generated `network.c` to drive NPU hardware units directly via `ll_aton` C APIs and register macros.

All benchmarks below are **measured on physical STM32N657 silicon** (internal SRAM only, DWT cycle counter @ 600 MHz CPU) and **bit-exact verified (0 mismatches across 4,096 INT8 elements)** against Cortex-M55 reference implementations.

---

## Highlights

- **Zero compiler-generated code (`0 B network.c`)**: Hand-crafted `ll_aton` primitives directly configuring `ARITH_ACC_V2`, `STREAM_ENG_V2`, and `STRSWITCH` — unlocking hardware comparison (`GE/EQ/LT/LE/GT`) and bitwise logic (`AND/OR/XOR/NOT`) ops not exposed by standard TFLite/ONNX frontends.
- **On-chip multi-stage DAG fusion (zero intermediate SRAM writeback)**:
  - **2-stage fused pipeline**: `ARITH#0 (AFFINE: 0.75*V + I_syn)` → `ARITH#1 (GE: >= V_th)` → `0/1` spikes.
  - **3-stage full LIF neuron with branch broadcast & dual output**: `ARITH#0` fans out to both `ARITH#1 (GE)` and `ARITH#2 (soft-reset: V_cand - 64*S)`, producing both spike tensor `S` and reset membrane potential `V_next` in a single hardware trigger without deadlocking or needing `RECBUF`.
- **0.12 µs zero-reconfiguration fast trigger**: Snapshotting `CTRL` config bits and issuing selective soft-clear (`CLR=1`, preserving config instead of `CONFCLR`) cuts trigger overhead to **74 CPU cycles (0.12 µs)**.
- **6.05 µs / 8.83 µs for 4,096 neurons (up to 3.67× faster than 600 MHz Helium MVE)**: Combining Cortex-M55 MPU `Normal Non-Cacheable` SRAM with VOS1-compliant clock scaling (**NPU 800 MHz / AXISRAM3–6 600 MHz**) drives 4,096-element 2-stage fusion to **6.05 µs** (677 M elements/s) and full 3-stage dual-output LIF to **8.83 µs** (2.15 ns/neuron), while freeing the Cortex-M55 for asynchronous execution.
- **Heterogeneous M55 Helium + NPU recurrent SNN**: Dynamic sparsity-aware routing on a 4,096-neuron recurrent SNN achieves **4.05× end-to-end speedup** (197.76 µs → 48.83 µs/step) with identical 128-step state signature (`0xe590295f`).

---

## On-Chip 3-Stage Full LIF Hardware Topology

Single hardware trigger executes membrane decay, synaptic integration, threshold firing, and soft reset completely on-chip with zero intermediate SRAM traffic:

```mermaid
flowchart LR
    S0["STRENG 0 (V)"] --> A0["ARITH 0: AFFINE<br/>V_cand = sat((3V + 4I) >> 2)"]
    S1["STRENG 1 (I_syn)"] --> A0
    S2["STRENG 2 (V_th)"] --> A1["ARITH 1: X_GE_Y<br/>S = (V_cand >= V_th) ? 1 : 0"]
    A0 -->|"STRSWITCH broadcast"| A1
    A0 -->|"STRSWITCH broadcast"| A2["ARITH 2: AFFINE<br/>V_next = sat(V_cand - 64*S)"]
    A1 -->|"STRSWITCH broadcast"| A2
    A1 --> S8["STRENG 8 (Spikes S)"]
    A2 --> S9["STRENG 9 (Membrane V_next)"]
```

---

## Silicon Benchmarks (NUCLEO-N657X0-Q, 4,096 INT8 Neurons)

All measurements are 64-run averages after 8 warmup iterations (CPU = 600 MHz, DWT `CYCCNT` with `__DSB()` + compiler memory barriers). Every row passed **0 / 4,096 byte mismatches**.

### 1. 2-Stage On-Chip Fused Pipeline: `S = (sat_i8((3*V + 4*I_syn) >> 2) >= V_th)`

| Implementation | NPU / AXISRAM Clock | Shared SRAM Attr | Cycles (@ 600 MHz) | Latency | vs Scalar | vs MVE |
|---|---|---|---:|---:|---:|---:|
| Cortex-M55 Scalar (`-O3`) | — | Cacheable | 72,256.8 | 120.43 µs | 1.00× | 0.18× |
| Cortex-M55 Helium MVE (`arm_mve.h`) | — | Cacheable | 13,327.4 | 22.21 µs | 5.42× | 1.00× |
| NPU Hand-Crafted (Standard `LL_*_Init`) | 300 / 400 MHz | Cacheable | 20,482.5 | 34.14 µs | 3.53× | 0.65× |
| NPU Hand-Crafted (Zero-Reconfig Fast) | 300 / 400 MHz | Cacheable | 13,485.2 | 22.48 µs | 5.36× | 0.99× |
| NPU Hand-Crafted (Fast + MPU NC) | 300 / 400 MHz | Non-Cacheable | 9,101.3 | 15.17 µs | 7.94× | 1.46× |
| **NPU Hand-Crafted (Fast + MPU NC + VOS1)** | **800 / 600 MHz** | **Non-Cacheable** | **3,628.0** | **6.05 µs** | **19.91×** | **3.67×** |

### 2. 3-Stage Full LIF Neuron (Leak + Integrate + Fire + Soft-Reset, Dual Output)

| Implementation | NPU / AXISRAM Clock | Shared SRAM Attr | Cycles (@ 600 MHz) | Latency | vs MVE |
|---|---|---|---:|---:|---:|
| Cortex-M55 Helium MVE | — | Cacheable | 15,569.2 | 25.95 µs | 1.00× |
| NPU 3-Stage DAG (Zero-Reconfig Fast) | 300 / 400 MHz | Cacheable | 19,066.0 | 31.78 µs | 0.82× |
| NPU 3-Stage DAG (Fast + MPU NC) | 300 / 400 MHz | Non-Cacheable | 13,602.6 | 22.67 µs | 1.14× |
| **NPU 3-Stage DAG (Fast + MPU NC + VOS1)** | **800 / 600 MHz** | **Non-Cacheable** | **5,297.0** | **8.83 µs** | **2.94×** |

### 3. Per-Phase Breakdown (2-Stage Fast Trigger @ 300 MHz, Cacheable)

| Phase | Cycles (@ 600 MHz) | Latency | Share |
|---|---:|---:|---:|
| D-cache Clean (`3 × 4 KB` inputs) | 3,137.0 | 5.23 µs | 23.3% |
| Register trigger (`6 × EN=1`) | 74.0 | **0.12 µs** | 0.5% |
| Pure NPU execution wait (@ 300 MHz) | 8,656.7 | 14.43 µs | 64.2% |
| Selective soft-clear (`6 × CLR=1`) | 370.0 | 0.62 µs | 2.7% |
| D-cache Invalidate (`1 × 4 KB` output) | 1,176.0 | 1.96 µs | 8.7% |

---

## Verified Hardware Findings

1. **Native comparison output encoding**: All 5 `ARITH` comparisons (`EQ`, `LT`, `LE`, `GT`, `GE`) operate on signed `int8_t` streams and emit `0x01` (true) / `0x00` (false) directly — natively matching binary spike tensors.
2. **`ARITH_NOT_X` and `CTRL.LOGICALOP`**: `LL_Arithacc_Init()` forces `ATON_ARITH_CTRL.LOGICALOP = 1` for `ARITH_NOT_X`, producing logical NOT (`!x`). Clearing `LOGICALOP = 0` immediately after init switches the same hardware unit to true bitwise NOT (`~x`). Both modes verified 0 / 4,096 mismatches.
3. **`STRSWITCH` fan-out with asymmetric path depth**: In the 3-stage LIF DAG, `ARITH#0` feeds both `ARITH#1` (depth +1) and `ARITH#2` directly. Internal stream flow control absorbs the 1-stage latency skew cleanly without inserting `RECBUF`.
4. **Preserve `CTRL` config on soft reset**: Standard `ATON_DISABLE_CLR` writes from reset defaults (`CTRL_DT`), wiping `STRENG` `DIR`/`SIZE0` bits. Snapshotting `CTRL & ~(EN | CLR)` before triggering preserves all configuration registers across invocations.

See [docs/architecture.md](docs/architecture.md) for detailed programming notes and [docs/recurrent-snn-report.md](docs/recurrent-snn-report.md) for the 4,096-neuron recurrent SNN dynamic routing study.

---

## Repository Layout

| Path | Description |
|---|---|
| `src/primitives/primitives.c` | Standalone bare-metal `ll_aton` test suite (19 bit-exact tests + 3-tier MPU/clock benchmarks, zero `network.c` dependency) |
| `src/recurrent_snn/loop_fast.c` | 4,096-neuron recurrent SNN with dynamic M55 Helium / Neural-ART routing and zero-reconfig fast trigger |
| `scripts/read_report.py` | Host script to read and decode `PrimReport` from SRAM via `stm32_programmer_cli` (`mode=HOTPLUG`) |
| `docs/architecture.md` | Bare-metal Neural-ART streaming programming notes (`ARITH`, `STRENG`, `STRSWITCH`, MPU, VOS1 clocks) |
| `docs/recurrent-snn-report.md` | Recurrent SNN optimization report (4.05× end-to-end speedup) |

---

## Build & Run (`primitives.c`)

This repository contains only original application code and documentation. Build it inside a standard STM32CubeMX FullSecure FSBL project for `NUCLEO-N657X0-Q` with:

- **STM32CubeN6** (tested on v1.4.1) with `stm32n6xx_hal_rif.c` enabled (`HAL_RIF_MODULE_ENABLED`)
- **ST Edge AI Core** (tested on v4.1.0) `ll_aton` sources: `ll_aton.c`, `ll_aton_runtime.c`, `ll_aton_util.c`, `mcu_cache.c`
- **Arm GNU Toolchain** (tested on 16.2) with `-mcpu=cortex-m55 -mfpu=fpv5-d16 -mfloat-abi=hard -mcmse -O3`

Compile `src/primitives/primitives.c` (calling `probe()` from `main()`), convert to a raw binary, download to `AXISRAM2` (`0x34180400`), and decode the live SRAM report:

```bash
arm-none-eabi-objcopy -O binary Template_FSBL.elf hw_primitives.bin
od -An -tx4 -N8 hw_primitives.bin
stm32_programmer_cli -c port=SWD -w hw_primitives.bin 0x34180400 -v -g 0x34180400
python3 scripts/read_report.py Template_FSBL.elf
```

## License

Original source code and documentation in this repository are released under the [MIT License](LICENSE). Third-party vendor headers and libraries (STM32CubeN6 HAL, ST Edge AI `ll_aton`) are not redistributed here and remain subject to their respective licenses.
