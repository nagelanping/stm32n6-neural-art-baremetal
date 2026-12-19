# STM32N657 Recurrent SNN Optimization: Zero-Reconfig Fast Trigger & Helium MVE

[中文版](recurrent-snn-report_zh.md)

On the same 4,096-neuron recurrent SNN running at **600 MHz Cortex-M55 / 300 MHz Neural-ART NPU**, two low-level optimizations cut the 128-step mixed-load latency from **197.76 µs/step** down to **48.83 µs/step (4.05× speedup, -75.3% latency)**:

1. **Zero-Reconfiguration Fast Trigger (`npu_fast`)**: Leveraging the hardware separation between `CLR` (pipeline state clear) and `CONFCLR` (configuration clear) in `CTRL` registers cuts NPU synapse latency from **46.0 µs** to **24.9 µs (-45.8%)**, shrinking trigger overhead from `14.18 µs` to **0.32 µs (44×)**.
2. **Full Helium MVE State Update (`advance_mve`)**: Exploiting overflow-free `int8_t` arithmetic and a 4-Q-register sliding window for in-place spike/membrane updates reduces state-update latency from **159.70 µs** to **18.42 µs (8.67×)** at low firing rates.

All paths match bit-for-bit across 9 firing-rate levels (648 steps, 2,654,208 synaptic bytes), and all 6 policies produce the identical 128-step final state signature `0xe590295f`.

## 1. Per-Phase Breakdown of Standard vs Fast NPU Invocation

Test setup: `NUCLEO-N657X0-Q`, I-cache and D-cache enabled, internal SRAM only, ST Edge AI Core 4.1, STM32CubeN6 1.4.1, Arm GNU 16.2, [loop_fast.c](../src/recurrent_snn/loop_fast.c) compiled with `-O3`.

Default template clocks: `IC1` (Cortex-M55) = **600 MHz**, `IC2` (AXI) = **400 MHz**, `IC6` (NPU) = **300 MHz**, `IC11` (AXISRAM3–6) = **400 MHz**.

Single `pure_hw` epoch (1×1 Conv, 64×64) stage breakdown (64-step average via DWT):

| Phase | Standard `LL_ATON` (µs) | Zero-Reconfig `npu_fast` (µs) | Delta |
|---|---:|---:|---|
| `CleanDCache` (4 KiB input) | 1.97 | 1.76 | ~same |
| Unit/switch setup & launch (`Start_EpochBlock` vs 11 × `EN=1`) | **14.18** | **0.32** | **-97.7% (44×)** |
| Pure hardware wait (`STRENG 9` `RUNNING` poll) | 17.74 | 18.07 | 4,096 cycles @ 300 MHz + bus |
| Teardown (`End_EpochBlock` w/ `CONFCLR` vs soft `CLR`) | **4.01** | **1.31** | **-67.3% (3.1×)** |
| `InvalidateDCache` (4 KiB output) | 1.74 | 1.97 | ~same |
| **Sum** | **39.63** | **23.43** | **-40.9%** |

> Note: The table above isolates stages inside Epoch 2; full-step `npu_std` (~46.0 µs) and `npu_fast` (~24.9 µs) measurements also include outer runtime dispatch and loop wrapper overhead.

## 2. Silicon Benchmarks

### Firing-Rate Sweep (9 Levels, 64-Step Average, µs)

| Firing Rate | M55 Sparse µs | `npu_std` µs | `npu_fast` µs | Scalar Update µs | MVE Update µs | Update Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00% | 2.16 | 44.05 | 24.92 | 159.70 | 18.42 | 8.67× |
| 0.39% | 4.29 | 45.72 | 24.97 | 160.44 | 18.86 | 8.51× |
| 1.56% | 9.12 | 45.85 | 24.99 | 161.20 | 20.27 | 7.95× |
| 3.01% | 14.23 | 45.96 | 25.00 | 162.15 | 21.22 | 7.64× |
| 5.77% | 22.96 | 45.99 | 24.98 | 163.91 | 23.52 | 6.97× |
| 10.95% | 38.63 | 46.02 | 24.97 | 167.10 | 26.73 | 6.25× |
| 20.95% | 68.53 | 46.02 | 24.87 | 173.24 | 34.08 | 5.08× |
| 39.85% | 125.35 | 46.01 | 24.83 | 184.84 | 46.49 | 3.98× |
| 76.32% | 233.63 | 46.07 | 24.89 | 207.96 | 74.29 | 2.80× |

`npu_fast` shifts the M55-vs-NPU crossover point from **~470 spikes (11.47%)** down to **280 spikes (6.84%)**.

### 128-Step Mixed-Load Replay (Seed 658)

| Policy | M55 Steps | NPU Steps | Total Cycles | Avg µs/step | vs Baseline Hybrid | Signature |
|---|---:|---:|---:|---:|---:|---|
| Baseline: Fixed M55 + Scalar | 128 | 0 | 17,437,197 | 227.05 | +14.8% | `0xe590295f` |
| Baseline: Fixed `npu_std` + Scalar | 0 | 128 | 16,612,102 | 216.30 | +9.4% | `0xe590295f` |
| Baseline: Hybrid (thresh 470) + Scalar | 65 | 63 | 15,188,010 | 197.76 | 1.00× | `0xe590295f` |
| Opt: Fixed M55 + MVE | 128 | 0 | 7,044,776 | 91.73 | 2.16× | `0xe590295f` |
| Opt: Fixed `npu_fast` + MVE | 0 | 128 | 4,247,047 | 55.30 | 3.58× | `0xe590295f` |
| **Opt: Hybrid (thresh 280) + MVE** | **49** | **79** | **3,750,381** | **48.83** | **4.05×** | **`0xe590295f`** |

## 3. Subsequent Evolution: Full-Hardware Fusion and Autonomous Microcode

The study above retained compiler-generated `network.c` convolution calls while delegating sparse updates and LIF dynamics to Cortex-M55 (48.83 µs/step at 300 MHz NPU). Removing compiler-generated code altogether, cascading `CONV_ACC_V2` in bare metal, and scaling clocks to VOS1 (800 / 600 MHz) advances the same 4,096-neuron recurrent SNN to full on-chip execution:

- **Single-epoch `4×CONVACC → 3×ARITH` fusion** ([src/conv_fused/conv_fused.c](../src/conv_fused/conv_fused.c)): Zero intermediate synaptic-current SRAM writeback, averaging **10.47 µs/step** across a 16-step ping-pong closed loop.
- **Hand-crafted `EPOCHCTRL` autonomous microcode** ([src/ec_autonomous/ec_autonomous.c](../src/ec_autonomous/ec_autonomous.c)): A single 16.7 ns CPU launch triggers all 16 steps autonomously at **9.95 µs/step**, freeing Cortex-M55 for concurrent Helium MVE execution with **99.91%** temporal overlap.
