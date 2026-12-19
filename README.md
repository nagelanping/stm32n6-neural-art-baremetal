# STM32N6 Neural-ART Bare-Metal Architecture Study

[中文版](README_zh.md)

This repository documents a bare-metal investigation of the **STM32N657 Neural-ART NPU** on a `NUCLEO-N657X0-Q` board (Cortex-M55 with Helium MVE and Neural-ART NPU, operating exclusively from internal SRAM). Rather than relying on compiler-generated network wrappers (`network.c`) or precompiled microcode blobs (`network_ecblobs.h`), the experiments drive the NPU's streaming engines, arithmetic units, convolution arrays, routing switch, and hardware epoch controller directly through `ll_aton` and memory-mapped registers.

Every latency figure in this repository is measured on physical STM32N657 silicon using the Cortex-M55 DWT cycle counter at 600 MHz (64-run averages after 8 warmup iterations, guarded by hardware and compiler memory barriers). Every hardware output is verified byte-for-byte against software reference implementations on both the MCU and the host, with zero byte mismatches across all reported configurations.

---

## Scope of Work

The experiments progress from individual elementwise units to full autonomous multi-step execution:

1. **Bare-metal `ARITH_ACC_V2` primitives and on-chip LIF pipelines**: Direct configuration of the arithmetic units unlocks signed INT8 comparison and bitwise logic operators that are not exposed through standard TFLite or ONNX frontends. Chaining three arithmetic units through the internal routing switch (`STRSWITCH`) executes leaky integration, threshold firing, and soft reset in a single invocation with no intermediate SRAM traffic.
2. **Zero-reconfiguration triggering, MPU tuning, and VOS1 clock scaling**: Separating pipeline state clearing from configuration clearing reduces per-invocation launch overhead to sub-microsecond levels. Marking shared SRAM non-cacheable via the Cortex-M55 MPU removes cache maintenance from the critical path, and raising the NPU and AXISRAM3–6 clocks within VOS1 datasheet limits (800 MHz / 600 MHz) exposes the true hardware throughput.
3. **Bare-metal `CONV_ACC_V2` INT8 GEMM and in-place weight updates**: Cascading all four convolution accelerators along the input-channel dimension turns the NPU into a programmable INT8 matrix multiplier with zero compiler-generated code. Deriving the exact physical weight and activation packing formulas enables O(1) in-place modification of individual weights in SRAM between invocations, supporting online synaptic plasticity without repacking or reconfiguring the NPU.
4. **Single-epoch fused recurrent SNN (`4×CONVACC → 3×ARITH`)**: Feeding the output stream of the four-stage convolution cascade directly into the three-stage LIF pipeline executes an entire 4,096-neuron recurrent SNN time step—synaptic matrix multiplication, membrane decay, per-neuron threshold comparison, and soft reset—within one hardware trigger and without writing synaptic currents to SRAM.
5. **Hand-crafted `EPOCHCTRL` microcode and Cortex-M55 concurrency**: Encoding a 5,388-byte microcode sequence (657 instructions, cross-checked round-trip with ST's `ecasm`) allows the on-chip Epoch Controller to run 16 ping-pong recurrent SNN steps autonomously after a single 16.7 ns CPU launch. Partitioning NPU data into `AXISRAM3–5` and CPU workloads into `AXISRAM2` yields 99.91% temporal concurrency overlap between Cortex-M55 Helium MVE and Neural-ART.

---

## Single-Epoch Fused Recurrent SNN Topology

In the fused architecture, nine streaming engines supply four cascaded convolution units and three arithmetic units in one continuous on-chip dataflow. Internal stream backpressure absorbs the asymmetric path depth between the threshold branch and the soft-reset branch without requiring a `RECBUF`:

```mermaid
flowchart LR
    S_in["STRENG 4–7 (Spikes S_prev)"] --> CA["CONVACC 0→1→2→3<br/>K-dim 24-bit partial-sum cascade"]
    W_in["STRENG 2 (Packed Weights W)"] --> CA
    CA -->|"I_syn (on-chip stream)"| A0["ARITH 0: Leak & Integrate<br/>V_cand = sat((3V + 4I_syn) >> 2)"]
    V_in["STRENG 0 (Membrane V_prev)"] --> A0
    T_in["STRENG 1 (Threshold V_th)"] --> A1["ARITH 1: Threshold Compare<br/>S_next = (V_cand >= V_th) ? 1 : 0"]
    A0 -->|"STRSWITCH fan-out"| A1
    A0 -->|"STRSWITCH fan-out"| A2["ARITH 2: Soft Reset<br/>V_next = sat(V_cand - 64*S_next)"]
    A1 -->|"STRSWITCH fan-out"| A2
    A1 --> S_out["STRENG 8 (Spikes S_next)"]
    A2 --> V_out["STRENG 9 (Membrane V_next)"]
```

---

## Silicon Benchmarks (`NUCLEO-N657X0-Q`, CPU 600 MHz)

Unless otherwise noted, VOS1 benchmarks run at **CPU 600 MHz / NPU 800 MHz / AXISRAM3–6 600 MHz** with shared NPU buffers in MPU `Normal Non-Cacheable` SRAM.

### 1. Elementwise On-Chip LIF Primitives (4,096 INT8 Neurons)

| Workload | Implementation | NPU / AXISRAM Clock | Cycles (@ 600 MHz) | Latency | vs MVE |
|---|---|---|---:|---:|---:|
| 2-Stage Fused (`Leak + Fire`) | Cortex-M55 Scalar (`-O3`) | — | 72,256.8 | 120.43 µs | 0.18× |
| 2-Stage Fused (`Leak + Fire`) | Cortex-M55 Helium MVE | — | 13,327.4 | 22.21 µs | 1.00× |
| 2-Stage Fused (`Leak + Fire`) | NPU Fast Trigger + MPU NC | 300 / 400 MHz | 9,101.3 | 15.17 µs | 1.46× |
| 2-Stage Fused (`Leak + Fire`) | **NPU Fast Trigger + MPU NC (VOS1)** | **800 / 600 MHz** | **3,628.0** | **6.05 µs** | **3.67×** |
| 3-Stage Full LIF (Dual Output) | Cortex-M55 Helium MVE | — | 15,569.2 | 25.95 µs | 1.00× |
| 3-Stage Full LIF (Dual Output) | **NPU 3-Stage DAG (VOS1)** | **800 / 600 MHz** | **5,297.0** | **8.83 µs** | **2.94×** |

### 2. Bare-Metal `CONV_ACC_V2` INT8 GEMM (4-Way Cascade, VOS1 800 / 600 MHz)

| Dimensions (`M×K×N`) | M55 Scalar | Helium MVE | NPU Standard Init | NPU Fast Trigger | Sustained Throughput |
|---|---:|---:|---:|---:|---:|
| `24×37×29` (non-aligned) | 320.55 µs | 78.81 µs | 14.91 µs | **2.86 µs** | 18.02 GOPS |
| `64×64×64` | 3,175.45 µs | 506.40 µs | 21.85 µs | **7.22 µs** | 72.63 GOPS |
| `256×64×64` | — | — | 36.13 µs | **22.76 µs** | 92.16 GOPS |
| `512×64×64` | — | — | 56.90 µs | **43.52 µs** | 96.39 GOPS |
| `1024×64×64` | — | — | 98.49 µs | **85.16 µs** | **98.51 GOPS** |

In a 16-step online learning closed loop on `64×64×64` GEMM, updating 64 packed synapses in-place per step via the analytical weight index takes **20.66 µs** on CPU alongside **7.23 µs** for the NPU GEMM (**27.84 µs/step** end-to-end, 0 mismatches across 1,024 synaptic updates).

### 3. 4,096-Neuron Recurrent SNN Progression (Full Synaptic + LIF Step)

| Stage / Architecture | NPU / AXISRAM Clock | Avg Latency / Step | Notes |
|---|---|---:|---|
| Compiler baseline (`network.c` + scalar update) | 300 / 400 MHz | 197.76 µs | Heterogeneous dynamic routing baseline |
| Fast trigger + M55 Helium MVE routing | 300 / 400 MHz | 48.83 µs | 4.05× over baseline, 128-step signature `0xe590295f` |
| Cortex-M55 Helium MVE (full GEMM + LIF) | — | 173.03 µs | Pure CPU reference for dense 64×64×64 step |
| **Bare-metal `4×CONVACC → 3×ARITH` (CPU ping-pong)** | **800 / 600 MHz** | **10.47 µs** | 16-step closed loop (167.57 µs), 0 B `network.c` |
| **Bare-metal `EPOCHCTRL` autonomous microcode (16 steps)** | **800 / 600 MHz** | **9.95 µs** | 159.20 µs total, 16.7 ns CPU launch, 0% CPU wait |

### 4. Cortex-M55 Helium MVE + Autonomous `EPOCHCTRL` Concurrency

While the Epoch Controller autonomously executes all 16 recurrent SNN steps in `AXISRAM3–5`, Cortex-M55 runs a verified Helium MVE INT8 dot-product kernel in `AXISRAM2`:

| NPU / AXISRAM Clock | NPU Standalone ($T_{\text{npu}}$) | CPU Standalone ($T_{\text{cpu}}$) | Concurrent Total ($T_{\text{both}}$) | Overlap Efficiency |
|---|---:|---:|---:|---:|
| 300 / 400 MHz | 420.58 µs | 440.98 µs (376,832 MACs) | **441.34 µs** | **99.914%** |
| 800 / 600 MHz | 159.20 µs | 173.91 µs (155,648 MACs) | **174.05 µs** | **99.912%** |

---

## Key Hardware Findings

1. **Physical tensor and weight layout**: The 4-way `CONV_ACC_V2` cascade consumes weights tiled in 16×16 channel blocks (`[N/16][K/16][16 out][16 in]`) and activations in 16-channel planes (`[C/16][M][16]`). This mapping matches compiler-generated weight binaries byte-for-byte and allows direct O(1) in-place synaptic updates in SRAM.
2. **Direct INT8 output and `CONV → ARITH` fusion**: Although compiler flows typically emit INT16 from the convolution array and perform requantization in a separate arithmetic stage, the final `CONV_ACC_V2` unit can shift, saturate, and stream INT8 directly into `ARITH_ACC_V2` across `STRSWITCH` without intermediate SRAM storage or `RECBUF`.
3. **Native comparison and logical/bitwise inversion**: All five `ARITH` comparisons emit `0x01`/`0x00` on signed INT8 streams, aligning directly with binary spikes. Clearing the `LOGICALOP` bit after `ARITH_NOT_X` initialization switches the unit from logical negation (`!x`) to bitwise inversion (`~x`).
4. **Epoch Controller addressing and polling semantics**: Microcode unit indices correspond to 4 KiB register pages relative to the NPU base address rather than software enum values. In addition, the 32-bit timing field of the `Poll` instruction directly governs polling delay rather than acting purely as an upper timeout bound; matching ST's reference value (`100`) avoids unnecessary wait inflation.

Detailed architectural explanations are documented in [docs/architecture.md](docs/architecture.md), and the heterogeneous sparsity-aware routing study is documented in [docs/recurrent-snn-report.md](docs/recurrent-snn-report.md).

---

## Repository Layout

| Path | Description |
|---|---|
| [src/primitives/primitives.c](src/primitives/primitives.c) | Bare-metal `ARITH_ACC_V2` test suite (19 bit-exact tests, 2/3-stage LIF fusion, MPU and VOS1 clock benchmarks) |
| [src/conv_gemm/conv_baremetal.c](src/conv_gemm/conv_baremetal.c) | Bare-metal 4-way cascaded `CONV_ACC_V2` INT8 GEMM, analytical packing/unpacking, and dual-clock benchmarks |
| [src/conv_fused/conv_fused.c](src/conv_fused/conv_fused.c) | Large-`M` GEMM scaling, O(1) in-place weight-update closed loop, and single-epoch `4×CONVACC → 3×ARITH` fused SNN |
| [src/ec_autonomous/ec_autonomous.c](src/ec_autonomous/ec_autonomous.c) | Hand-crafted `EPOCHCTRL` microcode generator, 16-step autonomous SNN execution, and M55 Helium concurrency test |
| [src/recurrent_snn/loop_fast.c](src/recurrent_snn/loop_fast.c) | 4,096-neuron recurrent SNN with dynamic M55 Helium / Neural-ART routing and zero-reconfig fast trigger |
| [scripts/](scripts/) | Host Python scripts (`read_report.py`, `read_conv_gemm.py`, `read_conv_fused.py`, `read_ec_autonomous.py`) for SWD HOTPLUG readout and independent host verification |
| [docs/architecture.md](docs/architecture.md) | Complete bare-metal Neural-ART architecture and programming guide ([中文版](docs/architecture_zh.md)) |
| [docs/recurrent-snn-report.md](docs/recurrent-snn-report.md) | Heterogeneous recurrent SNN optimization report ([中文版](docs/recurrent-snn-report_zh.md)) |

---

## Build & Reproduction

This repository contains only original application source code, verification scripts, and documentation. Each experiment in `src/` compiles into a standard STM32CubeMX FullSecure FSBL project for `NUCLEO-N657X0-Q` with:

- **STM32CubeN6** (tested on v1.4.1) with RIF HAL enabled (`HAL_RIF_MODULE_ENABLED`)
- **ST Edge AI Core** (tested on v4.1.0) low-level runtime files (`ll_aton.c`, `ll_aton_runtime.c`, `ll_aton_util.c`, `mcu_cache.c`)
- **Arm GNU Toolchain** (tested on 16.2) targeting Cortex-M55 (`-mcpu=cortex-m55 -mfpu=fpv5-d16 -mfloat-abi=hard -mcmse -O3`)

Select one experiment source file (invoking `probe()` from `main()`), convert the resulting ELF to a raw binary, download it directly to internal `AXISRAM2` (`0x34180400`), and verify the live SRAM state with the corresponding script in `scripts/`:

```bash
arm-none-eabi-objcopy -O binary Template_FSBL.elf image.bin
od -An -tx4 -N8 image.bin
stm32_programmer_cli -c port=SWD -w image.bin 0x34180400 -v -g 0x34180400
python3 scripts/read_ec_autonomous.py --elf Template_FSBL.elf
```

## License

Original source code and documentation in this repository are released under the [MIT License](LICENSE). Third-party vendor headers and libraries (STM32CubeN6 HAL, ST Edge AI `ll_aton`) are not redistributed here and remain subject to their respective licenses.
