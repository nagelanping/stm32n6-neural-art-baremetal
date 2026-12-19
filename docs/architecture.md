# STM32N657 Neural-ART Bare-Metal Architecture Guide

[中文版](architecture_zh.md)

This document summarizes the hardware execution model, memory layout, and low-level control principles verified on **STM32N657 (`NUCLEO-N657X0-Q`)** when programming the Neural-ART NPU directly through `ll_aton` and memory-mapped registers without compiler-generated network wrappers. Detailed register field assignments are kept in the corresponding C sources under `src/`; the discussion below focuses on architectural mechanisms and empirical invariants.

---

## 1. Platform Initialization Invariants

Before any Neural-ART unit can read or write `AXISRAM3–6`, three platform subsystems must be brought up in order:

1. **SRAM Power and Clocking**: The upper AXI SRAM banks (`AXISRAM3–6`) power up in a shut-down state on STM32N6. Both the `RAMCFG` shutdown control bits and the corresponding `RCC` memory clocks must be enabled before any CPU or NPU access.
2. **NPU Clock and Reset**: The NPU peripheral clock must be enabled and followed by a clean force/release reset pulse to place all internal state machines and switch routes in a known idle state.
3. **RIFSC Security and Privilege Attributes**: On STM32N6, the NPU acts as an independent AXI bus master. Unless the Resource Isolation Framework grants Secure and Privileged master attributes to the NPU (and matching slave attributes to its register interface), streaming engines silently stall or produce zero-filled buffers without raising a hard fault.

---

## 2. Streaming Execution Model and `ARITH_ACC_V2`

Neural-ART is structured as a dataflow fabric rather than an instruction-driven vector processor. Ten streaming engines (`STRENG0–9`, split across two memory ports) fetch tensors from SRAM and push them through a 27-port routing switch (`STRSWITCH`) into compute units, then drain results back to SRAM.

- **Ordering of Activation**: Units should always be enabled from downstream to upstream—output streaming engines first, then downstream compute stages, upstream compute stages, and finally input streaming engines. Completion is determined by polling the running state of every active output streaming engine.
- **1D Contiguous Streams**: For elementwise operations over flat `int8_t` arrays, the streaming engines support a raw 1D mode that avoids constructing 4D tensor geometry while sustaining full bus width.
- **Unexposed Arithmetic Primitives**: Standard TFLite and ONNX frontends omit several native `ARITH_ACC_V2` operations. Direct configuration exposes signed INT8 comparisons (`EQ`, `LT`, `LE`, `GT`, `GE`), which emit `0x01` for true and `0x00` for false directly in the stream—matching binary spike tensors without conversion.
- **Logical vs. Bitwise Inversion**: The vendor initialization helper forces the `LOGICALOP` control bit high for `ARITH_NOT_X`, producing C-style logical negation (`!x`). Clearing that single control bit after initialization switches the same hardware unit to true bitwise inversion (`~x`).
- **Asymmetric Fan-Out Without `RECBUF`**: When an upstream arithmetic unit broadcasts its output to two downstream branches of unequal depth (such as `ARITH0` feeding both `ARITH1` and `ARITH2`, while `ARITH1` also feeds `ARITH2`), internal stream backpressure absorbs the single-stage skew cleanly without inserting a `RECBUF`.

---

## 3. `CONV_ACC_V2` Cascading, Tensor Packing, and In-Place Weight Updates

The four convolution accelerators (`CONVACC0–3`) can be programmed directly as a general-purpose INT8 matrix multiplier:

$$Y_{m,n} = \operatorname{sat}_{i8}\left(\left(\sum_{k=0}^{K-1} X_{m,k} W_{n,k}\right) \gg s\right)$$

### 3.1 K-Dimension Partial-Sum Cascade

Rather than splitting output channels across the four convolution units, a 64-channel inner product is partitioned along the input-channel dimension $K$ into four 16-channel slices. Four input streaming engines supply the activation slices to `CONVACC0` through `CONVACC3`, while a single streaming engine broadcasts the shared weight stream to all four units. `CONVACC0`, `CONVACC1`, and `CONVACC2` forward 24-bit raw partial sums through `STRSWITCH` directly to the next unit in the chain. The final unit (`CONVACC3`) performs the arithmetic right shift and INT8 saturation internally, eliminating any intermediate SRAM writeback and any separate requantization pass.

### 3.2 Analytical Packing Formulas

With 16-channel tiling ($K_b = \lceil K/16 \rceil$, $N_b = \lceil N/16 \rceil$) and flattened spatial rows $m \in [0, M)$:

- **Weight layout** (`[Nb][Kb][16 out][16 in]`):
  $$P_W(n, k) = 256\left(\lfloor n/16 \rfloor K_b + \lfloor k/16 \rfloor\right) + 16(n \bmod 16) + (k \bmod 16)$$
- **Activation and output M16 layout** (`[ceil(C/16)][M][16]`):
  $$P_A(m, c) = 16\left(\lfloor c/16 \rfloor M + m\right) + (c \bmod 16)$$

Non-aligned dimensions (such as `24×37×29`) are handled by zero-padding trailing channels during packing and discarding them on unpack. Cross-checking $P_W(n,k)$ against compiler-generated `AXISRAM5` weight images confirms a 0-byte difference across all 4,096 weights.

### 3.3 O(1) In-Place Dynamic Weight Updates

Because the hardware reads weights directly from addressable SRAM (`AXISRAM5`), the analytical index $P_W(n,k)$ allows the Cortex-M55 to modify individual synapses in-place between invocations in O(1) time. No full-matrix repacking and no NPU reconfiguration are required; subsequent fast triggers immediately reflect the updated weights.

---

## 4. Single-Epoch `CONV → ARITH` On-Chip Fusion

Because the final cascaded convolution unit (`CONVACC3`) can emit a quantized INT8 stream in M16 order, its output can be wired straight across `STRSWITCH` into the three-stage LIF arithmetic pipeline (`ARITH0 → ARITH1 / ARITH2`). Aligning the membrane potential (`V_prev`), per-neuron threshold (`V_th`), and output buffers (`S_next`, `V_next`) to the same M16 plane layout yields a 7-compute-unit, 9-streaming-engine graph that runs a complete 4,096-neuron recurrent SNN time step in a single hardware trigger.

Across multi-step closed-loop rollouts, ping-ponging between two state slots only requires updating the base address registers of the seven state-carrying streaming engines; weight and threshold addresses remain static and intermediate synaptic currents never touch SRAM.

---

## 5. Zero-Reconfiguration Fast Trigger

The standard `ll_aton` teardown routine asserts configuration clear (`CONFCLR`), wiping all unit configuration registers and forcing a full software re-initialization (~13–14 µs) on every invocation. In hardware, however, pipeline reset (`CLR`) is separate from configuration clear (`CONFCLR`).

To reuse a configured graph across repeated calls:

1. Perform full initialization once and snapshot each active unit's `CTRL` register with its `EN` and `CLR` bits masked off.
2. On each invocation, write the snapshot combined with `EN` in downstream-to-upstream order, wait for output completion, and write the snapshot combined with `CLR` to reset pipeline state while preserving all static configuration fields.

Generic clear macros that write from hardware reset defaults (`CTRL_DT`) must be avoided in this path because they silently overwrite streaming engine direction and transfer-size fields.

---

## 6. Autonomous Hardware Microcode (`EPOCHCTRL`)

For multi-step workloads where even sub-microsecond CPU intervention between steps is undesirable, the NPU includes an autonomous Epoch Controller (`EPOCHCTRL`) that fetches 32-bit microcode instructions from SRAM and drives all internal unit registers directly.

### 6.1 Microcode Structure and Empirical Corrections

A self-contained ping-pong loop requires only three instruction types: `Write` (updating streaming engine base addresses and toggling unit `EN`/`CLR` snapshots), `Poll` (waiting for output streaming engines to clear `RUNNING`), and `Stop` (terminating the sequence). Cross-checking hand-encoded microcode against ST's `ecasm` assembler and real silicon execution revealed two practical constraints:

1. **Register-Page Unit Indexing**: The 6-bit unit field in microcode instructions encodes the 4 KiB register page index relative to the NPU base address (`STRENG0–9` map to pages 5–14, `CONVACC0–3` to 15–18, `ARITH0–2` to 23–25, and `EPOCHCTRL0` to 30), rather than the software enumeration indices used in C headers.
2. **`Poll` Timing Field Behavior**: The 32-bit timing parameter of the `Poll` instruction directly influences polling latency rather than acting solely as a maximum timeout ceiling. Setting an excessively large value measurably inflates execution time; using ST's reference value (`100`) keeps per-step transition latency minimal.

### 6.2 CPU Offload and True Concurrency

Once the initial topology is configured and the 8-byte-aligned microcode blob is placed in non-cacheable SRAM, the Cortex-M55 starts an entire 16-step rollout with a single register write (10 CPU cycles, 16.7 ns). No CPU participation is required until the final `Stop` instruction completes.

---

## 7. Memory Partitioning and VOS1 Clock Domain Tuning

Two system-level adjustments account for a large share of the observed speedup and concurrency isolation:

- **MPU Non-Cacheable Shared SRAM**: Configuring the NPU working region (`AXISRAM3–5`) as `Normal Non-Cacheable` via the ARMv8.1-M MPU eliminates software D-cache clean and invalidate calls on every step without sacrificing determinism.
- **Physical Bank Isolation for Concurrency**: Keeping CPU code, stack, and concurrent Helium MVE buffers in cacheable `AXISRAM2` while placing NPU tensors and microcode in `AXISRAM3–5` avoids AXI bus contention. Concurrent execution of 16 autonomous NPU SNN steps alongside a 155,648-MAC Helium MVE kernel exhibits 99.91% temporal overlap (+0.08% relative to the theoretical maximum of the two standalone runtimes).
- **VOS1 Clock Scaling**: Default CubeMX templates clock the NPU at 300 MHz and `AXISRAM3–6` at 400 MHz. Within the VOS1 (0.8 V) datasheet envelope (CPU ≤ 600 MHz, AXI ≤ 400 MHz, NPU ≤ 800 MHz, `AXISRAM3–6` ≤ 600 MHz), raising the NPU to 800 MHz and `AXISRAM3–6` to 600 MHz more than halves hardware execution time with no voltage domain changes.
