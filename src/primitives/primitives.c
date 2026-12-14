/*
 * Hand-crafted Neural-ART NPU primitives via ll_aton C API
 * (Zero dependency on ST Edge AI generated network.c)
 *
 * Experiments on NUCLEO-N657X0-Q (4096-element INT8 tensors in AXISRAM4):
 *   1. ARITH_X_GE_Y (compiler-unsupported comparison primitive) + raw output probe
 *   2. Full comparison suite: EQ, LT, LE, GT, GE
 *   3. Bitwise logic suite: AND, OR, XOR, NOT
 *   4. ARITH_AFFINE: LIF membrane decay + synaptic integration
 *   5. STRSWITCH 2-stage on-chip fused pipeline:
 *        ARITH#0 (AFFINE: 0.75*V + I_syn) -> ARITH#1 (GE: >= V_th)
 *      with zero intermediate SRAM writeback
 *   6. DWT cycle benchmark (64-run avg @ 600 MHz):
 *        M55 scalar vs M55 Helium MVE vs NPU std-init vs NPU fast-trigger
 */

#include "main.h"
#include "ll_aton.h"
#include "ll_aton_runtime.h"
#include "ATON.h"
#include <arm_mve.h>
#include <stdint.h>
#include <string.h>

enum {
  N = 4096,
  WARMUP = 8,
  RUNS = 64,
};

/* AXISRAM4 scratch tensors (32-byte aligned, NPU high-bandwidth SRAM) */
static int8_t *const buf_x   = (int8_t *)0x34270000UL;
static int8_t *const buf_y   = (int8_t *)0x34271000UL;
static int8_t *const buf_z   = (int8_t *)0x34272000UL;
static int8_t *const buf_out = (int8_t *)0x34273000UL;
static int8_t *const buf_vout = (int8_t *)0x34274000UL;

/* M55 reference buffers in AXISRAM2 */
static int8_t ref_out[N]  __attribute__((aligned(32)));
static int8_t ref_vout[N] __attribute__((aligned(32)));
static int8_t mve_out[N]  __attribute__((aligned(32)));
static int8_t mve_vout[N] __attribute__((aligned(32)));

typedef struct {
  uint32_t stage;
  uint32_t hz;
  uint32_t error;

  /* Raw output inspection for ARITH_X_GE_Y:
   * ge_true_val:  raw byte output when X >= Y
   * ge_false_val: raw byte output when X <  Y
   * eq_true_val:  raw byte output when X == Y
   */
  uint32_t ge_true_val;
  uint32_t ge_false_val;
  uint32_t eq_true_val;
  uint32_t not_sample_in;
  uint32_t not_sample_out;

  /* Bit-exact mismatch counts (0 == PASS) */
  uint32_t err_ge;
  uint32_t err_eq;
  uint32_t err_lt;
  uint32_t err_le;
  uint32_t err_gt;
  uint32_t err_and;
  uint32_t err_or;
  uint32_t err_xor;
  uint32_t err_not_logical;
  uint32_t err_not_bitwise;
  uint32_t err_affine;
  uint32_t err_fused_std;
  uint32_t err_fused_fast;
  uint32_t err_mve;

  /* 3-stage full LIF neuron (AFFINE -> GE -> soft-reset AFFINE, dual output) */
  uint32_t lif3_ok;          /* 1 if completed without timeout */
  uint32_t err_lif3_spike;
  uint32_t err_lif3_vnext;
  uint32_t cyc_lif3_fast;
  uint32_t cyc_lif3_mve;

  /* Stage 8: MPU Normal Non-Cacheable AXISRAM4 @ NPU 300 MHz / AXISRAM 400 MHz */
  uint32_t err_nc_fused;
  uint32_t err_nc_lif3_spike;
  uint32_t err_nc_lif3_vnext;
  uint32_t cyc_nc_fused_300;
  uint32_t cyc_nc_lif3_300;

  /* Stage 9: MPU Non-Cacheable + VOS1 Boost (NPU 800 MHz / AXISRAM 600 MHz) */
  uint32_t clk_boost_ok;
  uint32_t err_boost_fused;
  uint32_t err_boost_lif3_spike;
  uint32_t err_boost_lif3_vnext;
  uint32_t cyc_nc_fused_800;
  uint32_t cyc_nc_lif3_800;

  /* First 16 bytes of fused pipeline output & reference for spot-check */
  uint8_t fused_sample[16];
  uint8_t ref_sample[16];

  /* Benchmark totals over RUNS iterations (CPU cycles @ 600 MHz) */
  uint32_t cyc_scalar;
  uint32_t cyc_mve;
  uint32_t cyc_npu_std;
  uint32_t cyc_npu_fast;

  /* Fast-trigger breakdown over RUNS iterations */
  uint32_t fast_clean;
  uint32_t fast_trig;
  uint32_t fast_wait;
  uint32_t fast_clr;
  uint32_t fast_inval;
} PrimReport;

volatile PrimReport report;

static inline uint32_t cycles(void)
{
  __asm volatile("" ::: "memory");
  __DSB();
  uint32_t c = DWT->CYCCNT;
  __asm volatile("" ::: "memory");
  return c;
}

/* Bounded wait on STRENG mask; returns 1 on completion, 0 on timeout */
static int wait_streng_timeout(uint32_t mask, uint32_t max_cycles)
{
  uint32_t t0 = cycles();
  for (;;) {
    uint32_t running = 0;
    for (int i = 0; i < ATON_STRENG_NUM; ++i) {
      if (mask & (1U << i))
        running |= (ATON_STRENG_CTRL_GET(i) & (1U << ATON_STRENG_CTRL_RUNNING_LSB));
    }
    if (!running) return 1;
    if ((cycles() - t0) > max_cycles) return 0;
  }
}

static inline int8_t sat_i8(int32_t v)
{
  if (v > 127) return 127;
  if (v < -128) return -128;
  return (int8_t)v;
}

/* Standard 1D raw STRENG configuration for N-byte INT8 stream */
static void config_streng_raw(int id, int dir, void *addr, uint32_t len)
{
  LL_Streng_TensorInitTypeDef cfg = {
    .dir = (unsigned)dir,
    .raw = 1,
    .noblk = 0,
    .align_right = 0,
    .nbits_unsigned = 0,
    .addr_base = { (unsigned char *)addr },
    .offset_start = 0,
    .offset_end = len,
    .offset_limit = len + 64,
    .frame_count = 0,
    .fwidth = 0,
    .fheight = 0,
    .batch_depth = 0,
    .batch_offset = 0,
    .frame_offset = len,
    .line_offset = 0,
    .loop_offset = 0,
    .frame_loop_cnt = 0,
    .frame_tot_cnt = 1,
    .nbits_in = 8,
    .nbits_out = 8,
  };
  LL_Streng_TensorInit(id, &cfg, 1);
}

/* ============================================================================
 * Run a single ARITH operation (unary or binary) on buf_x [, buf_y] -> buf_out
 * ============================================================================ */
static void run_arith_single(const LL_Arithacc_InitTypeDef *acfg)
{
  SCB_CleanDCache_by_Addr((uint32_t *)buf_x, N);
  if (acfg->dualinput) {
    SCB_CleanDCache_by_Addr((uint32_t *)buf_y, N);
  }
  SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);

  LL_Arithacc_Init(0, acfg);
  config_streng_raw(0, 0, buf_x, N);
  if (acfg->dualinput) {
    config_streng_raw(1, 0, buf_y, N);
  }
  config_streng_raw(8, 1, buf_out, N);

  if (acfg->dualinput) {
    static const LL_Switch_InitTypeDef sw[] = {
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 0, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 1),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 1, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, STRENG, 8, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 0, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
    };
    static const LL_ATON_EnableUnits_InitTypeDef en[] = {
      { {STRENG, 8} }, { {ARITH, 0} }, { {STRENG, 0} }, { {STRENG, 1} },
    };
    LL_Switch_Init(sw, 3);
    LL_ATON_EnableUnits_Init(en, 4);
    LL_Streng_Wait(1U << 8);
    LL_Switch_Deinit(sw, 3);
    LL_ATON_DisableUnits_Init(en, 4);
  } else {
    static const LL_Switch_InitTypeDef sw[] = {
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 0, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, STRENG, 8, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 0, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
    };
    static const LL_ATON_EnableUnits_InitTypeDef en[] = {
      { {STRENG, 8} }, { {ARITH, 0} }, { {STRENG, 0} },
    };
    LL_Switch_Init(sw, 2);
    LL_ATON_EnableUnits_Init(en, 3);
    LL_Streng_Wait(1U << 8);
    LL_Switch_Deinit(sw, 2);
    LL_ATON_DisableUnits_Init(en, 3);
  }

  SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);
}

static LL_Arithacc_InitTypeDef make_simple_arith(LL_Arithacc_Op op, int dual)
{
  LL_Arithacc_InitTypeDef c = {
    .rounding_x = 0, .saturation_x = 0, .round_mode_x = 0,
    .inbytes_x = 0, .outbytes_x = 1, .shift_x = 0,
    .rounding_y = 0, .saturation_y = 0, .round_mode_y = 0,
    .inbytes_y = 0, .outbytes_y = 1, .shift_y = 0,
    .combinebc = 0, .clipout = 0,
    .rounding_o = 0, .saturation_o = 0, .round_mode_o = 0, .relu_mode_o = 0,
    .outbytes_o = 1, .shift_o = 0,
    .scalar = 1, .dualinput = (unsigned)dual,
    .operation = op, .bcast = ARITH_BCAST_NONE,
    .Ax_shift = 0, .By_shift = 0, .C_shift = 0,
    .fWidth = 64, .fHeight = 64, .fChannels = 1, .batchDepth = 1,
    .clipmin = 0, .clipmax = 0,
    .A_scalar = 1, .B_scalar = 1, .C_scalar = 0,
    .A_vector = {0}, .B_vector = {0}, .C_vector = {0},
    .vec_precision = {8, 8, 8},
  };
  return c;
}

static LL_Arithacc_InitTypeDef make_lif_affine(void)
{
  /* V_next = sat_i8((24576 * V + 32768 * I_syn) >> 15) = sat_i8(floor(0.75*V + I_syn))
   * Using rounding_o = 0 (truncation towards -inf) for exact deterministic match with MVE/scalar.
   */
  LL_Arithacc_InitTypeDef c = {
    .rounding_x = 0, .saturation_x = 0, .round_mode_x = 0,
    .inbytes_x = 0, .outbytes_x = 1, .shift_x = 0,
    .rounding_y = 0, .saturation_y = 0, .round_mode_y = 0,
    .inbytes_y = 0, .outbytes_y = 1, .shift_y = 0,
    .combinebc = 0, .clipout = 0,
    .rounding_o = 0, .saturation_o = 1, .round_mode_o = 0, .relu_mode_o = 0,
    .outbytes_o = 1, .shift_o = 15,
    .scalar = 1, .dualinput = 1,
    .operation = ARITH_AFFINE, .bcast = ARITH_BCAST_NONE,
    .Ax_shift = 0, .By_shift = 0, .C_shift = 0,
    .fWidth = 64, .fHeight = 64, .fChannels = 1, .batchDepth = 1,
    .clipmin = 0, .clipmax = 0,
    .A_scalar = 24576, /* 0.75 * 32768 */
    .B_scalar = 32767, /* ~1.0 * 32768; note: int16 max is 32767! Use shift_o=14 instead! */
    .C_scalar = 0,
    .A_vector = {0}, .B_vector = {0}, .C_vector = {0},
    .vec_precision = {8, 8, 8},
  };
  /* Clean power-of-2 scaling fitting in int16:
   * A = 12288 (0.75 * 16384), B = 16384 (1.0 * 16384), shift_o = 14
   * => (12288 * x + 16384 * y) >> 14 = (3 * x + 4 * y) >> 2 (exact!)
   */
  c.A_scalar = 12288;
  c.B_scalar = 16384;
  c.shift_o  = 14;
  return c;
}

/* ============================================================================
 * 2-stage on-chip fused pipeline:
 *   STRENG 0 (V)      -> ARITH 0 port 0 \
 *                                        -> ARITH 0 (AFFINE) -> ARITH 1 port 0 \
 *   STRENG 1 (I_syn)  -> ARITH 0 port 1 /                                       -> ARITH 1 (GE) -> STRENG 8 (S)
 *   STRENG 2 (V_th)   ---------------------------------------> ARITH 1 port 1 /
 * Zero intermediate SRAM writeback!
 * ============================================================================ */
static const LL_Switch_InitTypeDef fused_sw[] = {
  { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 0),
    LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 0, 0),
    LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
  { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 1),
    LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 1, 0),
    LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
  { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 1, 0),
    LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 0, 0),
    LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
  { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 1, 1),
    LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 2, 0),
    LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
  { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, STRENG, 8, 0),
    LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 1, 0),
    LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
};

static const LL_ATON_EnableUnits_InitTypeDef fused_en[] = {
  { {STRENG, 8} },
  { {ARITH, 1} },
  { {ARITH, 0} },
  { {STRENG, 0} },
  { {STRENG, 1} },
  { {STRENG, 2} },
};

static void run_fused_std(void)
{
  LL_Arithacc_InitTypeDef a0 = make_lif_affine();
  LL_Arithacc_InitTypeDef a1 = make_simple_arith(ARITH_X_GE_Y, 1);

  SCB_CleanDCache_by_Addr((uint32_t *)buf_x, N);
  SCB_CleanDCache_by_Addr((uint32_t *)buf_y, N);
  SCB_CleanDCache_by_Addr((uint32_t *)buf_z, N);
  SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);

  LL_Arithacc_Init(0, &a0);
  LL_Arithacc_Init(1, &a1);
  config_streng_raw(0, 0, buf_x, N);
  config_streng_raw(1, 0, buf_y, N);
  config_streng_raw(2, 0, buf_z, N);
  config_streng_raw(8, 1, buf_out, N);

  LL_Switch_Init(fused_sw, 5);
  LL_ATON_EnableUnits_Init(fused_en, 6);
  LL_Streng_Wait(1U << 8);
  LL_Switch_Deinit(fused_sw, 5);
  LL_ATON_DisableUnits_Init(fused_en, 6);

  SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);
}

/* ============================================================================
 * Fast-trigger path for 2-stage fused pipeline (zero reconfiguration per call)
 * ============================================================================ */
static uint32_t snap_a0, snap_a1, snap_s0, snap_s1, snap_s2, snap_s8;

static void fused_fast_arm(void)
{
  LL_Arithacc_InitTypeDef a0 = make_lif_affine();
  LL_Arithacc_InitTypeDef a1 = make_simple_arith(ARITH_X_GE_Y, 1);

  LL_Arithacc_Init(0, &a0);
  LL_Arithacc_Init(1, &a1);
  config_streng_raw(0, 0, buf_x, N);
  config_streng_raw(1, 0, buf_y, N);
  config_streng_raw(2, 0, buf_z, N);
  config_streng_raw(8, 1, buf_out, N);
  LL_Switch_Init(fused_sw, 5);

  uint32_t a_mask = ~(ATON_ARITH_CTRL_EN_MASK | ATON_ARITH_CTRL_CLR_MASK);
  uint32_t s_mask = ~(ATON_STRENG_CTRL_EN_MASK | ATON_STRENG_CTRL_CLR_MASK);
  snap_a0 = ATON_ARITH_CTRL_GET(0) & a_mask;
  snap_a1 = ATON_ARITH_CTRL_GET(1) & a_mask;
  snap_s0 = ATON_STRENG_CTRL_GET(0) & s_mask;
  snap_s1 = ATON_STRENG_CTRL_GET(1) & s_mask;
  snap_s2 = ATON_STRENG_CTRL_GET(2) & s_mask;
  snap_s8 = ATON_STRENG_CTRL_GET(8) & s_mask;
}

static void fused_fast_step(uint32_t *t_clean, uint32_t *t_trig,
                            uint32_t *t_wait, uint32_t *t_clr, uint32_t *t_inval)
{
  uint32_t t0 = cycles();
  SCB_CleanDCache_by_Addr((uint32_t *)buf_x, N);
  SCB_CleanDCache_by_Addr((uint32_t *)buf_y, N);
  SCB_CleanDCache_by_Addr((uint32_t *)buf_z, N);
  uint32_t t1 = cycles();

  /* Trigger downstream -> upstream */
  ATON_STRENG_CTRL_SET(8, snap_s8 | ATON_STRENG_CTRL_EN_MASK);
  ATON_ARITH_CTRL_SET(1,  snap_a1 | ATON_ARITH_CTRL_EN_MASK);
  ATON_ARITH_CTRL_SET(0,  snap_a0 | ATON_ARITH_CTRL_EN_MASK);
  ATON_STRENG_CTRL_SET(0, snap_s0 | ATON_STRENG_CTRL_EN_MASK);
  ATON_STRENG_CTRL_SET(1, snap_s1 | ATON_STRENG_CTRL_EN_MASK);
  ATON_STRENG_CTRL_SET(2, snap_s2 | ATON_STRENG_CTRL_EN_MASK);
  __DSB();
  uint32_t t2 = cycles();

  while (ATON_STRENG_CTRL_GET(8) & (1U << ATON_STRENG_CTRL_RUNNING_LSB)) {}
  uint32_t t3 = cycles();

  /* Soft-clear preserving config bits */
  ATON_STRENG_CTRL_SET(8, snap_s8 | ATON_STRENG_CTRL_CLR_MASK);
  ATON_ARITH_CTRL_SET(1,  snap_a1 | ATON_ARITH_CTRL_CLR_MASK);
  ATON_ARITH_CTRL_SET(0,  snap_a0 | ATON_ARITH_CTRL_CLR_MASK);
  ATON_STRENG_CTRL_SET(0, snap_s0 | ATON_STRENG_CTRL_CLR_MASK);
  ATON_STRENG_CTRL_SET(1, snap_s1 | ATON_STRENG_CTRL_CLR_MASK);
  ATON_STRENG_CTRL_SET(2, snap_s2 | ATON_STRENG_CTRL_CLR_MASK);
  while ((ATON_STRENG_CTRL_GET(8) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_STRENG_CTRL_GET(0) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_STRENG_CTRL_GET(1) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_STRENG_CTRL_GET(2) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_ARITH_CTRL_GET(0)  & ATON_ARITH_CTRL_CLR_MASK)  ||
         (ATON_ARITH_CTRL_GET(1)  & ATON_ARITH_CTRL_CLR_MASK)) {}
  uint32_t t4 = cycles();

  SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);
  uint32_t t5 = cycles();

  if (t_clean) {
    *t_clean += t1 - t0;
    *t_trig  += t2 - t1;
    *t_wait  += t3 - t2;
    *t_clr   += t4 - t3;
    *t_inval += t5 - t4;
  }
}

static void fused_fast_disarm(void)
{
  LL_Switch_Deinit(fused_sw, 5);
  LL_ATON_DisableUnits_Init(fused_en, 6);
}

/* Fast-trigger step without cache maintenance (for MPU Non-Cacheable SRAM) */
static void fused_fast_step_nc(void)
{
  ATON_STRENG_CTRL_SET(8, snap_s8 | ATON_STRENG_CTRL_EN_MASK);
  ATON_ARITH_CTRL_SET(1,  snap_a1 | ATON_ARITH_CTRL_EN_MASK);
  ATON_ARITH_CTRL_SET(0,  snap_a0 | ATON_ARITH_CTRL_EN_MASK);
  ATON_STRENG_CTRL_SET(0, snap_s0 | ATON_STRENG_CTRL_EN_MASK);
  ATON_STRENG_CTRL_SET(1, snap_s1 | ATON_STRENG_CTRL_EN_MASK);
  ATON_STRENG_CTRL_SET(2, snap_s2 | ATON_STRENG_CTRL_EN_MASK);
  __DSB();
  while (ATON_STRENG_CTRL_GET(8) & (1U << ATON_STRENG_CTRL_RUNNING_LSB)) {}
  ATON_STRENG_CTRL_SET(8, snap_s8 | ATON_STRENG_CTRL_CLR_MASK);
  ATON_ARITH_CTRL_SET(1,  snap_a1 | ATON_ARITH_CTRL_CLR_MASK);
  ATON_ARITH_CTRL_SET(0,  snap_a0 | ATON_ARITH_CTRL_CLR_MASK);
  ATON_STRENG_CTRL_SET(0, snap_s0 | ATON_STRENG_CTRL_CLR_MASK);
  ATON_STRENG_CTRL_SET(1, snap_s1 | ATON_STRENG_CTRL_CLR_MASK);
  ATON_STRENG_CTRL_SET(2, snap_s2 | ATON_STRENG_CTRL_CLR_MASK);
  while ((ATON_STRENG_CTRL_GET(8) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_STRENG_CTRL_GET(0) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_STRENG_CTRL_GET(1) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_STRENG_CTRL_GET(2) & ATON_STRENG_CTRL_CLR_MASK) ||
         (ATON_ARITH_CTRL_GET(0)  & ATON_ARITH_CTRL_CLR_MASK)  ||
         (ATON_ARITH_CTRL_GET(1)  & ATON_ARITH_CTRL_CLR_MASK)) {}
}

static void configure_mpu_axisram4_nc(void)
{
  SCB_CleanInvalidateDCache();
  HAL_MPU_Disable();

  MPU_Attributes_InitTypeDef attr = {0};
  attr.Number     = MPU_ATTRIBUTES_NUMBER0;
  attr.Attributes = INNER_OUTER(MPU_NOT_CACHEABLE);
  HAL_MPU_ConfigMemoryAttributes(&attr);

  MPU_Region_InitTypeDef reg = {0};
  reg.Enable           = MPU_REGION_ENABLE;
  reg.Number           = MPU_REGION_NUMBER0;
  reg.AttributesIndex  = MPU_ATTRIBUTES_NUMBER0;
  reg.BaseAddress      = 0x34270000UL;
  reg.LimitAddress     = 0x3427FFFFUL;
  reg.AccessPermission = MPU_REGION_ALL_RW;
  reg.DisableExec      = MPU_INSTRUCTION_ACCESS_DISABLE;
  reg.DisablePrivExec  = MPU_PRIV_INSTRUCTION_ACCESS_DISABLE;
  reg.IsShareable      = MPU_ACCESS_NOT_SHAREABLE;
  HAL_MPU_ConfigRegion(&reg);

  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
  __DSB();
  __ISB();
}

/* Boost NPU (IC6 -> 800 MHz via PLL2) and AXISRAM3-6 (IC11 -> 600 MHz via PLL1/2)
 * within VOS1 (0.8V) datasheet limits (CPU=600, AXI=400, NPU<=800, AXISRAM<=600).
 */
static int boost_npu_clocks_vos1(void)
{
  RCC_OscInitTypeDef osc = {0};
  osc.OscillatorType = RCC_OSCILLATORTYPE_NONE;
  osc.PLL1.PLLState  = RCC_PLL_NONE;
  osc.PLL2.PLLState  = RCC_PLL_ON;
  osc.PLL2.PLLSource = RCC_PLLSOURCE_HSI; /* 64 MHz */
  osc.PLL2.PLLM      = 4;                 /* 16 MHz ref */
  osc.PLL2.PLLN      = 50;                /* 800 MHz VCO */
  osc.PLL2.PLLFractional = 0;
  osc.PLL2.PLLP1     = 1;
  osc.PLL2.PLLP2     = 1;                 /* 800 MHz out */
  osc.PLL3.PLLState  = RCC_PLL_NONE;
  osc.PLL4.PLLState  = RCC_PLL_NONE;
  if (HAL_RCC_OscConfig(&osc) != HAL_OK) return 0;

  RCC_ClkInitTypeDef clk = {0};
  clk.ClockType      = RCC_CLOCKTYPE_SYSCLK;
  clk.SYSCLKSource   = RCC_SYSCLKSOURCE_IC2_IC6_IC11;
  clk.IC2Selection.ClockSelection  = RCC_ICCLKSOURCE_PLL1;
  clk.IC2Selection.ClockDivider    = 3; /* 400 MHz AXI */
  clk.IC6Selection.ClockSelection  = RCC_ICCLKSOURCE_PLL2;
  clk.IC6Selection.ClockDivider    = 1; /* 800 MHz NPU */
  clk.IC11Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
  clk.IC11Selection.ClockDivider   = 2; /* 600 MHz AXISRAM3-6 */
  if (HAL_RCC_ClockConfig(&clk) != HAL_OK) return 0;
  return 1;
}

/* ============================================================================
 * Cortex-M55 Reference Implementations (Scalar & Helium MVE)
 * ============================================================================ */
static void __attribute__((noinline)) fused_ref_scalar(
    const int8_t *x, const int8_t *y, const int8_t *th, int8_t *out, int8_t true_val)
{
  for (unsigned i = 0; i < N; ++i) {
    int32_t v = ((int32_t)x[i] * 3 + (int32_t)y[i] * 4) >> 2;
    int8_t vn = sat_i8(v);
    out[i] = (vn >= th[i]) ? true_val : 0;
  }
}

static void __attribute__((noinline)) fused_ref_mve(
    const int8_t *x, const int8_t *y, const int8_t *th, int8_t *out, int8_t true_val)
{
  int8x16_t v_true = vdupq_n_s8(true_val);
  int8x16_t v_zero = vdupq_n_s8(0);
  int16x8_t v_max  = vdupq_n_s16(127);
  int16x8_t v_min  = vdupq_n_s16(-128);

  for (unsigned i = 0; i < N; i += 16) {
    int8x16_t vx = vld1q_s8(x + i);
    int8x16_t vy = vld1q_s8(y + i);
    int8x16_t vt = vld1q_s8(th + i);

    /* Widen bottom/top lanes to s16: (3*x + 4*y) >> 2 */
    int16x8_t xb = vmovlbq_s8(vx);
    int16x8_t xt = vmovltq_s8(vx);
    int16x8_t yb = vmovlbq_s8(vy);
    int16x8_t yt = vmovltq_s8(vy);

    int16x8_t sb = vshrq_n_s16(vaddq_s16(vmulq_n_s16(xb, 3), vshlq_n_s16(yb, 2)), 2);
    int16x8_t st = vshrq_n_s16(vaddq_s16(vmulq_n_s16(xt, 3), vshlq_n_s16(yt, 2)), 2);

    /* Saturate to [-128, 127] and narrow back to s8 */
    sb = vminq_s16(vmaxq_s16(sb, v_min), v_max);
    st = vminq_s16(vmaxq_s16(st, v_min), v_max);

    int8x16_t vn = vmovnbq_s16(vdupq_n_s8(0), sb);
    vn = vmovntq_s16(vn, st);

    mve_pred16_t p = vcmpgeq_s8(vn, vt);
    int8x16_t vs = vpselq_s8(v_true, v_zero, p);
    vst1q_s8(out + i, vs);
  }
}

static uint32_t count_diff(const int8_t *a, const int8_t *b)
{
  uint32_t err = 0;
  for (unsigned i = 0; i < N; ++i) {
    if (a[i] != b[i]) ++err;
  }
  return err;
}

static void init_test_vectors(void)
{
  uint32_t rng = 0x13579BDFu;
  for (unsigned i = 0; i < N; ++i) {
    /* Deterministic full-range signed int8 patterns */
    buf_x[i] = (int8_t)((i & 0xFFu) - 128);
    rng = rng * 1664525u + 1013904223u;
    buf_y[i] = (int8_t)((int32_t)((rng >> 24) & 0xFFu) - 128);
    rng = rng * 1664525u + 1013904223u;
    buf_z[i] = (int8_t)((int32_t)((rng >> 25) & 0x7Fu) - 32); /* thresholds in [-32, 95] */
  }
}

void probe(void)
{
  SCB_DisableDCache();
  memset((void *)&report, 0, sizeof report);
  report.stage = 1;
  report.hz = SystemCoreClock;

  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

  /* Power & enable AXISRAM4 + NPU with Secure/Privileged RIFSC attributes */
  __HAL_RCC_RAMCFG_CLK_ENABLE();
  RCC->MEMENR |= RCC_MEMENR_AXISRAM4EN;
  RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD;

  __HAL_RCC_NPU_CLK_ENABLE();
  __HAL_RCC_NPU_FORCE_RESET();
  __HAL_RCC_NPU_RELEASE_RESET();
  RIMC_MasterConfig_t m = {
    .MasterCID = RIF_CID_1,
    .SecPriv = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV
  };
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_NPU, &m);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_NPU,
                                        RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);

  SCB_EnableDCache();
  LL_ATON_RT_RuntimeInit();

  init_test_vectors();

  /* --- Stage 2: Comparison primitives (GE, EQ, LT, LE, GT) --- */
  report.stage = 2;
  {
    LL_Arithacc_InitTypeDef c = make_simple_arith(ARITH_X_GE_Y, 1);
    run_arith_single(&c);

    /* Probe raw hardware encoding of true/false for GE */
    int8_t true_val = 0, false_val = 0;
    int got_t = 0, got_f = 0;
    for (unsigned i = 0; i < N && !(got_t && got_f); ++i) {
      if (buf_x[i] >= buf_y[i] && !got_t) { true_val  = buf_out[i]; got_t = 1; }
      if (buf_x[i] <  buf_y[i] && !got_f) { false_val = buf_out[i]; got_f = 1; }
    }
    report.ge_true_val  = (uint8_t)true_val;
    report.ge_false_val = (uint8_t)false_val;

    for (unsigned i = 0; i < N; ++i)
      ref_out[i] = (buf_x[i] >= buf_y[i]) ? true_val : false_val;
    report.err_ge = count_diff(buf_out, ref_out);

    /* EQ */
    c = make_simple_arith(ARITH_X_EQ_Y, 1);
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i) {
      if (buf_x[i] == buf_y[i]) { report.eq_true_val = (uint8_t)buf_out[i]; break; }
    }
    for (unsigned i = 0; i < N; ++i)
      ref_out[i] = (buf_x[i] == buf_y[i]) ? true_val : false_val;
    report.err_eq = count_diff(buf_out, ref_out);

    /* LT */
    c = make_simple_arith(ARITH_X_LT_Y, 1);
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i)
      ref_out[i] = (buf_x[i] < buf_y[i]) ? true_val : false_val;
    report.err_lt = count_diff(buf_out, ref_out);

    /* LE */
    c = make_simple_arith(ARITH_X_LE_Y, 1);
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i)
      ref_out[i] = (buf_x[i] <= buf_y[i]) ? true_val : false_val;
    report.err_le = count_diff(buf_out, ref_out);

    /* GT */
    c = make_simple_arith(ARITH_X_GT_Y, 1);
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i)
      ref_out[i] = (buf_x[i] > buf_y[i]) ? true_val : false_val;
    report.err_gt = count_diff(buf_out, ref_out);
  }

  /* --- Stage 3: Bitwise logic primitives (AND, OR, XOR, NOT) --- */
  report.stage = 3;
  {
    LL_Arithacc_InitTypeDef c;

    c = make_simple_arith(ARITH_X_AND_Y, 1);
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i) ref_out[i] = (int8_t)(buf_x[i] & buf_y[i]);
    report.err_and = count_diff(buf_out, ref_out);

    c = make_simple_arith(ARITH_X_OR_Y, 1);
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i) ref_out[i] = (int8_t)(buf_x[i] | buf_y[i]);
    report.err_or = count_diff(buf_out, ref_out);

    c = make_simple_arith(ARITH_X_XOR_Y, 1);
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i) ref_out[i] = (int8_t)(buf_x[i] ^ buf_y[i]);
    report.err_xor = count_diff(buf_out, ref_out);

    c = make_simple_arith(ARITH_NOT_X, 0);
    run_arith_single(&c);
    report.not_sample_in  = (uint8_t)buf_x[0];
    report.not_sample_out = (uint8_t)buf_out[0];
    /* LL_Arithacc_Init sets LOGICALOP=1 for ARITH_NOT_X -> logical NOT (!x) */
    for (unsigned i = 0; i < N; ++i) ref_out[i] = (int8_t)(buf_x[i] == 0 ? 1 : 0);
    report.err_not_logical = count_diff(buf_out, ref_out);

    /* Clear LOGICALOP bit directly in ARITH_CTRL -> test true bitwise NOT (~x) */
    SCB_CleanDCache_by_Addr((uint32_t *)buf_x, N);
    SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);
    LL_Arithacc_Init(0, &c);
    ATON_ARITH_CTRL_SET(0, ATON_ARITH_CTRL_SET_LOGICALOP(ATON_ARITH_CTRL_GET(0), 0));
    config_streng_raw(0, 0, buf_x, N);
    config_streng_raw(8, 1, buf_out, N);
    {
      static const LL_Switch_InitTypeDef sw[] = {
        { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 0),
          LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 0, 0),
          LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
        { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, STRENG, 8, 0),
          LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 0, 0),
          LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      };
      static const LL_ATON_EnableUnits_InitTypeDef en[] = {
        { {STRENG, 8} }, { {ARITH, 0} }, { {STRENG, 0} },
      };
      LL_Switch_Init(sw, 2);
      LL_ATON_EnableUnits_Init(en, 3);
      LL_Streng_Wait(1U << 8);
      LL_Switch_Deinit(sw, 2);
      LL_ATON_DisableUnits_Init(en, 3);
    }
    SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);
    for (unsigned i = 0; i < N; ++i) ref_out[i] = (int8_t)(~buf_x[i]);
    report.err_not_bitwise = count_diff(buf_out, ref_out);
  }

  /* --- Stage 4: ARITH_AFFINE (LIF decay + synaptic add) --- */
  report.stage = 4;
  {
    LL_Arithacc_InitTypeDef c = make_lif_affine();
    run_arith_single(&c);
    for (unsigned i = 0; i < N; ++i) {
      int32_t v = ((int32_t)buf_x[i] * 3 + (int32_t)buf_y[i] * 4) >> 2;
      ref_out[i] = sat_i8(v);
    }
    report.err_affine = count_diff(buf_out, ref_out);
  }

  /* --- Stage 5: 2-stage on-chip fused pipeline (ARITH#0 -> ARITH#1) --- */
  report.stage = 5;
  {
    int8_t tv = (int8_t)report.ge_true_val;
    fused_ref_scalar(buf_x, buf_y, buf_z, ref_out, tv);
    fused_ref_mve(buf_x, buf_y, buf_z, mve_out, tv);
    report.err_mve = count_diff(mve_out, ref_out);

    memset(buf_out, 0x5A, N);
    SCB_CleanDCache_by_Addr((uint32_t *)buf_out, N);
    run_fused_std();
    report.err_fused_std = count_diff(buf_out, ref_out);
    for (unsigned i = 0; i < 16; ++i) {
      report.fused_sample[i] = (uint8_t)buf_out[i];
      report.ref_sample[i]   = (uint8_t)ref_out[i];
    }

    /* Fast-trigger verification */
    memset(buf_out, 0xA5, N);
    SCB_CleanDCache_by_Addr((uint32_t *)buf_out, N);
    fused_fast_arm();
    fused_fast_step(NULL, NULL, NULL, NULL, NULL);
    report.err_fused_fast = count_diff(buf_out, ref_out);
    fused_fast_disarm();
  }

  /* --- Stage 6: DWT Benchmarks (64 runs after 8 warmup) --- */
  report.stage = 6;
  {
    int8_t tv = (int8_t)report.ge_true_val;

    /* 1) M55 Scalar */
    for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
      uint32_t a = cycles();
      fused_ref_scalar(buf_x, buf_y, buf_z, ref_out, tv);
      uint32_t b = cycles();
      if (r >= WARMUP) report.cyc_scalar += (b - a);
    }

    /* 2) M55 Helium MVE */
    for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
      uint32_t a = cycles();
      fused_ref_mve(buf_x, buf_y, buf_z, mve_out, tv);
      uint32_t b = cycles();
      if (r >= WARMUP) report.cyc_mve += (b - a);
    }

    /* 3) NPU 2-stage fused (standard re-init) */
    for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
      uint32_t a = cycles();
      run_fused_std();
      uint32_t b = cycles();
      if (r >= WARMUP) report.cyc_npu_std += (b - a);
    }

    /* 4) NPU 2-stage fused (zero-reconfig fast trigger + breakdown) */
    uint32_t fc = 0, ft = 0, fw = 0, fcl = 0, fi = 0;
    fused_fast_arm();
    for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
      uint32_t a = cycles();
      if (r >= WARMUP) {
        fused_fast_step(&fc, &ft, &fw, &fcl, &fi);
      } else {
        fused_fast_step(NULL, NULL, NULL, NULL, NULL);
      }
      uint32_t b = cycles();
      if (r >= WARMUP) report.cyc_npu_fast += (b - a);
    }
    fused_fast_disarm();
    report.fast_clean = fc;
    report.fast_trig  = ft;
    report.fast_wait  = fw;
    report.fast_clr   = fcl;
    report.fast_inval = fi;
  }

  /* --- Stage 7: 3-stage full LIF neuron (AFFINE -> GE -> soft-reset AFFINE, dual output) ---
   *   ARITH 0: V_cand = sat_i8((3*V + 4*I_syn) >> 2)
   *   ARITH 1: S      = (V_cand >= V_th) ? 1 : 0         -> STRENG 8 (buf_out)
   *   ARITH 2: V_next = sat_i8(V_cand - 64 * S)          -> STRENG 9 (buf_vout)
   * Single hardware trigger, zero intermediate SRAM traffic!
   */
  report.stage = 7;
  {
    /* Reference & MVE full LIF */
    for (unsigned i = 0; i < N; ++i) {
      int8_t vc = sat_i8(((int32_t)buf_x[i] * 3 + (int32_t)buf_y[i] * 4) >> 2);
      int8_t sp = (vc >= buf_z[i]) ? 1 : 0;
      ref_out[i]  = sp;
      ref_vout[i] = sat_i8((int32_t)vc - 64 * (int32_t)sp);
    }

    static const LL_Switch_InitTypeDef lif3_sw[] = {
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 0, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 0, 1),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 1, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      /* ARITH 0 -> ARITH 1 (port 0) AND ARITH 2 (port 0) */
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 1, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 0, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 1, 1),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, STRENG, 2, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 2, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 0, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      /* ARITH 1 -> ARITH 2 (port 1) AND STRENG 8 */
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, ARITH, 2, 1),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 1, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, STRENG, 8, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 1, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
      /* ARITH 2 -> STRENG 9 */
      { LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, STRENG, 9, 0),
        LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, ARITH, 2, 0),
        LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 },
    };
    static const LL_ATON_EnableUnits_InitTypeDef lif3_en[] = {
      { {STRENG, 8} }, { {STRENG, 9} },
      { {ARITH, 2} }, { {ARITH, 1} }, { {ARITH, 0} },
      { {STRENG, 0} }, { {STRENG, 1} }, { {STRENG, 2} },
    };

    LL_Arithacc_InitTypeDef a0 = make_lif_affine();
    LL_Arithacc_InitTypeDef a1 = make_simple_arith(ARITH_X_GE_Y, 1);
    LL_Arithacc_InitTypeDef a2 = make_simple_arith(ARITH_AFFINE, 1);
    a2.saturation_o = 1;
    a2.A_scalar = 1;
    a2.B_scalar = -64;
    a2.C_scalar = 0;
    a2.shift_o  = 0;

    memset(buf_out,  0x55, N);
    memset(buf_vout, 0xAA, N);
    SCB_CleanDCache_by_Addr((uint32_t *)buf_x, N);
    SCB_CleanDCache_by_Addr((uint32_t *)buf_y, N);
    SCB_CleanDCache_by_Addr((uint32_t *)buf_z, N);
    SCB_CleanDCache_by_Addr((uint32_t *)buf_out, N);
    SCB_CleanDCache_by_Addr((uint32_t *)buf_vout, N);

    LL_Arithacc_Init(0, &a0);
    LL_Arithacc_Init(1, &a1);
    LL_Arithacc_Init(2, &a2);
    config_streng_raw(0, 0, buf_x, N);
    config_streng_raw(1, 0, buf_y, N);
    config_streng_raw(2, 0, buf_z, N);
    config_streng_raw(8, 1, buf_out, N);
    config_streng_raw(9, 1, buf_vout, N);
    LL_Switch_Init(lif3_sw, 8);

    uint32_t a_mask = ~(ATON_ARITH_CTRL_EN_MASK | ATON_ARITH_CTRL_CLR_MASK);
    uint32_t s_mask = ~(ATON_STRENG_CTRL_EN_MASK | ATON_STRENG_CTRL_CLR_MASK);
    uint32_t ka0 = ATON_ARITH_CTRL_GET(0) & a_mask;
    uint32_t ka1 = ATON_ARITH_CTRL_GET(1) & a_mask;
    uint32_t ka2 = ATON_ARITH_CTRL_GET(2) & a_mask;
    uint32_t ks0 = ATON_STRENG_CTRL_GET(0) & s_mask;
    uint32_t ks1 = ATON_STRENG_CTRL_GET(1) & s_mask;
    uint32_t ks2 = ATON_STRENG_CTRL_GET(2) & s_mask;
    uint32_t ks8 = ATON_STRENG_CTRL_GET(8) & s_mask;
    uint32_t ks9 = ATON_STRENG_CTRL_GET(9) & s_mask;

    /* Trigger once with 5 ms timeout (3,000,000 cycles @ 600 MHz) */
    ATON_STRENG_CTRL_SET(8, ks8 | ATON_STRENG_CTRL_EN_MASK);
    ATON_STRENG_CTRL_SET(9, ks9 | ATON_STRENG_CTRL_EN_MASK);
    ATON_ARITH_CTRL_SET(2,  ka2 | ATON_ARITH_CTRL_EN_MASK);
    ATON_ARITH_CTRL_SET(1,  ka1 | ATON_ARITH_CTRL_EN_MASK);
    ATON_ARITH_CTRL_SET(0,  ka0 | ATON_ARITH_CTRL_EN_MASK);
    ATON_STRENG_CTRL_SET(0, ks0 | ATON_STRENG_CTRL_EN_MASK);
    ATON_STRENG_CTRL_SET(1, ks1 | ATON_STRENG_CTRL_EN_MASK);
    ATON_STRENG_CTRL_SET(2, ks2 | ATON_STRENG_CTRL_EN_MASK);
    __DSB();

    int ok = wait_streng_timeout((1U << 8) | (1U << 9), 3000000U);
    report.lif3_ok = (uint32_t)ok;

    if (ok) {
      /* Soft-clear all */
      ATON_STRENG_CTRL_SET(8, ks8 | ATON_STRENG_CTRL_CLR_MASK);
      ATON_STRENG_CTRL_SET(9, ks9 | ATON_STRENG_CTRL_CLR_MASK);
      ATON_ARITH_CTRL_SET(2,  ka2 | ATON_ARITH_CTRL_CLR_MASK);
      ATON_ARITH_CTRL_SET(1,  ka1 | ATON_ARITH_CTRL_CLR_MASK);
      ATON_ARITH_CTRL_SET(0,  ka0 | ATON_ARITH_CTRL_CLR_MASK);
      ATON_STRENG_CTRL_SET(0, ks0 | ATON_STRENG_CTRL_CLR_MASK);
      ATON_STRENG_CTRL_SET(1, ks1 | ATON_STRENG_CTRL_CLR_MASK);
      ATON_STRENG_CTRL_SET(2, ks2 | ATON_STRENG_CTRL_CLR_MASK);
      while ((ATON_STRENG_CTRL_GET(8) & ATON_STRENG_CTRL_CLR_MASK) ||
             (ATON_STRENG_CTRL_GET(9) & ATON_STRENG_CTRL_CLR_MASK) ||
             (ATON_ARITH_CTRL_GET(2)  & ATON_ARITH_CTRL_CLR_MASK)) {}

      SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);
      SCB_InvalidateDCache_by_Addr((uint32_t *)buf_vout, N);
      report.err_lif3_spike = count_diff(buf_out,  ref_out);
      report.err_lif3_vnext = count_diff(buf_vout, ref_vout);

      /* Benchmark 3-stage full LIF fast trigger (64 runs after 8 warmup) */
      for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
        uint32_t ta = cycles();
        SCB_CleanDCache_by_Addr((uint32_t *)buf_x, N);
        SCB_CleanDCache_by_Addr((uint32_t *)buf_y, N);
        SCB_CleanDCache_by_Addr((uint32_t *)buf_z, N);
        ATON_STRENG_CTRL_SET(8, ks8 | ATON_STRENG_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(9, ks9 | ATON_STRENG_CTRL_EN_MASK);
        ATON_ARITH_CTRL_SET(2,  ka2 | ATON_ARITH_CTRL_EN_MASK);
        ATON_ARITH_CTRL_SET(1,  ka1 | ATON_ARITH_CTRL_EN_MASK);
        ATON_ARITH_CTRL_SET(0,  ka0 | ATON_ARITH_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(0, ks0 | ATON_STRENG_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(1, ks1 | ATON_STRENG_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(2, ks2 | ATON_STRENG_CTRL_EN_MASK);
        __DSB();
        while ((ATON_STRENG_CTRL_GET(8) | ATON_STRENG_CTRL_GET(9)) &
               (1U << ATON_STRENG_CTRL_RUNNING_LSB)) {}
        ATON_STRENG_CTRL_SET(8, ks8 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(9, ks9 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_ARITH_CTRL_SET(2,  ka2 | ATON_ARITH_CTRL_CLR_MASK);
        ATON_ARITH_CTRL_SET(1,  ka1 | ATON_ARITH_CTRL_CLR_MASK);
        ATON_ARITH_CTRL_SET(0,  ka0 | ATON_ARITH_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(0, ks0 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(1, ks1 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(2, ks2 | ATON_STRENG_CTRL_CLR_MASK);
        while ((ATON_STRENG_CTRL_GET(8) & ATON_STRENG_CTRL_CLR_MASK) ||
               (ATON_STRENG_CTRL_GET(9) & ATON_STRENG_CTRL_CLR_MASK) ||
               (ATON_ARITH_CTRL_GET(2)  & ATON_ARITH_CTRL_CLR_MASK)) {}
        SCB_InvalidateDCache_by_Addr((uint32_t *)buf_out, N);
        SCB_InvalidateDCache_by_Addr((uint32_t *)buf_vout, N);
        uint32_t tb = cycles();
        if (r >= WARMUP) report.cyc_lif3_fast += (tb - ta);
      }
    }

    LL_Switch_Deinit(lif3_sw, 8);
    LL_ATON_DisableUnits_Init(lif3_en, 8);

    /* Benchmark M55 MVE equivalent of full LIF (with soft-reset dual output) */
    for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
      uint32_t ta = cycles();
      int8x16_t v_one  = vdupq_n_s8(1);
      int8x16_t v_zero = vdupq_n_s8(0);
      int8x16_t v_rst  = vdupq_n_s8(64);
      int16x8_t v_max  = vdupq_n_s16(127);
      int16x8_t v_min  = vdupq_n_s16(-128);
      for (unsigned i = 0; i < N; i += 16) {
        int8x16_t vx = vld1q_s8(buf_x + i);
        int8x16_t vy = vld1q_s8(buf_y + i);
        int8x16_t vt = vld1q_s8(buf_z + i);
        int16x8_t sb = vshrq_n_s16(vaddq_s16(vmulq_n_s16(vmovlbq_s8(vx), 3),
                                             vshlq_n_s16(vmovlbq_s8(vy), 2)), 2);
        int16x8_t st = vshrq_n_s16(vaddq_s16(vmulq_n_s16(vmovltq_s8(vx), 3),
                                             vshlq_n_s16(vmovltq_s8(vy), 2)), 2);
        sb = vminq_s16(vmaxq_s16(sb, v_min), v_max);
        st = vminq_s16(vmaxq_s16(st, v_min), v_max);
        int8x16_t vc = vmovntq_s16(vmovnbq_s16(v_zero, sb), st);
        mve_pred16_t p = vcmpgeq_s8(vc, vt);
        vst1q_s8(mve_out  + i, vpselq_s8(v_one, v_zero, p));
        vst1q_s8(mve_vout + i, vqsubq_m_s8(vc, vc, v_rst, p));
      }
      uint32_t tb = cycles();
      if (r >= WARMUP) report.cyc_lif3_mve += (tb - ta);
    }

    /* --- Stage 8: MPU Non-Cacheable AXISRAM4 @ NPU 300 MHz / AXISRAM 400 MHz --- */
    report.stage = 8;
    configure_mpu_axisram4_nc();

    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 1) {
        report.stage = 9;
        report.clk_boost_ok = (uint32_t)boost_npu_clocks_vos1();
        if (!report.clk_boost_ok) break;
      }

      /* 2-stage fused (NC) */
      memset(buf_out, 0x3C, N);
      fused_fast_arm();
      uint32_t tot2 = 0;
      for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
        uint32_t ta = cycles();
        fused_fast_step_nc();
        uint32_t tb = cycles();
        if (r >= WARMUP) tot2 += (tb - ta);
      }
      fused_fast_disarm();
      uint32_t e2 = count_diff(buf_out, ref_out);

      /* 3-stage full LIF (NC) */
      memset(buf_out,  0x3C, N);
      memset(buf_vout, 0xC3, N);
      LL_Arithacc_Init(0, &a0);
      LL_Arithacc_Init(1, &a1);
      LL_Arithacc_Init(2, &a2);
      config_streng_raw(0, 0, buf_x, N);
      config_streng_raw(1, 0, buf_y, N);
      config_streng_raw(2, 0, buf_z, N);
      config_streng_raw(8, 1, buf_out, N);
      config_streng_raw(9, 1, buf_vout, N);
      LL_Switch_Init(lif3_sw, 8);
      uint32_t tot3 = 0;
      for (unsigned r = 0; r < WARMUP + RUNS; ++r) {
        uint32_t ta = cycles();
        ATON_STRENG_CTRL_SET(8, ks8 | ATON_STRENG_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(9, ks9 | ATON_STRENG_CTRL_EN_MASK);
        ATON_ARITH_CTRL_SET(2,  ka2 | ATON_ARITH_CTRL_EN_MASK);
        ATON_ARITH_CTRL_SET(1,  ka1 | ATON_ARITH_CTRL_EN_MASK);
        ATON_ARITH_CTRL_SET(0,  ka0 | ATON_ARITH_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(0, ks0 | ATON_STRENG_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(1, ks1 | ATON_STRENG_CTRL_EN_MASK);
        ATON_STRENG_CTRL_SET(2, ks2 | ATON_STRENG_CTRL_EN_MASK);
        __DSB();
        while ((ATON_STRENG_CTRL_GET(8) | ATON_STRENG_CTRL_GET(9)) &
               (1U << ATON_STRENG_CTRL_RUNNING_LSB)) {}
        ATON_STRENG_CTRL_SET(8, ks8 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(9, ks9 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_ARITH_CTRL_SET(2,  ka2 | ATON_ARITH_CTRL_CLR_MASK);
        ATON_ARITH_CTRL_SET(1,  ka1 | ATON_ARITH_CTRL_CLR_MASK);
        ATON_ARITH_CTRL_SET(0,  ka0 | ATON_ARITH_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(0, ks0 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(1, ks1 | ATON_STRENG_CTRL_CLR_MASK);
        ATON_STRENG_CTRL_SET(2, ks2 | ATON_STRENG_CTRL_CLR_MASK);
        while ((ATON_STRENG_CTRL_GET(8) & ATON_STRENG_CTRL_CLR_MASK) ||
               (ATON_STRENG_CTRL_GET(9) & ATON_STRENG_CTRL_CLR_MASK) ||
               (ATON_ARITH_CTRL_GET(2)  & ATON_ARITH_CTRL_CLR_MASK)) {}
        uint32_t tb = cycles();
        if (r >= WARMUP) tot3 += (tb - ta);
      }
      LL_Switch_Deinit(lif3_sw, 8);
      LL_ATON_DisableUnits_Init(lif3_en, 8);
      uint32_t e3s = count_diff(buf_out,  ref_out);
      uint32_t e3v = count_diff(buf_vout, ref_vout);

      if (pass == 0) {
        report.err_nc_fused      = e2;
        report.err_nc_lif3_spike = e3s;
        report.err_nc_lif3_vnext = e3v;
        report.cyc_nc_fused_300  = tot2;
        report.cyc_nc_lif3_300   = tot3;
      } else {
        report.err_boost_fused      = e2;
        report.err_boost_lif3_spike = e3s;
        report.err_boost_lif3_vnext = e3v;
        report.cyc_nc_fused_800     = tot2;
        report.cyc_nc_lif3_800      = tot3;
      }
    }
  }

  LL_ATON_RT_RuntimeDeInit();
  SCB_DisableDCache();
  report.stage = 10;
}
