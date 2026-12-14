#include "main.h"
#include "ll_aton_runtime.h"
#include "ll_aton.h"
#include "ATON.h"
#include "network.h"
#include <arm_mve.h>
#include <string.h>

LL_ATON_DECLARE_NAMED_NN_INSTANCE_AND_INTERFACE(network)
static const uint8_t packed[] = {
#embed "../recurrent/hw/network_atonbuf.AXISRAM5.raw"
};
static const int8_t columns[] __attribute__((aligned(32))) = {
#embed "../recurrent/columns.bin"
};
_Static_assert(sizeof packed == 4224 && sizeof columns == 4096, "Review model");

enum { C = 64, N = 4096, STEPS = 64 };
static int8_t *const spikes = (void *)0x34270000;
static int8_t *const dense  = (void *)0x34271000;
static int8_t sparse[N] __attribute__((aligned(32)));
static int8_t dense_ref[N] __attribute__((aligned(32)));
static uint8_t voltage[N] __attribute__((aligned(32)));
static uint8_t drive[N] __attribute__((aligned(32)));
static uint16_t events[N];
static unsigned count;

static const unsigned levels[] = {0, 1, 4, 8, 16, 32, 64, 128, 256};

/* Standard NPU breakdown (64-step totals in CPU cycles) */
typedef struct {
  uint32_t clean;
  uint32_t start_eb;
  uint32_t hw_wait;
  uint32_t end_eb;
  uint32_t inval;
} NpuBreakdown;

/* Fast NPU breakdown (64-step totals in CPU cycles) */
typedef struct {
  uint32_t clean;
  uint32_t trigger;
  uint32_t hw_wait;
  uint32_t soft_clr;
  uint32_t inval;
} FastBreakdown;

typedef struct {
  uint32_t events;
  uint32_t cpu;
  uint32_t npu_std;
  uint32_t npu_fast;
  uint32_t adv_scalar;
  uint32_t adv_mve;
} Row;

volatile struct {
  uint32_t stage, hz, rows, error;
  NpuBreakdown std_brk;
  FastBreakdown fast_brk;
  Row stats[sizeof levels / sizeof levels[0]];
  /* 6 policies:
   * 0: std baseline (CPU + scalar)
   * 1: std baseline (NPU_std + scalar)
   * 2: std baseline (hybrid@470 + scalar)
   * 3: opt (CPU + MVE)
   * 4: opt (NPU_fast + MVE)
   * 5: opt (hybrid@auto_thresh + MVE)
   */
  uint32_t fast_thresh;
  uint32_t elapsed[6], cpu_steps[6], signature[6];
} report;

static inline uint32_t cycles(void)
{
  __asm volatile("" ::: "memory");
  __DSB();
  uint32_t c = DWT->CYCCNT;
  __asm volatile("" ::: "memory");
  return c;
}

static void fail(unsigned code)
{
  report.error = code;
  SCB_DisableDCache();
  for (;;) __WFI();
}

static void clear_vector(int8_t *p)
{
  for (unsigned i = 0; i < N; i += 16)
    vst1q_s8(p + i, vdupq_n_s8(0));
}

static void cpu_synapse(void)
{
  clear_vector(sparse);
  for (unsigned e = 0; e < count; ++e) {
    unsigned id = events[e];
    int8_t *dst = sparse + (id & ~(C - 1u));
    const int8_t *src = columns + (id % C) * C;
    for (unsigned k = 0; k < C; k += 16)
      vst1q_s8(dst + k, vaddq_s8(vld1q_s8(dst + k), vld1q_s8(src + k)));
  }
}

/* Standard LL_ATON NPU call */
static void npu_std(void)
{
  SCB_CleanDCache_by_Addr(spikes, N);
  LL_ATON_RT_Reset_Network(&NN_Instance_network);
  while (LL_ATON_RT_RunEpochBlock(&NN_Instance_network) != LL_ATON_RT_DONE) {}
  SCB_InvalidateDCache_by_Addr(dense, N);
}

/* ============================================================================
 * Fast-trigger NPU (zero reconfiguration between steps)
 * Units used by epoch 2 in recurrent/hw/network.c:
 *   Output STRENG: 9 (wait_mask = 0x200)
 *   CONVACC:       0, 1, 2, 3
 *   ARITH:         0
 *   Input STRENG:  2, 4, 5, 6, 7
 * ============================================================================ */
static const uint8_t kStrengOut = 9;
static const uint8_t kStrengIn[5] = {2, 4, 5, 6, 7};
static uint32_t saved_streng_out_ctrl;
static uint32_t saved_streng_in_ctrl[5];
static uint32_t saved_conv_ctrl[4];
static uint32_t saved_arith_ctrl;
static int fast_armed = 0;

static void npu_fast_wait_done(uint32_t fail_code)
{
  uint32_t t0 = DWT->CYCCNT;
  while (ATON_STRENG_CTRL_GET(kStrengOut) & (1U << ATON_STRENG_CTRL_RUNNING_LSB)) {
    if ((DWT->CYCCNT - t0) > (SystemCoreClock / 10u))
      fail(fail_code);
  }
}

static void npu_fast_soft_clear(void)
{
  /* Clear pipeline state (EN=0, CLR=1) while preserving all config bits */
  ATON_STRENG_CTRL_SET(kStrengOut, ATON_STRENG_CTRL_SET_CLR(saved_streng_out_ctrl, 1));
  for (int i = 0; i < 4; ++i)
    ATON_CONVACC_CTRL_SET(i, ATON_CONVACC_CTRL_SET_CLR(saved_conv_ctrl[i], 1));
  ATON_ARITH_CTRL_SET(0, ATON_ARITH_CTRL_SET_CLR(saved_arith_ctrl, 1));
  for (int i = 0; i < 5; ++i)
    ATON_STRENG_CTRL_SET(kStrengIn[i], ATON_STRENG_CTRL_SET_CLR(saved_streng_in_ctrl[i], 1));

  /* Wait for CLR self-clear on all 11 units */
  uint32_t t0 = DWT->CYCCNT;
  while (ATON_STRENG_CTRL_GET_CLR(ATON_STRENG_CTRL_GET(kStrengOut))) {
    if ((DWT->CYCCNT - t0) > (SystemCoreClock / 10u)) fail(50);
  }
  for (int i = 0; i < 4; ++i) {
    while (ATON_CONVACC_CTRL_GET_CLR(ATON_CONVACC_CTRL_GET(i))) {
      if ((DWT->CYCCNT - t0) > (SystemCoreClock / 10u)) fail(51);
    }
  }
  while (ATON_ARITH_CTRL_GET_CLR(ATON_ARITH_CTRL_GET(0))) {
    if ((DWT->CYCCNT - t0) > (SystemCoreClock / 10u)) fail(52);
  }
  for (int i = 0; i < 5; ++i) {
    while (ATON_STRENG_CTRL_GET_CLR(ATON_STRENG_CTRL_GET(kStrengIn[i]))) {
      if ((DWT->CYCCNT - t0) > (SystemCoreClock / 10u)) fail(53);
    }
  }
}

static void npu_fast_arm(void)
{
  const LL_ATON_RT_EpochBlockItem_t *eb = LL_ATON_EpochBlockItems_network();
  SCB_CleanDCache_by_Addr(spikes, N);
  /* Full configuration once via generated Start_EpochBlock_2 */
  eb[0].start_epoch_block(&eb[0], &NN_Instance_network);
  npu_fast_wait_done(40);

  /* Snapshot CTRL registers (preserving config bits, clearing EN/CLR) */
  uint32_t r = ATON_STRENG_CTRL_GET(kStrengOut);
  r = ATON_STRENG_CTRL_SET_EN(r, 0);
  r = ATON_STRENG_CTRL_SET_CLR(r, 0);
  r &= ~(1U << ATON_STRENG_CTRL_RUNNING_LSB);
  saved_streng_out_ctrl = r;

  for (int i = 0; i < 5; ++i) {
    r = ATON_STRENG_CTRL_GET(kStrengIn[i]);
    r = ATON_STRENG_CTRL_SET_EN(r, 0);
    r = ATON_STRENG_CTRL_SET_CLR(r, 0);
    r &= ~(1U << ATON_STRENG_CTRL_RUNNING_LSB);
    saved_streng_in_ctrl[i] = r;
  }
  for (int i = 0; i < 4; ++i) {
    r = ATON_CONVACC_CTRL_GET(i);
    r = ATON_CONVACC_CTRL_SET_EN(r, 0);
    r = ATON_CONVACC_CTRL_SET_CLR(r, 0);
    saved_conv_ctrl[i] = r;
  }
  r = ATON_ARITH_CTRL_GET(0);
  r = ATON_ARITH_CTRL_SET_EN(r, 0);
  r = ATON_ARITH_CTRL_SET_CLR(r, 0);
  saved_arith_ctrl = r;

  npu_fast_soft_clear();
  SCB_InvalidateDCache_by_Addr(dense, N);
  fast_armed = 1;
}

static void npu_fast_disarm(void)
{
  if (!fast_armed) return;
  const LL_ATON_RT_EpochBlockItem_t *eb = LL_ATON_EpochBlockItems_network();
  eb[0].end_epoch_block(&eb[0], &NN_Instance_network);
  fast_armed = 0;
}

static void npu_fast(void)
{
  SCB_CleanDCache_by_Addr(spikes, N);
  __DSB();
  /* Re-enable in exact generated order: output STRENG -> CONVACC -> ARITH -> input STRENGs */
  ATON_STRENG_CTRL_SET(kStrengOut, ATON_STRENG_CTRL_SET_EN(saved_streng_out_ctrl, 1));
  ATON_CONVACC_CTRL_SET(0, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[0], 1));
  ATON_CONVACC_CTRL_SET(1, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[1], 1));
  ATON_CONVACC_CTRL_SET(2, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[2], 1));
  ATON_CONVACC_CTRL_SET(3, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[3], 1));
  ATON_ARITH_CTRL_SET(0, ATON_ARITH_CTRL_SET_EN(saved_arith_ctrl, 1));
  ATON_STRENG_CTRL_SET(2, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[0], 1));
  ATON_STRENG_CTRL_SET(4, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[1], 1));
  ATON_STRENG_CTRL_SET(5, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[2], 1));
  ATON_STRENG_CTRL_SET(6, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[3], 1));
  ATON_STRENG_CTRL_SET(7, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[4], 1));

  npu_fast_wait_done(41);
  npu_fast_soft_clear();
  SCB_InvalidateDCache_by_Addr(dense, N);
}

/* ============================================================================
 * Scalar baseline advance() vs Helium MVE vectorized advance_mve()
 * ============================================================================ */
static void advance_scalar(const int8_t *current)
{
  count = 0;
  for (unsigned i = 0; i < N; ++i) {
    int v = (int)voltage[i] * 3 / 4 + current[i] + drive[i] + spikes[(i + N - C) % N];
    int fire = v >= 16;
    voltage[i] = fire || v < 0 ? 0 : v;
    if (fire) events[count++] = i;
  }
  clear_vector(spikes);
  for (unsigned e = 0; e < count; ++e) spikes[events[e]] = 1;
}

static inline void mve_step16(unsigned idx, const int8_t *cur_p,
                              int8x16_t prev_s, int8x16_t *next_prev_out,
                              int8x16_t zero, int8x16_t one,
                              uint16_t *ev_buf, unsigned *cnt)
{
  int8x16_t cur_old = vld1q_s8(spikes + idx);
  int8x16_t vol     = vld1q_s8((const int8_t *)(voltage + idx));
  int8x16_t cur     = vld1q_s8(cur_p + idx);
  int8x16_t drv     = vld1q_s8((const int8_t *)(drive + idx));

  /* voltage is in [0, 15], so 3*vol <= 45 fits cleanly in int8_t */
  int8x16_t leak = vshrq_n_s8(vaddq_s8(vaddq_s8(vol, vol), vol), 2);
  /* u is in [-64, 11 + 64 + 18 + 1 = 94], fits cleanly in int8_t */
  int8x16_t u = vaddq_s8(vaddq_s8(leak, cur), vaddq_s8(drv, prev_s));

  mve_pred16_t fire = vcmpgeq_n_s8(u, 16);
  int8x16_t u_pos   = vmaxq_s8(u, zero);
  int8x16_t new_v   = vpselq_s8(zero, u_pos, fire);
  int8x16_t new_s   = vpselq_s8(one, zero, fire);

  vst1q_s8((int8_t *)(voltage + idx), new_v);
  vst1q_s8(spikes + idx, new_s);
  *next_prev_out = cur_old;

  uint32_t mask = (uint32_t)fire & 0xFFFFu;
  if (mask) {
    unsigned c = *cnt;
    while (mask) {
      unsigned bit = (unsigned)__builtin_ctz(mask);
      ev_buf[c++] = (uint16_t)(idx + bit);
      mask &= mask - 1u;
    }
    *cnt = c;
  }
}

static void advance_mve(const int8_t *current)
{
  const int8x16_t zero = vdupq_n_s8(0);
  const int8x16_t one  = vdupq_n_s8(1);

  /* Hold previous population's 64 spikes in 4 Q registers (no modulo, in-place update) */
  int8x16_t p0 = vld1q_s8(spikes + N - C + 0);
  int8x16_t p1 = vld1q_s8(spikes + N - C + 16);
  int8x16_t p2 = vld1q_s8(spikes + N - C + 32);
  int8x16_t p3 = vld1q_s8(spikes + N - C + 48);

  unsigned c = 0;
  for (unsigned base = 0; base < N; base += C) {
    mve_step16(base +  0, current, p0, &p0, zero, one, events, &c);
    mve_step16(base + 16, current, p1, &p1, zero, one, events, &c);
    mve_step16(base + 32, current, p2, &p2, zero, one, events, &c);
    mve_step16(base + 48, current, p3, &p3, zero, one, events, &c);
  }
  count = c;
}

static void reset_state(void)
{
  memset(spikes, 0, N);
  memset(voltage, 0, N);
  count = 0;
}

static void stimulate(uint32_t *rng, unsigned level)
{
  for (unsigned i = 0; i < N; ++i) {
    *rng = *rng * 1664525u + 1013904223u;
    drive[i] = (*rng >> 24) < level ? 18 : 0;
  }
}

/* Experiment A: Micro-architectural breakdown of std NPU vs fast NPU */
static void profile_npu_breakdown(void)
{
  const LL_ATON_RT_EpochBlockItem_t *eb = LL_ATON_EpochBlockItems_network();
  reset_state();
  uint32_t rng = 1234;
  stimulate(&rng, 64);
  for (unsigned i = 0; i < N; ++i) spikes[i] = drive[i] ? 1 : 0;

  NpuBreakdown sb = {0};
  for (unsigned t = 0; t < STEPS + 8; ++t) {
    uint32_t t0 = cycles();
    SCB_CleanDCache_by_Addr(spikes, N);
    uint32_t t1 = cycles();
    eb[0].start_epoch_block(&eb[0], &NN_Instance_network);
    uint32_t t2 = cycles();
    LL_Streng_Wait(eb[0].wait_mask);
    uint32_t t3 = cycles();
    eb[0].end_epoch_block(&eb[0], &NN_Instance_network);
    uint32_t t4 = cycles();
    SCB_InvalidateDCache_by_Addr(dense, N);
    uint32_t t5 = cycles();
    if (t >= 8) {
      sb.clean    += t1 - t0;
      sb.start_eb += t2 - t1;
      sb.hw_wait  += t3 - t2;
      sb.end_eb   += t4 - t3;
      sb.inval    += t5 - t4;
    }
  }
  report.std_brk = sb;

  /* Verify and profile fast NPU breakdown */
  memcpy(dense_ref, dense, N);
  npu_fast_arm();
  FastBreakdown fb = {0};
  for (unsigned t = 0; t < STEPS + 8; ++t) {
    uint32_t t0 = cycles();
    SCB_CleanDCache_by_Addr(spikes, N);
    __DSB();
    uint32_t t1 = cycles();
    ATON_STRENG_CTRL_SET(kStrengOut, ATON_STRENG_CTRL_SET_EN(saved_streng_out_ctrl, 1));
    ATON_CONVACC_CTRL_SET(0, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[0], 1));
    ATON_CONVACC_CTRL_SET(1, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[1], 1));
    ATON_CONVACC_CTRL_SET(2, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[2], 1));
    ATON_CONVACC_CTRL_SET(3, ATON_CONVACC_CTRL_SET_EN(saved_conv_ctrl[3], 1));
    ATON_ARITH_CTRL_SET(0, ATON_ARITH_CTRL_SET_EN(saved_arith_ctrl, 1));
    ATON_STRENG_CTRL_SET(2, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[0], 1));
    ATON_STRENG_CTRL_SET(4, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[1], 1));
    ATON_STRENG_CTRL_SET(5, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[2], 1));
    ATON_STRENG_CTRL_SET(6, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[3], 1));
    ATON_STRENG_CTRL_SET(7, ATON_STRENG_CTRL_SET_EN(saved_streng_in_ctrl[4], 1));
    uint32_t t2 = cycles();
    npu_fast_wait_done(42);
    uint32_t t3 = cycles();
    npu_fast_soft_clear();
    uint32_t t4 = cycles();
    SCB_InvalidateDCache_by_Addr(dense, N);
    uint32_t t5 = cycles();
    if (memcmp(dense, dense_ref, N)) fail(60 + t);
    if (t >= 8) {
      fb.clean    += t1 - t0;
      fb.trigger  += t2 - t1;
      fb.hw_wait  += t3 - t2;
      fb.soft_clr += t4 - t3;
      fb.inval    += t5 - t4;
    }
  }
  report.fast_brk = fb;
  npu_fast_disarm();
}

/* Scratch buffers to cross-check advance_scalar vs advance_mve bit-for-bit */
static uint8_t voltage_chk[N];
static int8_t spikes_chk[N];
static uint16_t events_chk[N];
static uint8_t v_mve[N];
static int8_t s_mve[N];

/* Experiment B: 9-level sweep comparing cpu, npu_std, npu_fast, advance_scalar, advance_mve */
static void sweep(unsigned level, volatile Row *row)
{
  reset_state();
  uint32_t rng = 657;
  Row st = {0};

  /* Pass 1: time cpu vs npu_std + advance_scalar, and verify cpu == npu_std */
  for (unsigned t = 0; t < STEPS + 8; ++t) {
    stimulate(&rng, level);
    unsigned active = count;
    uint32_t t0 = cycles();
    cpu_synapse();
    uint32_t t1 = cycles();
    npu_std();
    uint32_t t2 = cycles();
    if (memcmp(sparse, dense, N)) fail(100 + t);
    uint32_t t3 = cycles();
    advance_scalar(dense);
    uint32_t t4 = cycles();
    if (t >= 8) {
      st.events     += active;
      st.cpu        += t1 - t0;
      st.npu_std    += t2 - t1;
      st.adv_scalar += t4 - t3;
    }
  }

  /* Pass 2: same seed, time npu_fast + advance_mve, and verify bit-exact match */
  reset_state();
  rng = 657;
  npu_fast_arm();
  for (unsigned t = 0; t < STEPS + 8; ++t) {
    stimulate(&rng, level);
    cpu_synapse();
    uint32_t t0 = cycles();
    npu_fast();
    uint32_t t1 = cycles();
    if (memcmp(sparse, dense, N)) fail(200 + t);

    /* Snapshot before advance to cross-check scalar vs MVE on identical state */
    memcpy(voltage_chk, voltage, N);
    memcpy(spikes_chk, spikes, N);
    uint32_t t2 = cycles();
    advance_mve(dense);
    uint32_t t3 = cycles();

    /* Verify advance_mve against advance_scalar on first 10 steps of each level */
    if (t < 10) {
      unsigned mve_cnt = count;
      memcpy(events_chk, events, mve_cnt * sizeof(uint16_t));
      memcpy(v_mve, voltage, N);
      memcpy(s_mve, spikes, N);

      memcpy(voltage, voltage_chk, N);
      memcpy(spikes, spikes_chk, N);
      advance_scalar(dense);
      if (count != mve_cnt ||
          memcmp(voltage, v_mve, N) ||
          memcmp(spikes, s_mve, N) ||
          memcmp(events, events_chk, mve_cnt * sizeof(uint16_t)))
        fail(300 + t);
    }
    if (t >= 8) {
      st.npu_fast += t1 - t0;
      st.adv_mve  += t3 - t2;
    }
  }
  npu_fast_disarm();
  *row = st;
}

static uint32_t trace[128];
static void replay(unsigned policy, unsigned thresh)
{
  static const unsigned schedule[] = {2, 96, 12, 192, 0, 40, 24, 128};
  int use_fast = (policy >= 3);
  unsigned mode = policy % 3; /* 0=CPU, 1=NPU, 2=hybrid */

  reset_state();
  if (use_fast && mode != 0) npu_fast_arm();

  uint32_t rng = 658, elapsed = 0, used = 0, hash = 2166136261u;
  for (unsigned t = 0; t < 128; ++t) {
    stimulate(&rng, schedule[t / 16]);
    uint32_t a = cycles();
    if (mode == 0 || (mode == 2 && count < thresh)) {
      cpu_synapse();
      if (use_fast) advance_mve(sparse);
      else          advance_scalar(sparse);
      ++used;
    } else {
      if (use_fast) {
        npu_fast();
        advance_mve(dense);
      } else {
        npu_std();
        advance_scalar(dense);
      }
    }
    elapsed += cycles() - a;
    for (unsigned i = 0; i < N; ++i)
      hash = (hash ^ (uint32_t)(voltage[i] + 16 * spikes[i])) * 16777619u;
    if (policy == 0) trace[t] = hash;
    else if (trace[t] != hash) fail(400 + policy * 128 + t);
  }

  if (use_fast && mode != 0) npu_fast_disarm();

  report.elapsed[policy]   = elapsed;
  report.cpu_steps[policy] = used;
  report.signature[policy] = hash;
}

void probe(void)
{
  SCB_DisableDCache();
  report.stage = 1;
  report.hz = SystemCoreClock;
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

  __HAL_RCC_RAMCFG_CLK_ENABLE();
  RCC->MEMENR |= RCC_MEMENR_AXISRAM4EN | RCC_MEMENR_AXISRAM5EN;
  RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM5_AXI->CR &= ~RAMCFG_CR_SRAMSD;

  __HAL_RCC_NPU_CLK_ENABLE();
  __HAL_RCC_NPU_FORCE_RESET();
  __HAL_RCC_NPU_RELEASE_RESET();
  RIMC_MasterConfig_t m = {.MasterCID = RIF_CID_1, .SecPriv = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV};
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_NPU, &m);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_NPU, RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);

  memcpy((void *)0x342e0000, packed, sizeof packed);
  __DSB();
  SCB_EnableDCache();

  LL_ATON_RT_RuntimeInit();
  LL_ATON_RT_Init_Network(&NN_Instance_network);
  if (LL_ATON_Set_User_Input_Buffer_network(0, spikes, N) != LL_ATON_User_IO_NOERROR ||
      LL_ATON_Set_User_Output_Buffer_network(0, dense, N) != LL_ATON_User_IO_NOERROR)
    fail(1);

  report.stage = 2;
  profile_npu_breakdown();

  report.stage = 3;
  for (unsigned i = 0; i < sizeof levels / sizeof levels[0]; ++i) {
    sweep(levels[i], &report.stats[i]);
    report.rows = i + 1;
  }

  /* Compute crossover event count for npu_fast from sweep row 0 (0% events) and row 5 (~11% events) */
  uint32_t c_zero = report.stats[0].cpu / STEPS;
  uint32_t c_fast = report.stats[5].npu_fast / STEPS;
  uint32_t c_hi   = report.stats[5].cpu / STEPS;
  uint32_t ev_hi  = report.stats[5].events / STEPS;
  uint32_t fast_th = 100;
  if (c_fast > c_zero && c_hi > c_zero && ev_hi > 0) {
    fast_th = (uint32_t)(((uint64_t)(c_fast - c_zero) * ev_hi) / (c_hi - c_zero));
  }
  report.fast_thresh = fast_th;

  report.stage = 4;
  replay(0, 470);
  replay(1, 470);
  replay(2, 470);
  replay(3, fast_th);
  replay(4, fast_th);
  replay(5, fast_th);

  LL_ATON_RT_DeInit_Network(&NN_Instance_network);
  LL_ATON_RT_RuntimeDeInit();
  SCB_DisableDCache();
  report.stage = 5;
}
