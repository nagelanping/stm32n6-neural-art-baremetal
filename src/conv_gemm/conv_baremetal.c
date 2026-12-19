/* NUCLEO-N657X0-Q: signed X[M,K] W[N,K]^T via one to four CONV_ACC_V2s.
 * No generated network, parameter blob, ARITH unit or intermediate SRAM sums.
 * AXISRAM2: cacheable CPU matrices. AXISRAM4/5: non-cacheable NPU tensors.
 */
#include "main.h"
#include "ll_aton.h"
#include "ll_aton_runtime.h"
#include "ATON.h"
#include <arm_mve.h>
#include <stdint.h>
#include <string.h>

enum { B = 16, MAX_M = 64, MAX_K = 64, MAX_N = 64, WARMUP = 8, RUNS = 64 };
typedef struct { unsigned h, width, k, n, shift; } Shape;
static const Shape shapes[] = {
  {8, 8, 64, 64, 9}, {4, 4, 64, 64, 9},
  {8, 8, 16, 64, 8}, {4, 6, 37, 29, 9},
};
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))
static inline unsigned blocks(unsigned c) { return (c + B - 1) / B; }

/* Wp[ceil(N/16)][ceil(K/16)][16 output lanes][16 input lanes].
 * Pad only the tail of each dimension. Inputs and destinations must not alias. */
void pack_weight_int8(int8_t *dst, const int8_t *W, unsigned out_c, unsigned in_c)
{
  unsigned kb = blocks(in_c);
  memset(dst, 0, blocks(out_c) * kb * B * B);
  for (unsigned n = 0; n < out_c; ++n)
    for (unsigned k = 0; k < in_c; ++k)
      dst[((n / B * kb + k / B) * B + n % B) * B + k % B] = W[n * in_c + k];
}

/* Explicit planar M16 stream: Ap[ceil(C/16)][H][W_dim][16].
 * Unlike canonical NHWC DMA (batch_offset=C), each pixel step here is 16. */
static inline unsigned act_index(unsigned m, unsigned M, unsigned c)
{
  return (c / B * M + m) * B + c % B;
}

void pack_act_int8(int8_t *dst, const int8_t *X, unsigned H, unsigned W_dim, unsigned C)
{
  unsigned M = H * W_dim;
  memset(dst, 0, blocks(C) * M * B);
  for (unsigned m = 0; m < M; ++m)
    for (unsigned c = 0; c < C; ++c)
      dst[act_index(m, M, c)] = X[m * C + c];
}

void unpack_act_int8(int8_t *dst, const int8_t *src, unsigned H, unsigned W_dim, unsigned C)
{
  unsigned M = H * W_dim;
  for (unsigned m = 0; m < M; ++m)
    for (unsigned c = 0; c < C; ++c)
      dst[m * C + c] = src[act_index(m, M, c)];
}

static int8_t *const xp = (int8_t *)0x34270000UL;
static int8_t *const yp = (int8_t *)0x34271000UL;
static int8_t *const wp = (int8_t *)0x342e0000UL;
_Static_assert(MAX_M * MAX_K <= 4096 && MAX_K <= 4 * B, "Review SRAM and CONV lanes");
static _Alignas(32) int8_t x[MAX_M * MAX_K], w[MAX_N * MAX_K];
static _Alignas(32) int8_t ref[MAX_M * MAX_N], got[MAX_M * MAX_N];

enum { SCALAR, MVE, STANDARD, FAST, METHODS };
typedef struct {
  uint32_t cpu, npu, ram, m, k, n, shift;
  uint32_t ticks[METHODS], crc[METHODS], errors[METHODS];
  uint32_t changed_crc, changed_errors, low, high;
} Result;
typedef struct {
  uint32_t magic, stage, error, row, method, iteration, running;
  uint32_t warmup, runs;
  Result rows[2 * COUNT(shapes)];
} Report;
volatile Report report __attribute__((aligned(32)));

static inline uint32_t cycles(void)
{
  __asm volatile("" ::: "memory");
  __DSB();
  uint32_t c = DWT->CYCCNT;
  __asm volatile("" ::: "memory");
  return c;
}

static void __attribute__((noreturn)) finish(unsigned error)
{
  SCB_DisableDCache();
  report.error = error;
  report.stage = error ? 0xdead : 0x600d;
  __DSB();
  for (;;) __NOP(); /* Keep the SRAM debug path awake for HOTPLUG. */
}
#define CHECK(cond) do { if (!(cond)) finish(__LINE__); } while (0)

static void generate(int8_t *p, unsigned count, uint32_t state)
{
  while (count--) {
    state = state * 1664525u + 1013904223u;
    *p++ = (int)(state >> 24) - 128;
  }
}

static uint32_t crc32(const int8_t *data, unsigned len)
{
  uint32_t crc = ~0u;
  while (len--) {
    crc ^= (uint8_t)*data++;
    for (unsigned i = 0; i < 8; ++i)
      crc = (crc >> 1) ^ (0xedb88320u & -(crc & 1u));
  }
  return ~crc;
}

static unsigned differences(unsigned len)
{
  unsigned errors = 0;
  for (unsigned i = 0; i < len; ++i) errors += got[i] != ref[i];
  return errors;
}

/* Force a real scalar baseline even when the translation unit uses -O3. */
static void __attribute__((noinline, optimize("no-tree-vectorize"))) scalar(const Shape *s)
{
  for (unsigned m = 0; m < s->h * s->width; ++m)
    for (unsigned n = 0; n < s->n; ++n) {
      int32_t acc = 0;
      for (unsigned k = 0; k < s->k; ++k)
        acc += x[m * s->k + k] * w[n * s->k + k];
      ref[m * s->n + n] = __SSAT(acc >> s->shift, 8);
    }
}

static void __attribute__((noinline)) helium(const Shape *s)
{
  for (unsigned m = 0; m < s->h * s->width; ++m) {
    const int8_t *a = x + m * s->k;
    for (unsigned n = 0; n < s->n; ++n) {
      const int8_t *b = w + n * s->k;
      int32_t acc = 0;
      unsigned k = 0;
      for (; k + 16 <= s->k; k += 16)
        acc = vmladavaq_s8(acc, vld1q_s8(a + k), vld1q_s8(b + k));
      if (k < s->k) {
        mve_pred16_t p = vctp8q(s->k - k);
        acc = vmladavaq_s8(acc, vldrbq_z_s8(a + k, p), vldrbq_z_s8(b + k, p));
      }
      got[m * s->n + n] = __SSAT(acc >> s->shift, 8);
    }
  }
}

/* Port 0: one input plane per CA. Port 1: broadcast the same weight DMA.
 * Port 2: previous CA's raw sum, including the first frame. */
#define ROUTE(dst, id, port, src, sid) { \
  LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, dst, id, port), \
  LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, src, sid, 0), \
  LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 }
#define INPUTS(i, se) ROUTE(CONVACC, i, 0, STRENG, se), ROUTE(CONVACC, i, 1, STRENG, 2)
static const LL_Switch_InitTypeDef inputs[] = {
  INPUTS(0, 5),
  INPUTS(1, 7), ROUTE(CONVACC, 1, 2, CONVACC, 0),
  INPUTS(2, 4), ROUTE(CONVACC, 2, 2, CONVACC, 1),
  INPUTS(3, 6), ROUTE(CONVACC, 3, 2, CONVACC, 2),
};
static const LL_Switch_InitTypeDef outputs[] = {
  ROUTE(STRENG, 9, 0, CONVACC, 0), ROUTE(STRENG, 9, 0, CONVACC, 1),
  ROUTE(STRENG, 9, 0, CONVACC, 2), ROUTE(STRENG, 9, 0, CONVACC, 3),
};
static const unsigned feature_se[] = {5, 7, 4, 6};
static LL_Switch_InitTypeDef routes[12];
static LL_ATON_EnableUnits_InitTypeDef units[10];
static unsigned lanes, nroutes, nunits;

/* Build the static topology once per shape, not per standard launch. */
static void plan(const Shape *s)
{
  CHECK(s->width && s->h && s->h <= MAX_M / s->width && s->k && s->k <= MAX_K &&
        s->n && s->n <= MAX_N && s->shift < 31);
  lanes = blocks(s->k);
  nroutes = 3 * lanes;
  memcpy(routes, inputs, (nroutes - 1) * sizeof(*inputs));
  routes[nroutes - 1] = outputs[lanes - 1];
  nunits = 0;
  units[nunits++] = (LL_ATON_EnableUnits_InitTypeDef){{STRENG, 9}};
  for (unsigned i = 0; i < lanes; ++i)
    units[nunits++] = (LL_ATON_EnableUnits_InitTypeDef){{CONVACC, i}};
  units[nunits++] = (LL_ATON_EnableUnits_InitTypeDef){{STRENG, 2}};
  for (unsigned i = 0; i < lanes; ++i)
    units[nunits++] = (LL_ATON_EnableUnits_InitTypeDef){{STRENG, feature_se[i]}};
}

static void configure(const Shape *s)
{
  unsigned frames = blocks(s->n), plane = s->h * s->width * B;
  unsigned weight_bytes = lanes * frames * B * B;
  LL_Streng_TensorInitTypeDef weights = {
    .addr_base = {(unsigned char *)wp}, .raw = 1, .continuous = 1,
    .offset_end = weight_bytes, .offset_limit = weight_bytes + 64,
    .frame_tot_cnt = 1, .nbits_in = 8, .nbits_out = 8,
  };
  CHECK(LL_Streng_TensorInit(2, &weights, 1) == LL_ATON_OK);
  LL_Streng_TensorInitTypeDef features = {
    .addr_base = {(unsigned char *)xp}, .offset_limit = lanes * plane + 8,
    .fwidth = s->width, .fheight = s->h, .batch_depth = B, .batch_offset = B,
    .frame_offset = B, .frame_loop_cnt = 1, .loop_offset = 0, /* replay X for each N block */
    .frame_tot_cnt = frames, .nbits_in = 8, .nbits_out = 8,
  };
  for (unsigned i = 0; i < lanes; ++i) {
    unsigned last = i + 1 == lanes;
    LL_Convacc_InitTypeDef ca = {
      .simd = 1, .deepmode = 0, .fsub = 0, .zfbias = 0, .inbytes_f = 1,
      .accumulate = i != 0, .accumulate_first = i != 0,
      .kfilt_tot = lanes * B, .kfilt_first = i * B, .kfilt_last = (i + 1) * B - 1,
      .shift_a = 0, .raw_o = !last, .outbytes_o = last ? 1 : 3,
      .rounding_o = 0, .round_mode_o = 0, .saturation_o = last,
      .shift_o = last ? s->shift : 0,
      .fWidth = s->width, .fHeight = s->h, .kernelWidth = 1, .kernelHeight = 1,
      .nKernels = B, .batchDepth = B, .hstride = 1, .vstride = 1,
      .right_crop = s->width - 1, .bot_crop = s->h - 1,
    };
    CHECK(LL_Convacc_Init(i, &ca) == LL_ATON_OK);
    features.offset_start = i * plane;
    CHECK(LL_Streng_TensorInit(feature_se[i], &features, 1) == LL_ATON_OK);
  }
  LL_Streng_TensorInitTypeDef output = {
    .dir = 1, .addr_base = {(unsigned char *)yp}, .offset_limit = frames * plane + 8,
    .fwidth = s->width, .fheight = s->h, .batch_depth = B, .batch_offset = B,
    .frame_offset = plane, .frame_loop_cnt = frames, .loop_offset = frames * plane,
    .frame_tot_cnt = frames, .nbits_in = 8, .nbits_out = 8,
  };
  CHECK(LL_Streng_TensorInit(9, &output, 1) == LL_ATON_OK);
  CHECK(LL_Switch_Init(routes, nroutes) == LL_ATON_OK);
}

static void teardown(void)
{
  CHECK(LL_Switch_Deinit(routes, nroutes) == LL_ATON_OK);
  CHECK(LL_ATON_DisableUnits_Init(units, nunits) == LL_ATON_OK);
}

static void wait_output(void)
{
  uint32_t start = cycles();
  while (ATON_STRENG_CTRL_GET(9) & ATON_STRENG_CTRL_RUNNING_MASK) {
    if (cycles() - start > 6000000u) {
      report.running = ATON_STRENG_CTRL_GET(9);
      finish(__LINE__);
    }
  }
}

/* Do not use ATON_DISABLE_CLR here: it replaces the configured CTRL with DT. */
static uint32_t out_ctrl, weight_ctrl, ca_ctrl[4], feature_ctrl[4];
static void snapshot(void)
{
  out_ctrl = ATON_STRENG_CTRL_GET(9);
  weight_ctrl = ATON_STRENG_CTRL_GET(2);
  for (unsigned i = 0; i < lanes; ++i) {
    ca_ctrl[i] = ATON_CONVACC_CTRL_GET(i);
    feature_ctrl[i] = ATON_STRENG_CTRL_GET(feature_se[i]);
  }
}

static inline void trigger(uint32_t se_bit, uint32_t ca_bit)
{
  ATON_STRENG_CTRL_SET(9, out_ctrl | se_bit);
  for (unsigned i = 0; i < lanes; ++i) ATON_CONVACC_CTRL_SET(i, ca_ctrl[i] | ca_bit);
  ATON_STRENG_CTRL_SET(2, weight_ctrl | se_bit);
  for (unsigned i = 0; i < lanes; ++i)
    ATON_STRENG_CTRL_SET(feature_se[i], feature_ctrl[i] | se_bit);
}

static void fast(void)
{
  trigger(ATON_STRENG_CTRL_EN_MASK, ATON_CONVACC_CTRL_EN_MASK);
  wait_output();
  trigger(ATON_STRENG_CTRL_CLR_MASK, ATON_CONVACC_CTRL_CLR_MASK);
}

static void benchmark(const Shape *s, volatile Result *r)
{
  plan(s);
  unsigned m = s->h * s->width, len = m * s->n, packed_len = m * blocks(s->n) * B;
  r->cpu = HAL_RCC_GetCpuClockFreq();
  r->npu = HAL_RCC_GetNPUClockFreq();
  r->ram = HAL_RCC_GetNPURAMSClockFreq();
  r->m = m; r->k = s->k; r->n = s->n; r->shift = s->shift;
  generate(x, m * s->k, 0x13579bdfu);
  generate(w, s->n * s->k, 0x2468ace0u);
  pack_act_int8(xp, x, s->h, s->width, s->k);
  pack_weight_int8(wp, w, s->n, s->k);

  for (unsigned method = 0; method < METHODS; ++method) {
    report.method = method;
    if (method == FAST) {
      configure(s);
      snapshot();
    }
    uint32_t total = 0, errors = 0;
    for (unsigned i = 0; i < WARMUP + RUNS; ++i) {
      report.iteration = i;
      if (method >= STANDARD) memset(yp, 0xa5 ^ i, packed_len);
      uint32_t t = cycles();
      switch (method) {
        case SCALAR: scalar(s); break;
        case MVE: helium(s); break;
        case STANDARD:
          configure(s);
          CHECK(LL_ATON_EnableUnits_Init(units, nunits) == LL_ATON_OK);
          wait_output();
          teardown();
          break;
        case FAST: fast(); break;
      }
      uint32_t elapsed = cycles() - t;
      if (i >= WARMUP) total += elapsed;
      if (method >= STANDARD) unpack_act_int8(got, yp, s->h, s->width, s->n);
      if (method != SCALAR) errors += differences(len);
    }
    r->ticks[method] = total;
    r->errors[method] = errors;
    r->crc[method] = crc32(method == SCALAR ? ref : got, len);
    if (method == SCALAR) {
      for (unsigned i = 0; i < len; ++i) {
        r->low += ref[i] == -128;
        r->high += ref[i] == 127;
      }
    }
  }
  /* Same topology and addresses, new weights: a stale result cannot pass. */
  generate(w, s->n * s->k, 0xdeadbeefu);
  pack_weight_int8(wp, w, s->n, s->k);
  scalar(s);
  __DSB();
  fast();
  __DSB();
  unpack_act_int8(got, yp, s->h, s->width, s->n);
  r->changed_crc = crc32(got, len);
  r->changed_errors = differences(len);
  teardown();
}

static void init_hardware(void)
{
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  __HAL_RCC_RAMCFG_CLK_ENABLE();
  RCC->MEMENR |= RCC_MEMENR_AXISRAM4EN | RCC_MEMENR_AXISRAM5EN;
  RAMCFG_SRAM4_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  RAMCFG_SRAM5_AXI->CR &= ~RAMCFG_CR_SRAMSD;
  __HAL_RCC_NPU_CLK_ENABLE();
  __HAL_RCC_NPU_FORCE_RESET();
  __HAL_RCC_NPU_RELEASE_RESET();
  RIMC_MasterConfig_t master = {
    .MasterCID = RIF_CID_1, .SecPriv = RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV,
  };
  HAL_RIF_RIMC_ConfigMasterAttributes(RIF_MASTER_INDEX_NPU, &master);
  HAL_RIF_RISC_SetSlaveSecureAttributes(RIF_RISC_PERIPH_INDEX_NPU,
                                        RIF_ATTRIBUTE_SEC | RIF_ATTRIBUTE_PRIV);
  HAL_MPU_Disable();
  MPU_Attributes_InitTypeDef attr = {
    .Number = MPU_ATTRIBUTES_NUMBER0, .Attributes = INNER_OUTER(MPU_NOT_CACHEABLE),
  };
  HAL_MPU_ConfigMemoryAttributes(&attr);
  MPU_Region_InitTypeDef region = {
    .Enable = MPU_REGION_ENABLE, .Number = MPU_REGION_NUMBER0,
    .AttributesIndex = MPU_ATTRIBUTES_NUMBER0,
    .BaseAddress = 0x34270000UL, .LimitAddress = 0x3434ffffUL,
    .AccessPermission = MPU_REGION_ALL_RW, .IsShareable = MPU_ACCESS_NOT_SHAREABLE,
    .DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE,
    .DisablePrivExec = MPU_PRIV_INSTRUCTION_ACCESS_DISABLE,
  };
  HAL_MPU_ConfigRegion(&region);
  HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
  __DSB();
  __ISB();
  SCB_EnableDCache();
  LL_ATON_RT_RuntimeInit();
}

/* VOS1 is set by SystemClock_Config. Leave IC1 and IC2 at 600/400 MHz. */
static void boost(void)
{
  RCC_OscInitTypeDef osc = {
    .OscillatorType = RCC_OSCILLATORTYPE_NONE,
    .PLL1.PLLState = RCC_PLL_NONE, .PLL3.PLLState = RCC_PLL_NONE, .PLL4.PLLState = RCC_PLL_NONE,
    .PLL2 = {.PLLState = RCC_PLL_ON, .PLLSource = RCC_PLLSOURCE_HSI,
             .PLLM = 4, .PLLN = 50, .PLLP1 = 1, .PLLP2 = 1},
  };
  CHECK(HAL_RCC_OscConfig(&osc) == HAL_OK);
  RCC_ClkInitTypeDef clk = {
    .ClockType = RCC_CLOCKTYPE_SYSCLK, .SYSCLKSource = RCC_SYSCLKSOURCE_IC2_IC6_IC11,
    .IC2Selection = {.ClockSelection = RCC_ICCLKSOURCE_PLL1, .ClockDivider = 3},
    .IC6Selection = {.ClockSelection = RCC_ICCLKSOURCE_PLL2, .ClockDivider = 1},
    .IC11Selection = {.ClockSelection = RCC_ICCLKSOURCE_PLL1, .ClockDivider = 2},
  };
  CHECK(HAL_RCC_ClockConfig(&clk) == HAL_OK);
}

void probe(void)
{
  SCB_DisableDCache();
  memset((void *)&report, 0, sizeof report);
  report.magic = 0x43415632;
  report.warmup = WARMUP;
  report.runs = RUNS;
  report.stage = 1;
  init_hardware();
  unsigned errors = 0;
  for (unsigned clock = 0; clock < 2; ++clock) {
    if (clock) boost();
    report.stage = 2 + clock;
    for (unsigned i = 0; i < COUNT(shapes); ++i) {
      report.row = clock * COUNT(shapes) + i;
      volatile Result *r = &report.rows[report.row];
      benchmark(&shapes[i], r);
      for (unsigned j = MVE; j < METHODS; ++j) errors += r->errors[j];
      errors += r->changed_errors;
    }
  }
  CHECK(!errors);
  finish(0);
}
