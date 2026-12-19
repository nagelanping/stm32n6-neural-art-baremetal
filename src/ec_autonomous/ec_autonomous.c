/* STM32N657: Phase 3 recurrent graph with a native, unrolled EC program.
 * No generated model, command stream, relocation table or software epochs. */
#include <stdint.h>
#define COUNT(a) (sizeof(a) / sizeof((a)[0]))
enum { B = 16, C = 64, SIZE = C*C, STEPS = 16, WARMUP = 8, RUNS = 64 };
static int8_t *const vs = (int8_t *)0x34220000UL;
static int8_t *const ss = (int8_t *)0x34290000UL;
static const unsigned feature_se[] = {5, 7, 4, 6};
static uint32_t se_ctrl[10], ca_ctrl[4], ar_ctrl[3];

/* EC unit = 4 KiB page relative to ATON_BASE, NOT the LL unit enum or
 * clock index. Register numbers count 32-bit words within the page. */
enum { SE = 5, CA = 15, AR = 23, CTRL = 0, ADDR = 2, EN = 1, CLR = 2 };
enum { STEP_WORDS = (7 + 2*16)*2 + 2*3, BLOB_WORDS = 2 + STEPS*STEP_WORDS + 1 };

static void ec_write(uint32_t **pc, unsigned unit, unsigned reg, uint32_t value)
{
  *(*pc)++ = (unit << 26) | (reg << 16) | (31u << 10); /* [0:31], op 0 */
  *(*pc)++ = value;
}

static void ec_poll(uint32_t **pc, unsigned unit)
{
  /* [lsb:msb] = [31:31]; compare extracted RUNNING with zero. */
  *(*pc)++ = (unit << 26) | (CTRL << 16) | (31u << 10) | (31u << 5) | 4u;
  *(*pc)++ = 100u; /* Poll timer, separate from the M55 watchdog */
  *(*pc)++ = 0;
}

static void ec_stop(uint32_t **pc)
{
  *(*pc)++ = 31u; /* label 0 */
}

static void ec_trigger(uint32_t **pc, uint32_t bit)
{
  ec_write(pc, SE+9, CTRL, se_ctrl[9] | bit);
  ec_write(pc, SE+8, CTRL, se_ctrl[8] | bit);
  for (int i = 2; i >= 0; --i) ec_write(pc, AR+i, CTRL, ar_ctrl[i] | bit);
  ec_write(pc, SE, CTRL, se_ctrl[0] | bit);
  ec_write(pc, SE+1, CTRL, se_ctrl[1] | bit);
  for (int i = 3; i >= 0; --i) ec_write(pc, CA+i, CTRL, ca_ctrl[i] | bit);
  ec_write(pc, SE+2, CTRL, se_ctrl[2] | bit);
  for (unsigned i = 0; i < COUNT(feature_se); ++i) {
    unsigned id = feature_se[i];
    ec_write(pc, SE+id, CTRL, se_ctrl[id] | bit);
  }
}

static unsigned build_blob(uint32_t *blob)
{
  uint32_t *pc = blob + 2;
  for (unsigned t = 0; t < STEPS; ++t) {
    unsigned src = (t & 1)*SIZE, dst = src ^ SIZE;
    for (unsigned i = 0; i < COUNT(feature_se); ++i)
      ec_write(&pc, SE+feature_se[i], ADDR, (uintptr_t)(ss+src+i*C*B));
    ec_write(&pc, SE, ADDR, (uintptr_t)(vs+src));
    ec_write(&pc, SE+8, ADDR, (uintptr_t)(ss+dst));
    ec_write(&pc, SE+9, ADDR, (uintptr_t)(vs+dst));
    ec_trigger(&pc, EN);
    ec_poll(&pc, SE+8);
    ec_poll(&pc, SE+9);
    ec_trigger(&pc, CLR);
  }
  ec_stop(&pc);
  blob[0] = 0xca057a7au;
  blob[1] = pc - blob - 2;
  return pc - blob;
}

#ifdef EC_HOST
/* Encoding preflight only: snapshots are zero until taken on the target.
 * cc -DEC_HOST ec_autonomous.c -o /tmp/emit && /tmp/emit > /tmp/test.blob */
#include <stdio.h>
int main(void)
{
  uint32_t blob[BLOB_WORDS];
  return build_blob(blob) != BLOB_WORDS || fwrite(blob, sizeof blob, 1, stdout) != 1;
}
#else
/* Board code */
#include "main.h"
#include "ll_aton.h"
#include "ll_aton_runtime.h"
#include "ATON.h"
#include <arm_mve.h>
#include <string.h>

_Static_assert(ATON_STRENG_BASE(0)-ATON_BASE == SE*4096 &&
               ATON_CONVACC_BASE(0)-ATON_BASE == CA*4096 &&
               ATON_ARITH_BASE(0)-ATON_BASE == AR*4096 &&
               ATON_STRENG_ADDR_OFFSET == 4*ADDR && ATON_STRENG_CTRL_RUNNING_LSB == 31,
               "Unexpected EC register map");
static uint32_t *const program = (uint32_t *)0x342e8000UL;
static int8_t *const syn = (int8_t *)0x342e4000UL;
static int8_t *const th = (int8_t *)0x342e6000UL;
static _Alignas(32) int8_t w[SIZE], threshold[SIZE];

typedef struct {
  uint32_t cpu, npu, ram, dots;
  uint32_t direct, ec, kick, alone, both, concurrent_cpu, busy_after_cpu;
  uint32_t err_s, err_v, err_cpu, crc_s[2], crc_v[2], crc_cpu;
  uint32_t short_dots, short_both, short_cpu, short_busy;
} Result;
typedef struct {
  uint32_t magic, stage, error, iteration, running, warmup, runs, steps;
  uint32_t addr, bytes, ctrl, irq, bc;
  Result results[2];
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
/* M16: [channel block][row][lane]; W: [N block][K block][N lane][K lane]. */
static inline unsigned pa(unsigned m, unsigned c, unsigned rows)
{
  return (c/B * rows + m)*B + c%B;
}
static inline unsigned pw(unsigned n, unsigned k)
{
  return ((n/B * (C/B) + k/B)*B + n%B)*B + k%B;
}
static void pack(int8_t *dst, const int8_t *src, unsigned rows)
{
  for (unsigned m = 0; m < rows; ++m)
    for (unsigned c = 0; c < C; ++c) dst[pa(m,c,rows)] = src[m*C+c];
}
static void pack_weights(int8_t *dst)
{
  for (unsigned n = 0; n < C; ++n)
    for (unsigned k = 0; k < C; ++k) dst[pw(n,k)] = w[n*C+k];
}
static unsigned compare(const int8_t *packed, const int8_t *cpu, unsigned rows)
{
  unsigned errors = 0;
  for (unsigned m = 0; m < rows; ++m)
    for (unsigned c = 0; c < C; ++c) errors += packed[pa(m,c,rows)] != cpu[m*C+c];
  return errors;
}

#define ROUTE(dst, id, port, src, sid) { \
  LL_Switch_Init_Dest() = ATONN_DSTPORT(STRSWITCH, 0, dst, id, port), \
  LL_Switch_Init_Source(0) = ATONN_SRCPORT(STRSWITCH, 0, src, sid, 0), \
  LL_Switch_Init_Context(0) = 1, LL_Switch_Init_Frames(0) = 0 }
#define INPUTS(i, se) ROUTE(CONVACC, i, 0, STRENG, se), ROUTE(CONVACC, i, 1, STRENG, 2)
static const LL_Switch_InitTypeDef routes[] = {
  INPUTS(0, 5),
  INPUTS(1, 7), ROUTE(CONVACC, 1, 2, CONVACC, 0),
  INPUTS(2, 4), ROUTE(CONVACC, 2, 2, CONVACC, 1),
  INPUTS(3, 6), ROUTE(CONVACC, 3, 2, CONVACC, 2),
};
static const LL_Switch_InitTypeDef lif[] = {
  ROUTE(ARITH, 0, 0, STRENG, 0), ROUTE(ARITH, 0, 1, CONVACC, 3),
  ROUTE(ARITH, 1, 0, ARITH, 0),  ROUTE(ARITH, 1, 1, STRENG, 1),
  ROUTE(ARITH, 2, 0, ARITH, 0),  ROUTE(ARITH, 2, 1, ARITH, 1),
  ROUTE(STRENG, 8, 0, ARITH, 1), ROUTE(STRENG, 9, 0, ARITH, 2),
};

static void configure_lif(LL_Streng_TensorInitTypeDef tensor)
{
  LL_Arithacc_InitTypeDef a = {
    .operation = ARITH_AFFINE, .bcast = ARITH_BCAST_NONE, .scalar = 1, .dualinput = 1,
    .outbytes_x = 1, .outbytes_y = 1, .outbytes_o = 1, .saturation_o = 1,
    .fWidth = 8, .fHeight = 8, .fChannels = C, .batchDepth = B,
    .A_scalar = 3, .B_scalar = 4, .shift_o = 2, .vec_precision = {8,8,8},
  };
  CHECK(LL_Arithacc_Init(0, &a) == LL_ATON_OK);
  a.operation = ARITH_X_GE_Y;
  a.saturation_o = a.shift_o = 0;
  a.A_scalar = a.B_scalar = 1;
  CHECK(LL_Arithacc_Init(1, &a) == LL_ATON_OK);
  a.operation = ARITH_AFFINE;
  a.saturation_o = 1;
  a.B_scalar = -64;
  CHECK(LL_Arithacc_Init(2, &a) == LL_ATON_OK);
  tensor.addr_base.p = (unsigned char *)ss;
  CHECK(LL_Streng_TensorInit(8, &tensor, 1) == LL_ATON_OK);
  tensor.dir = 0;
  tensor.addr_base.p = (unsigned char *)vs;
  CHECK(LL_Streng_TensorInit(0, &tensor, 1) == LL_ATON_OK);
  tensor.addr_base.p = (unsigned char *)th;
  tensor.offset_limit = SIZE + 8;
  CHECK(LL_Streng_TensorInit(1, &tensor, 1) == LL_ATON_OK);
  CHECK(LL_Switch_Init(lif, COUNT(lif)) == LL_ATON_OK);
}

static void configure(void)
{
  const unsigned h = 8, plane = C*B;
  /* Keep LIMITADDR fixed across both ping-pong slots. LIMIT is four frames. */
  unsigned limit = 2*SIZE + 8;
  LL_Streng_TensorInitTypeDef wt = {
    .addr_base = {(unsigned char *)syn}, .raw = 1, .continuous = 1,
    .offset_end = SIZE, .offset_limit = SIZE + 64,
    .frame_tot_cnt = 1, .nbits_in = 8, .nbits_out = 8,
  };
  CHECK(LL_Streng_TensorInit(2, &wt, 1) == LL_ATON_OK);
  LL_Streng_TensorInitTypeDef tensor = {
    .addr_base = {(unsigned char *)ss}, .offset_limit = limit,
    .fwidth = 8, .fheight = h, .batch_depth = B, .batch_offset = B,
    .frame_offset = B, .frame_loop_cnt = 1, .loop_offset = 0, /* replay for four N blocks */
    .frame_tot_cnt = 4, .nbits_in = 8, .nbits_out = 8,
  };
  for (unsigned i = 0; i < 4; ++i) {
    unsigned last = i == 3;
    LL_Convacc_InitTypeDef ca = {
      .simd = 1, .inbytes_f = 1, .accumulate = i != 0, .accumulate_first = i != 0,
      .kfilt_tot = C, .kfilt_first = i*B, .kfilt_last = (i+1)*B - 1,
      .raw_o = !last, .outbytes_o = last ? 1 : 3, .saturation_o = last,
      .shift_o = last ? 2 : 0, .fWidth = 8, .fHeight = h,
      .kernelWidth = 1, .kernelHeight = 1, .nKernels = B, .batchDepth = B,
      .hstride = 1, .vstride = 1, .right_crop = 7, .bot_crop = h-1,
    };
    CHECK(LL_Convacc_Init(i, &ca) == LL_ATON_OK);
    tensor.offset_start = i*plane;
    CHECK(LL_Streng_TensorInit(feature_se[i], &tensor, 1) == LL_ATON_OK);
  }
  tensor.dir = 1;
  tensor.addr_base.p = (unsigned char *)vs;
  tensor.offset_start = 0;
  tensor.frame_offset = plane;
  tensor.frame_loop_cnt = 4;
  tensor.loop_offset = 4*plane;
  CHECK(LL_Streng_TensorInit(9, &tensor, 1) == LL_ATON_OK);
  CHECK(LL_Switch_Init(routes, COUNT(routes)) == LL_ATON_OK);
  configure_lif(tensor);

  for (unsigned i = 0; i < 3; ++i) ar_ctrl[i] = ATON_ARITH_CTRL_GET(i);
  se_ctrl[8] = ATON_STRENG_CTRL_GET(8);
  se_ctrl[0] = ATON_STRENG_CTRL_GET(0);
  se_ctrl[1] = ATON_STRENG_CTRL_GET(1);
  se_ctrl[9] = ATON_STRENG_CTRL_GET(9);
  se_ctrl[2] = ATON_STRENG_CTRL_GET(2);
  for (unsigned i = 0; i < 4; ++i) {
    ca_ctrl[i] = ATON_CONVACC_CTRL_GET(i);
    se_ctrl[feature_se[i]] = ATON_STRENG_CTRL_GET(feature_se[i]);
  }
}
static inline void trigger(uint32_t se, uint32_t ca, uint32_t ar)
{
  ATON_STRENG_CTRL_SET(9, se_ctrl[9] | se);
  ATON_STRENG_CTRL_SET(8, se_ctrl[8] | se);
  for (int i = 2; i >= 0; --i) ATON_ARITH_CTRL_SET(i, ar_ctrl[i] | ar);
  ATON_STRENG_CTRL_SET(0, se_ctrl[0] | se);
  ATON_STRENG_CTRL_SET(1, se_ctrl[1] | se);
  for (int i = 3; i >= 0; --i) ATON_CONVACC_CTRL_SET(i, ca_ctrl[i] | ca);
  ATON_STRENG_CTRL_SET(2, se_ctrl[2] | se);
  for (unsigned i = 0; i < 4; ++i) {
    unsigned id = feature_se[i];
    ATON_STRENG_CTRL_SET(id, se_ctrl[id] | se);
  }
}
static inline void wait_output(void)
{
  uint32_t start = cycles();
  while ((ATON_STRENG_CTRL_GET(9) | ATON_STRENG_CTRL_GET(8)) &
         ATON_STRENG_CTRL_RUNNING_MASK) {
    if (cycles() - start > 6000000u) {
      for (unsigned i = 0; i < 10; ++i)
        if (i != 3 && (ATON_STRENG_CTRL_GET(i) & ATON_STRENG_CTRL_RUNNING_MASK))
          report.running |= 1u << i;
      finish(__LINE__);
    }
  }
}
static inline void fast(void)
{
  trigger(ATON_STRENG_CTRL_EN_MASK, ATON_CONVACC_CTRL_EN_MASK, ATON_ARITH_CTRL_EN_MASK);
  wait_output();
  trigger(ATON_STRENG_CTRL_CLR_MASK, ATON_CONVACC_CTRL_CLR_MASK, ATON_ARITH_CTRL_CLR_MASK);
  __DSB();
}

static inline void select_slots(unsigned src)
{
  unsigned dst = src ^ 1;
  for (unsigned i = 0; i < 4; ++i)
    ATON_STRENG_ADDR_SET(feature_se[i], (uintptr_t)(ss+src*SIZE+i*C*B));
  ATON_STRENG_ADDR_SET(0, (uintptr_t)(vs+src*SIZE));
  ATON_STRENG_ADDR_SET(8, (uintptr_t)(ss+dst*SIZE));
  ATON_STRENG_ADDR_SET(9, (uintptr_t)(vs+dst*SIZE));
}

typedef struct { int8_t s[SIZE], v[SIZE]; } State;
static _Alignas(32) State initial, cpu[2];
/* Last independent EC and concurrent runs at each frequency, in M16 order. */
typedef struct { int8_t s[2*SIZE], v[2*SIZE]; } Capture;
_Alignas(32) Capture captures[2][2];

static void __attribute__((noinline, optimize("no-tree-vectorize")))
scalar(const State *in, State *out)
{
  for (unsigned m = 0; m < C; ++m)
    for (unsigned n = 0; n < C; ++n) {
      unsigned i = m*C+n;
      int sum = 0;
      for (unsigned k = 0; k < C; ++k) sum += in->s[m*C+k]*w[n*C+k];
      int current = __SSAT(sum >> 2, 8);
      int cand = __SSAT((3*in->v[i] + 4*current) >> 2, 8);
      out->s[i] = cand >= threshold[i];
      out->v[i] = __SSAT(cand - 64*out->s[i], 8);
    }
}

static void init_hardware(void)
{
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  __HAL_RCC_RAMCFG_CLK_ENABLE();
  RCC->MEMENR |= RCC_MEMENR_AXISRAM3EN | RCC_MEMENR_AXISRAM4EN | RCC_MEMENR_AXISRAM5EN;
  RAMCFG_SRAM3_AXI->CR &= ~RAMCFG_CR_SRAMSD;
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
    .BaseAddress = 0x34200000UL, .LimitAddress = 0x3434ffffUL,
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

/* Independent int8 GEMM rows on cacheable AXISRAM2, one int32 per dot.
 * Nothing in this loop accesses the NPU, its memories or a timer. */
enum { MAX_DOTS = 92*C };
static _Alignas(32) int8_t lhs[MAX_DOTS];
static _Alignas(32) int32_t expected[MAX_DOTS];
_Alignas(32) int32_t products[MAX_DOTS];

static void __attribute__((noinline)) helium(unsigned count)
{
  for (unsigned i = 0; i < count; ++i) {
    const int8_t *a = lhs + (i/C)*C, *b = w + (i%C)*C;
    int sum = 0;
    for (unsigned k = 0; k < C; k += 16)
      sum = vmladavaq_s8(sum, vld1q_s8(a+k), vld1q_s8(b+k));
    products[i] = sum;
  }
}

static void prepare(void)
{
  generate(initial.s, SIZE, 0x13579bdf);
  generate(initial.v, SIZE, 0x98765432);
  generate(threshold, SIZE, 0xabcdef01);
  generate(w, SIZE, 0x2468ace0);
  for (unsigned i = 0; i < SIZE; ++i) {
    initial.s[i] = initial.s[i] >= 0;
    threshold[i] = 48 + (threshold[i] & 31);
  }
  pack_weights(syn);
  pack(th, threshold, C);
  cpu[0] = initial;
  for (unsigned t = 0; t < STEPS; ++t) scalar(&cpu[t&1], &cpu[(t+1)&1]);
  generate(lhs, MAX_DOTS, 0x31415926);
  for (unsigned i = 0; i < MAX_DOTS; ++i) {
    int sum = 0;
    for (unsigned k = 0; k < C; ++k) sum += lhs[i/C*C+k]*w[i%C*C+k];
    expected[i] = sum;
  }

  configure();
  CHECK(build_blob(program) == BLOB_WORDS);
  __DSB();
  LL_EpochCtrl_InitTypeDef ec = {.stepmode = 0, .blobaddr = (uintptr_t)program};
  CHECK(LL_EpochCtrl_Init(0, &ec) == LL_ATON_OK);
  report.addr = ATON_EPOCHCTRL_ADDR_GET(0);
  report.bytes = LL_EpochCtrl_GetBlobSize(program);
  CHECK(report.addr == (uintptr_t)program && report.bytes == BLOB_WORDS*4);
}

static void ec_status(void)
{
  report.ctrl = ATON_EPOCHCTRL_CTRL_GET(0);
  report.irq = ATON_EPOCHCTRL_IRQ_GET(0);
  report.bc = ATON_EPOCHCTRL_BC_GET(0);
}

static inline unsigned join(uint32_t start)
{
  unsigned busy = 0;
  while (ATON_EPOCHCTRL_CTRL_GET(0) & ATON_EPOCHCTRL_CTRL_RUNNING_MASK) {
    busy = 1;
    if (cycles() - start > 6000000u) {
      ec_status();
      finish(__LINE__);
    }
  }
  return busy;
}

/* The short control leaves a measurable NPU tail; the full kernel covers
 * the entire EC run. Both use the same inputs and verified output prefix. */
enum Mode { DIRECT, EC_ONLY, CPU_ONLY, SHORT_BOTH, BOTH };
static void benchmark(unsigned clock, enum Mode mode)
{
  volatile Result *r = &report.results[clock];
  unsigned dots = mode == SHORT_BOTH ? r->short_dots : r->dots;
  report.stage = 10 + 10*clock + mode;
  for (unsigned i = 0; i < WARMUP+RUNS; ++i) {
    report.iteration = i;
    if (mode != CPU_ONLY) {
      pack(ss, initial.s, C);
      pack(vs, initial.v, C);
      memset(ss+SIZE, 0xa5, SIZE);
      memset(vs+SIZE, 0x55, SIZE);
    }
    if (mode >= CPU_ONLY) memset(products, 0xa5, dots*sizeof(*products));

    uint32_t start, end, kicked = 0, computed = 0, busy = 0;
    __disable_irq();
    if (mode == DIRECT) {
      start = cycles();
      for (unsigned t = 0; t < STEPS; ++t) {
        select_slots(t&1);
        fast();
      }
      end = cycles();
    } else if (mode == CPU_ONLY) {
      start = cycles();
      helium(dots);
      end = cycles();
    } else {
      start = cycles();
      ATON_EPOCHCTRL_CTRL_SET(0, ATON_EPOCHCTRL_CTRL_EN_MASK);
      kicked = cycles();
      if (mode == BOTH || mode == SHORT_BOTH) {
        helium(dots);
        computed = cycles();
      }
      busy = join(start);
      end = cycles();
      ec_status();
      CHECK(!report.irq && report.bc == 41*STEPS+1);
      /* CLR resets the sequencer, not its ADDR or the graph. */
      ATON_EPOCHCTRL_CTRL_SET(0, ATON_EPOCHCTRL_CTRL_CLR_MASK);
      __DSB();
    }
    __enable_irq();
    if (i >= WARMUP) {
      switch (mode) {
      case DIRECT: r->direct += end-start; break;
      case EC_ONLY: r->ec += end-start; r->kick += kicked-start; break;
      case CPU_ONLY: r->alone += end-start; break;
      case SHORT_BOTH:
        r->short_both += end-start;
        r->short_cpu += computed-kicked;
        r->short_busy += busy;
        break;
      case BOTH:
        r->both += end-start;
        r->concurrent_cpu += computed-kicked;
        r->busy_after_cpu += busy;
        break;
      }
    }
    if (mode != CPU_ONLY) {
      for (unsigned slot = 0; slot < 2; ++slot) {
        r->err_s += compare(ss+slot*SIZE, cpu[slot].s, C);
        r->err_v += compare(vs+slot*SIZE, cpu[slot].v, C);
      }
      CHECK(!r->err_s && !r->err_v);
    }
    if (mode >= CPU_ONLY) {
      for (unsigned j = 0; j < dots; ++j) r->err_cpu += products[j] != expected[j];
      CHECK(!r->err_cpu);
    }
  }
  if (mode == EC_ONLY || mode == BOTH) {
    Capture *c = &captures[clock][mode == BOTH];
    memcpy(c->s, ss, sizeof c->s);
    memcpy(c->v, vs, sizeof c->v);
    for (unsigned i = 0; i < 2; ++i) {
      r->crc_s[i] = crc32(ss+i*SIZE, SIZE);
      r->crc_v[i] = crc32(vs+i*SIZE, SIZE);
    }
    CHECK(r->crc_s[0] == 0xd9a70607 && r->crc_v[0] == 0xdfbd69ae);
  }
  if (mode == BOTH) r->crc_cpu = crc32((int8_t *)products, dots*sizeof(*products));
}

void probe(void)
{
  SCB_DisableDCache();
  memset((void *)&report, 0, sizeof report);
  report.magic = 0x45434131;
  report.warmup = WARMUP;
  report.runs = RUNS;
  report.steps = STEPS;
  report.stage = 1;
  init_hardware();
  report.stage = 2;
  prepare();
  for (unsigned i = 0; i < 2; ++i) {
    if (i) boost();
    volatile Result *r = &report.results[i];
    r->cpu = HAL_RCC_GetCpuClockFreq();
    r->npu = HAL_RCC_GetNPUClockFreq();
    r->ram = HAL_RCC_GetNPURAMSClockFreq();
    r->dots = (i ? 38 : 92)*C;
    r->short_dots = (i ? 30 : 80)*C;
    for (enum Mode mode = DIRECT; mode <= BOTH; ++mode) benchmark(i, mode);
  }
  finish(0);
}
#endif
