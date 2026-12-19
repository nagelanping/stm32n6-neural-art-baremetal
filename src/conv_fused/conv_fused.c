/* STM32N657: one static STRSWITCH graph per experiment. No model or EC blob.
 * AXISRAM2 is cacheable for CPU references. AXISRAM3/4/5 are Normal NC.
 * All reported CRCs cover the actual packed bytes, not a CPU unpacking. */
#include "main.h"
#include "ll_aton.h"
#include "ll_aton_runtime.h"
#include "ATON.h"
#include <arm_mve.h>
#include <stdint.h>
#include <string.h>

#define COUNT(a) (sizeof(a) / sizeof((a)[0]))
enum { B = 16, C = 64, SIZE = C*C, MAX_M = 1024, STEPS = 16, WARMUP = 8, RUNS = 64 };
static const unsigned heights[] = {8, 32, 64, 128}; /* width 8 */
static int8_t *const yp = (int8_t *)0x34200000UL;
static int8_t *const xp = (int8_t *)0x34270000UL;
static int8_t *const wp = (int8_t *)0x342e0000UL;
static int8_t *const learn_y = (int8_t *)0x34211000UL;
static int8_t *const learn_w = (int8_t *)0x342e2000UL;
static int8_t *const vs = (int8_t *)0x34220000UL; /* V0, V1 */
static int8_t *const ss = (int8_t *)0x34290000UL; /* S0, S1 */
static int8_t *const syn = (int8_t *)0x342e4000UL;
static int8_t *const th = (int8_t *)0x342e6000UL;
_Static_assert(MAX_M*C <= 0x10000 && SIZE == 4096, "Check shared tensor ranges");
static _Alignas(32) int8_t x[MAX_M*C], ref[MAX_M*C], w[SIZE];

typedef struct {
  uint32_t m, ticks[2], errors[2], crc[2];
} Gemm;
typedef struct {
  uint32_t ticks, update, loop, err_y, err_w, clipped;
  uint32_t crc_y[STEPS], crc_w[STEPS];
} Learning;
typedef struct {
  uint32_t cpu, npu, ram, scalar, mve, single, loop, err_s, err_v, err_mve;
  uint32_t crc_s[STEPS], crc_v[STEPS];
} Fusion;
typedef struct {
  uint32_t magic, stage, error, iteration, running, warmup, runs, steps;
  Gemm gemm[COUNT(heights)];
  Learning learn;
  Fusion fused[2];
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
static const unsigned feature_se[] = {5, 7, 4, 6};
static const LL_Switch_InitTypeDef routes[] = {
  INPUTS(0, 5),
  INPUTS(1, 7), ROUTE(CONVACC, 1, 2, CONVACC, 0),
  INPUTS(2, 4), ROUTE(CONVACC, 2, 2, CONVACC, 1),
  INPUTS(3, 6), ROUTE(CONVACC, 3, 2, CONVACC, 2),
};
static const LL_Switch_InitTypeDef gemm_out[] = {
  ROUTE(STRENG, 9, 0, CONVACC, 3),
};
static const LL_Switch_InitTypeDef lif[] = {
  ROUTE(ARITH, 0, 0, STRENG, 0), ROUTE(ARITH, 0, 1, CONVACC, 3),
  ROUTE(ARITH, 1, 0, ARITH, 0),  ROUTE(ARITH, 1, 1, STRENG, 1),
  ROUTE(ARITH, 2, 0, ARITH, 0),  ROUTE(ARITH, 2, 1, ARITH, 1),
  ROUTE(STRENG, 8, 0, ARITH, 1), ROUTE(STRENG, 9, 0, ARITH, 2),
};
static const LL_ATON_EnableUnits_InitTypeDef lif_units[] = {
  {{STRENG,8}}, {{ARITH,2}}, {{ARITH,1}}, {{ARITH,0}}, {{STRENG,0}}, {{STRENG,1}},
};
static const LL_ATON_EnableUnits_InitTypeDef units[] = {
  {{STRENG,9}}, {{CONVACC,3}}, {{CONVACC,2}}, {{CONVACC,1}}, {{CONVACC,0}},
  {{STRENG,2}}, {{STRENG,5}}, {{STRENG,7}}, {{STRENG,4}}, {{STRENG,6}},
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

static void configure(unsigned h, int8_t *weights, int8_t *output, int fused)
{
  unsigned plane = h*8*B;
  int8_t *input = fused ? ss : xp;
  /* Keep LIMITADDR fixed across both ping-pong slots. LIMIT is four frames. */
  unsigned limit = (fused ? 2 : 1)*4*plane + 8;
  LL_Streng_TensorInitTypeDef wt = {
    .addr_base = {(unsigned char *)weights}, .raw = 1, .continuous = 1,
    .offset_end = SIZE, .offset_limit = SIZE + 64,
    .frame_tot_cnt = 1, .nbits_in = 8, .nbits_out = 8,
  };
  CHECK(LL_Streng_TensorInit(2, &wt, 1) == LL_ATON_OK);
  LL_Streng_TensorInitTypeDef tensor = {
    .addr_base = {(unsigned char *)input}, .offset_limit = limit,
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
      .shift_o = last ? (fused ? 2 : 9) : 0, .fWidth = 8, .fHeight = h,
      .kernelWidth = 1, .kernelHeight = 1, .nKernels = B, .batchDepth = B,
      .hstride = 1, .vstride = 1, .right_crop = 7, .bot_crop = h-1,
    };
    CHECK(LL_Convacc_Init(i, &ca) == LL_ATON_OK);
    tensor.offset_start = i*plane;
    CHECK(LL_Streng_TensorInit(feature_se[i], &tensor, 1) == LL_ATON_OK);
  }
  tensor.dir = 1;
  tensor.addr_base.p = (unsigned char *)output;
  tensor.offset_start = 0;
  tensor.frame_offset = plane;
  tensor.frame_loop_cnt = 4;
  tensor.loop_offset = 4*plane;
  CHECK(LL_Streng_TensorInit(9, &tensor, 1) == LL_ATON_OK);
  CHECK(LL_Switch_Init(routes, COUNT(routes)) == LL_ATON_OK);
  if (fused) configure_lif(tensor);
  else CHECK(LL_Switch_Init(gemm_out, COUNT(gemm_out)) == LL_ATON_OK);
}
static void teardown(int fused)
{
  if (fused) {
    CHECK(LL_Switch_Deinit(lif, COUNT(lif)) == LL_ATON_OK);
    CHECK(LL_ATON_DisableUnits_Init(lif_units, COUNT(lif_units)) == LL_ATON_OK);
  } else CHECK(LL_Switch_Deinit(gemm_out, COUNT(gemm_out)) == LL_ATON_OK);
  CHECK(LL_Switch_Deinit(routes, COUNT(routes)) == LL_ATON_OK);
  CHECK(LL_ATON_DisableUnits_Init(units, COUNT(units)) == LL_ATON_OK);
}

static uint32_t se_ctrl[10], ca_ctrl[4], ar_ctrl[3];
static void snapshot(int fused)
{
  if (fused) {
    for (unsigned i = 0; i < 3; ++i) ar_ctrl[i] = ATON_ARITH_CTRL_GET(i);
    se_ctrl[8] = ATON_STRENG_CTRL_GET(8);
    se_ctrl[0] = ATON_STRENG_CTRL_GET(0);
    se_ctrl[1] = ATON_STRENG_CTRL_GET(1);
  }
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
  if (ar) {
    ATON_STRENG_CTRL_SET(8, se_ctrl[8] | se);
    for (int i = 2; i >= 0; --i) ATON_ARITH_CTRL_SET(i, ar_ctrl[i] | ar);
    ATON_STRENG_CTRL_SET(0, se_ctrl[0] | se);
    ATON_STRENG_CTRL_SET(1, se_ctrl[1] | se);
  }
  for (int i = 3; i >= 0; --i) ATON_CONVACC_CTRL_SET(i, ca_ctrl[i] | ca);
  ATON_STRENG_CTRL_SET(2, se_ctrl[2] | se);
  for (unsigned i = 0; i < 4; ++i) {
    unsigned id = feature_se[i];
    ATON_STRENG_CTRL_SET(id, se_ctrl[id] | se);
  }
}
static inline void wait_output(int fused)
{
  uint32_t start = cycles();
  while ((ATON_STRENG_CTRL_GET(9) | (fused ? ATON_STRENG_CTRL_GET(8) : 0)) &
         ATON_STRENG_CTRL_RUNNING_MASK) {
    if (cycles() - start > 6000000u) {
      for (unsigned i = 0; i < 10; ++i)
        if (i != 3 && (ATON_STRENG_CTRL_GET(i) & ATON_STRENG_CTRL_RUNNING_MASK))
          report.running |= 1u << i;
      finish(__LINE__);
    }
  }
}
static inline void fast(int fused)
{
  trigger(ATON_STRENG_CTRL_EN_MASK, ATON_CONVACC_CTRL_EN_MASK, fused ? ATON_ARITH_CTRL_EN_MASK : 0);
  wait_output(fused);
  trigger(ATON_STRENG_CTRL_CLR_MASK, ATON_CONVACC_CTRL_CLR_MASK, fused ? ATON_ARITH_CTRL_CLR_MASK : 0);
  __DSB();
}

static inline int dot(const int8_t *a, const int8_t *b)
{
  int acc = 0;
  for (unsigned k = 0; k < C; ++k) acc += a[k]*b[k];
  return acc;
}
static void reference(unsigned rows)
{
  for (unsigned m = 0; m < rows; ++m)
    for (unsigned n = 0; n < C; ++n)
      ref[m*C+n] = __SSAT(dot(x+m*C, w+n*C) >> 9, 8);
}
static inline void launch_gemm(unsigned h, unsigned mode)
{
  if (mode) fast(0);
  else {
    configure(h, wp, yp, 0);
    CHECK(LL_ATON_EnableUnits_Init(units, COUNT(units)) == LL_ATON_OK);
    wait_output(0);
    teardown(0);
  }
}

static void benchmark(unsigned h, volatile Gemm *r)
{
  unsigned rows = h*8, len = rows*C;
  r->m = rows;
  generate(x, len, 0x13579bdf);
  generate(w, SIZE, 0x2468ace0);
  reference(rows);
  pack(xp, x, rows);
  pack_weights(wp);
  for (unsigned mode = 0; mode < 2; ++mode) {
    if (mode) {
      configure(h, wp, yp, 0);
      snapshot(0);
    }
    /* Poison and check each warmup, then time a contiguous burst. */
    for (unsigned i = 0; i < WARMUP; ++i) {
      report.iteration = i;
      memset(yp, 0xa5 ^ i, len);
      __DSB();
      launch_gemm(h, mode);
      r->errors[mode] += compare(yp, ref, rows);
    }
    memset(yp, 0x55, len);
    uint32_t t = cycles();
    for (unsigned i = 0; i < RUNS; ++i) launch_gemm(h, mode);
    r->ticks[mode] = cycles() - t;
    r->errors[mode] += compare(yp, ref, rows);
    r->crc[mode] = crc32(yp, len);
    if (mode) teardown(0);
    CHECK(!r->errors[mode]);
  }
}

/* One signed Hebbian update per output neuron. Row t supplies both the
 * presynaptic and postsynaptic sign. No scatter list, unpack or W copy. */
static void update(unsigned t)
{
  for (unsigned n = 0; n < C; ++n) {
    unsigned k = (n + 5*t) % C;
    int delta = (xp[pa(t,k,C)] < 0) == (learn_y[pa(t,n,C)] < 0) ? 16 : -16;
    unsigned i = pw(n,k);
    learn_w[i] = __SSAT(learn_w[i] + delta, 8);
  }
  __DSB(); /* NC writes must be visible before re-enabling SE2 */
}
static unsigned weight_errors(void)
{
  unsigned err = 0;
  for (unsigned n = 0; n < C; ++n)
    for (unsigned k = 0; k < C; ++k) err += learn_w[pw(n,k)] != w[n*C+k];
  return err;
}
static void learning(volatile Learning *r)
{
  /* Reuse X, W and packed W0 from the M=64 benchmark. */
  memcpy(learn_w, wp, SIZE);
  configure(8, learn_w, learn_y, 0);
  snapshot(0);
  __DSB();
  for (unsigned i = 0; i < WARMUP; ++i) fast(0);
  for (unsigned t = 0; t < STEPS; ++t) {
    report.iteration = t;
    uint32_t start = cycles();
    fast(0);
    uint32_t mid = cycles();
    update(t);
    uint32_t end = cycles();
    r->ticks += mid - start;
    r->update += end - mid;
    reference(C);
    r->err_y += compare(learn_y, ref, C);
    for (unsigned n = 0; n < C; ++n) {
      unsigned k = (n + 5*t) % C;
      int val = w[n*C+k] + (((x[t*C+k] ^ ref[t*C+n]) < 0) ? -16 : 16);
      w[n*C+k] = __SSAT(val, 8);
      r->clipped += w[n*C+k] != val;
    }
    r->err_w += weight_errors();
    r->crc_y[t] = crc32(learn_y, SIZE);
    r->crc_w[t] = crc32(learn_w, SIZE);
    CHECK(!r->err_y && !r->err_w);
  }
  /* Independent continuous replay from W0, with no per-step instrumentation. */
  memcpy(learn_w, wp, SIZE);
  uint32_t start = cycles();
  for (unsigned t = 0; t < STEPS; ++t) {
    fast(0);
    update(t);
  }
  r->loop = cycles() - start;
  r->err_y += compare(learn_y, ref, C);
  r->err_w += weight_errors();
  CHECK(!r->err_y && !r->err_w);
  teardown(0);
}

typedef struct { int8_t s[SIZE], v[SIZE]; } State;
static _Alignas(32) State initial, cpu[2], vec;
static _Alignas(32) int8_t threshold[SIZE];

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

static void __attribute__((noinline)) helium(const State *in, State *out)
{
  for (unsigned m = 0; m < C; ++m) {
    const int8_t *p = in->s+m*C;
    int8x16_t a = vld1q_s8(p), b = vld1q_s8(p+16), c = vld1q_s8(p+32), d = vld1q_s8(p+48);
    for (unsigned n = 0; n < C; n += 8) {
      int16_t currents[8];
      for (unsigned j = 0; j < 8; ++j) {
        const int8_t *q = w+(n+j)*C;
        int acc = vmladavaq_s8(0, a, vld1q_s8(q));
        acc = vmladavaq_s8(acc, b, vld1q_s8(q+16));
        acc = vmladavaq_s8(acc, c, vld1q_s8(q+32));
        acc = vmladavaq_s8(acc, d, vld1q_s8(q+48));
        currents[j] = __SSAT(acc >> 2, 8);
      }
      unsigned i = m*C+n;
      int16x8_t v = vmulq_n_s16(vldrbq_s16(in->v+i), 3);
      v = vaddq_s16(vshrq_n_s16(v, 2), vld1q_s16(currents));
      v = vmaxq_s16(vdupq_n_s16(-128), vminq_s16(v, vdupq_n_s16(127)));
      mve_pred16_t fire = vcmpgeq_s16(v, vldrbq_s16(threshold+i));
      int16x8_t s = vpselq_s16(vdupq_n_s16(1), vdupq_n_s16(0), fire);
      vstrbq_s16(out->s+i, s);
      /* V_th >= 48, so resetting a firing neuron cannot underflow. */
      vstrbq_s16(out->v+i, vsubq_s16(v, vshlq_n_s16(s, 6)));
    }
  }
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

static void check_state(volatile Fusion *r, unsigned dst, const State *expected)
{
  r->err_s += compare(ss+dst*SIZE, expected->s, C);
  r->err_v += compare(vs+dst*SIZE, expected->v, C);
  CHECK(!r->err_s && !r->err_v);
}

static void fusion(volatile Fusion *r)
{
  r->cpu = HAL_RCC_GetCpuClockFreq();
  r->npu = HAL_RCC_GetNPUClockFreq();
  r->ram = HAL_RCC_GetNPURAMSClockFreq();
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
  pack(ss, initial.s, C);
  pack(vs, initial.v, C);
  cpu[0] = initial;
  configure(8, syn, vs, 1);
  snapshot(1);
  select_slots(0);
  __DSB();
  for (unsigned i = 0; i < WARMUP; ++i) fast(1);
  uint32_t start = cycles();
  for (unsigned i = 0; i < RUNS; ++i) fast(1);
  r->single = cycles() - start;
  scalar(&initial, &cpu[1]);
  check_state(r, 1, &cpu[1]);

  /* Checked recurrence: CPU inputs are never derived from NPU outputs. */
  for (unsigned t = 0; t < STEPS; ++t) {
    unsigned src = t & 1, dst = src ^ 1;
    report.iteration = t;
    select_slots(src);
    fast(1);
    scalar(&cpu[src], &cpu[dst]);
    helium(&cpu[src], &vec);
    r->err_mve += memcmp(&vec, &cpu[dst], sizeof vec) != 0;
    CHECK(!r->err_mve);
    check_state(r, dst, &cpu[dst]);
    r->crc_s[t] = crc32(ss+dst*SIZE, SIZE);
    r->crc_v[t] = crc32(vs+dst*SIZE, SIZE);
  }

  /* Timed loops include all state transitions but no checking or packing. */
  pack(ss, initial.s, C);
  pack(vs, initial.v, C);
  start = cycles();
  for (unsigned t = 0; t < STEPS; ++t) {
    select_slots(t & 1);
    fast(1);
  }
  r->loop = cycles() - start;
  check_state(r, STEPS & 1, &cpu[STEPS & 1]);
  teardown(1);
  cpu[0] = initial;
  start = cycles();
  for (unsigned t = 0; t < STEPS; ++t) scalar(&cpu[t&1], &cpu[(t+1)&1]);
  r->scalar = cycles() - start;
  check_state(r, STEPS & 1, &cpu[STEPS & 1]);
  cpu[0] = initial;
  start = cycles();
  for (unsigned t = 0; t < STEPS; ++t) helium(&cpu[t&1], &cpu[(t+1)&1]);
  r->mve = cycles() - start;
  check_state(r, STEPS & 1, &cpu[STEPS & 1]);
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

void probe(void)
{
  SCB_DisableDCache();
  memset((void *)&report, 0, sizeof report);
  report.magic = 0x43464632;
  report.warmup = WARMUP;
  report.runs = RUNS;
  report.steps = STEPS;
  report.stage = 1;
  init_hardware();
  report.stage = 2;
  fusion(&report.fused[0]);
  boost();
  for (unsigned i = 0; i < COUNT(heights); ++i) {
    report.stage = 10+i;
    benchmark(heights[i], &report.gemm[i]);
    if (!i) {
      report.stage = 20;
      learning(&report.learn);
    }
  }
  report.stage = 30;
  fusion(&report.fused[1]);
  finish(0);
}
