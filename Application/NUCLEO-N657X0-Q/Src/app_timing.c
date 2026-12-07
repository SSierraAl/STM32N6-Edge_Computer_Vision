 /**
 ******************************************************************************
 * @file    app_timing.c
 * @brief   End-to-end timing of the camera loop (build switch APP_TIMING_LOG)
 *
 * main.c marks seven points per frame with the CPU cycle counter (see app_timing.h).
 * This file turns them into per-stage statistics and prints one compact summary
 * every APP_TIMING_WINDOW frames on the console UART. Lines start with "@E2E" so
 * that board-benchmark/tools/app_e2e_run.py can pick them out of the log.
 ******************************************************************************
 */
#include "app_timing.h"

#if defined(APP_TIMING_LOG) && (APP_TIMING_LOG != 0)

#include <math.h>
#include <stdio.h>
#include <string.h>

/* Frames per summary. The UART is blocking at 115200 baud, so one summary costs about 60 ms. It is printed only
 * once per window, after the last time stamp of a frame, and the one frame period that contains it is not counted.
 * Printing every frame would add those 60 ms to every loop and distort exactly what is being measured. */
#ifndef APP_TIMING_WINDOW
#define APP_TIMING_WINDOW 100
#endif

/* Printed statistics: the six stages between consecutive time stamps, then three spans over several stages. */
enum { S_ISP, S_CAPTURE, S_PRE, S_INFER, S_POST, S_DISPLAY, S_LOOP, S_LATENCY, S_PERIOD, S_COUNT };
static const char *const stat_name[S_COUNT] = {
  "isp", "capture", "pre", "infer", "post", "display", "loop", "latency", "period"
};

/* Running statistics in CPU cycles. Mean and spread are updated with Welford's method, which stays exact enough
 * in double precision even for values around 10^8 cycles. */
typedef struct
{
  uint32_t n;
  uint32_t min;
  uint32_t max;
  double mean;
  double m2;
} stat_t;

uint32_t app_timing_ts[APP_T_COUNT];

static stat_t stat[S_COUNT];
static stat_t det;
static uint32_t cpu_hz;
static uint32_t frame_tick;    /* HAL tick (ms) at the start of the current frame */
static uint32_t window_tick;   /* HAL tick (ms) at the start of the first frame of the window */
static uint32_t frames;        /* frames counted in the current window */
static uint32_t window = 1;    /* number of the current window */
static uint32_t prev_loop;     /* cycle count at the start of the previous frame */
static int prev_ok;            /* previous frame start known and no summary printed since then */

static void stat_add(stat_t *s, uint32_t v)
{
  double d = (double) v - s->mean;

  if ((s->n == 0) || (v < s->min))
    s->min = v;
  if ((s->n == 0) || (v > s->max))
    s->max = v;
  s->n++;
  s->mean += d / s->n;
  s->m2 += d * ((double) v - s->mean);
}

static double to_us(double cycles)
{
  return cycles * 1e6 / (double) cpu_hz;
}

static double stat_sd(const stat_t *s)
{
  return (s->n > 1) ? sqrt(s->m2 / (s->n - 1)) : 0.0;
}

static void print_window(void)
{
  const stat_t *p = &stat[S_PERIOD];

  /* Cross-check of the two clocks: tick_ms (SysTick) and cyc_ms (sum of the counted frame periods) cover the same
   * span, from the start of the first to the start of the last frame of the window. They agree only if the cycle
   * counter also ran while the CPU slept in WFE during the inference. */
  printf("@E2E window=%lu frames=%lu cpu_hz=%lu tick_ms=%lu cyc_ms=%.1f\n", window, frames, cpu_hz,
         frame_tick - window_tick, to_us(p->mean * p->n) / 1000.0);
  for (int i = 0; i < S_COUNT; i++)
  {
    const stat_t *s = &stat[i];
    printf("@E2E %s n=%lu min=%.1f mean=%.1f max=%.1f sd=%.1f\n", stat_name[i], s->n, to_us(s->min),
           to_us(s->mean), to_us(s->max), to_us(stat_sd(s)));
  }
  printf("@E2E dets n=%lu min=%lu mean=%.2f max=%lu\n", det.n, det.min, det.mean, det.max);
  printf("@E2E end window=%lu\n", window);
}

void app_timing_init(void)
{
  /* The CPU waits with WFE (Sleep mode) while the NPU runs an inference. Ask the debug unit to keep the CPU clock
   * running in Sleep mode, otherwise the cycle counter may stop there and the inference would be under-counted.
   * The NPU, memories and interrupts behave the same either way; only the idle CPU draws a little more power. */
  __HAL_RCC_DBG_CLK_ENABLE();
  __HAL_RCC_DBG_CLK_SLEEP_ENABLE();
  HAL_DBGMCU_EnableDBGSleepMode();

  /* DWT cycle counter: counts CPU clock cycles, 32 bit, wraps every 5.4 s at 800 MHz. */
  DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

  /* SystemClock_Config() has set the CPU clock (IC1 = PLL1 = 800 MHz) and HAL_RCC_ClockConfig() has stored it. */
  cpu_hz = SystemCoreClock;
  printf("@E2E init cpu_hz=%lu window=%u stages=isp,capture,pre,infer,post,display\n", cpu_hz,
         (unsigned) APP_TIMING_WINDOW);
}

void app_timing_frame_start(void)
{
  app_timing_ts[APP_T_LOOP] = DWT->CYCCNT;
  frame_tick = HAL_GetTick();
}

void app_timing_frame_end(uint32_t nb_detect)
{
  const uint32_t *t = app_timing_ts;

  /* Unsigned differences stay correct across one wrap of the 32-bit counter. */
  for (int i = S_ISP; i <= S_DISPLAY; i++)
  {
    stat_add(&stat[i], t[i + 1] - t[i]);
  }
  stat_add(&stat[S_LOOP], t[APP_T_DISPLAY] - t[APP_T_LOOP]);
  stat_add(&stat[S_LATENCY], t[APP_T_DISPLAY] - t[APP_T_FRAME]);
  if (prev_ok)
  {
    stat_add(&stat[S_PERIOD], t[APP_T_LOOP] - prev_loop);
  }
  stat_add(&det, nb_detect);

  if (frames++ == 0)
  {
    window_tick = frame_tick;
  }
  prev_loop = t[APP_T_LOOP];
  prev_ok = 1;
  if (frames < APP_TIMING_WINDOW)
  {
    return;
  }

  print_window();
  memset(stat, 0, sizeof(stat));
  memset(&det, 0, sizeof(det));
  frames = 0;
  window++;
  /* The next frame period contains this print, so it is not counted. */
  prev_ok = 0;
}

#endif /* APP_TIMING_LOG */
