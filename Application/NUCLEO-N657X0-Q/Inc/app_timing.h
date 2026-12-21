 /**
 ******************************************************************************
 * @file    app_timing.h
 * @brief   End-to-end timing of the camera loop (build switch APP_TIMING_LOG)
 ******************************************************************************
 */
#ifndef APP_TIMING_H
#define APP_TIMING_H

/* Enabled with `make APP_TIMING_LOG=1` (see board-benchmark/README.md). Without the switch every macro below is
 * empty, so the default firmware is built from exactly the same code as before. */
#if defined(APP_TIMING_LOG) && (APP_TIMING_LOG != 0)

#include <stdint.h>
#include "stm32n6xx_hal.h"

/* Time stamps taken once per frame, in loop order. Stage n lasts from point n to point n + 1. */
typedef enum
{
  APP_T_LOOP = 0,   /* start of the loop, before the ISP update */
  APP_T_SNAPSHOT,   /* ISP update done, the NN snapshot is requested next */
  APP_T_FRAME,      /* NN frame received from the camera */
  APP_T_PRE,        /* crop and cache maintenance done */
  APP_T_INFER,      /* Run_Inference done (NPU epochs and software epochs) */
  APP_T_POST,       /* postprocessing done (decoding, NMS, masks) */
  APP_T_DISPLAY,    /* drawing and layer reload done */
  APP_T_COUNT
} app_timing_point_t;

extern uint32_t app_timing_ts[APP_T_COUNT];

void app_timing_init(void);
void app_timing_frame_start(void);
void app_timing_frame_end(uint32_t nb_detect);

/* A mark is one read of the CPU cycle counter and one store. The barrier keeps the compiler from moving
 * surrounding code across the read. */
#define APP_TIMING_INIT()         app_timing_init()
#define APP_TIMING_FRAME_START()  app_timing_frame_start()
#define APP_TIMING_MARK(point)    do { __COMPILER_BARRIER(); app_timing_ts[(point)] = DWT->CYCCNT; } while (0)
#define APP_TIMING_FRAME_END(n)   app_timing_frame_end(n)

#else

#define APP_TIMING_INIT()         ((void)0)
#define APP_TIMING_FRAME_START()  ((void)0)
#define APP_TIMING_MARK(point)    ((void)0)
#define APP_TIMING_FRAME_END(n)   ((void)0)

#endif /* APP_TIMING_LOG */

/* Decode benchmark of the cut head (build switch APP_DECODE_BENCH, Src/app_decode_bench.c). It is declared here because
 * main.c already includes this header: a new include line would shift the line numbers of the asserts in main.c and
 * change the default firmware. Without the switch the macro is empty. */
#if defined(APP_DECODE_BENCH) && (APP_DECODE_BENCH != 0)
void app_decode_bench_run(void);
#define APP_DECODE_BENCH_RUN()    app_decode_bench_run()
#else
#define APP_DECODE_BENCH_RUN()    ((void)0)
#endif

#endif /* APP_TIMING_H */
