 /**
 ******************************************************************************
 * @file    app_decode_bench_o3.c
 * @brief   Second copy of the cut-head decoder, compiled with -O3 (build switch APP_DECODE_BENCH)
 ******************************************************************************
 *
 * The application is built with -Os. The decode benchmark also times the same source with -O3, under other names.
 */
#if defined(APP_DECODE_BENCH) && (APP_DECODE_BENCH != 0)

/* The pragma sets -O3 for this file only. The three defines give the public functions of the included source new
   names, so that both copies can be linked into one firmware; its static helpers are private to each copy anyway. */
#pragma GCC optimize ("O3")
#define ycd_init   ycd_init_o3
#define ycd_decode ycd_decode_o3
#define ycd_nms    ycd_nms_o3
#include "yolo_cut_decode.c"

#endif /* APP_DECODE_BENCH */
