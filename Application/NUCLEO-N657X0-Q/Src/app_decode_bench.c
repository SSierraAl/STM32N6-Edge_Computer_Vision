 /**
 ******************************************************************************
 * @file    app_decode_bench.c
 * @brief   Time of the cut-head decoding on the Cortex-M55 (build switch APP_DECODE_BENCH)
 ******************************************************************************
 *
 * Measures board-benchmark/cut_decode/yolo_cut_decode.c on stored network outputs, without camera and without
 * running the network: board-benchmark/tools/decode_bench_run.py stops the firmware at the start of
 * app_decode_bench_run and lets the debugger write the INT8 output tensors of a few test images (as the board produced
 * them in the benchmark) into AXISRAM4..6. This code copies one image at a time into AXISRAM3/4, the RAM the NPU uses
 * for its activations, and decodes it there. Times are CPU cycles from the DWT cycle counter.
 * One line per configuration on the console UART ("@DEC ..."), then the firmware stops.
 */
#if defined(APP_DECODE_BENCH) && (APP_DECODE_BENCH != 0)

#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "stm32n6xx_hal.h"
#include "app_timing.h"
#include "yolo_cut_decode.h"

/* AXISRAM3..6 (0x34200000..0x343BFFFF, 1792 KiB) are enabled by Hardware_init and unused until the network runs. */
#define BENCH_SCRATCH     0x34200000UL  /* working copies (CHW and HWC) and detections: at most 724 KiB at 320 px */
#define BENCH_DATA_ADDR   0x342C0000UL  /* test data, written by the debugger: up to 1024 KiB */
#define BENCH_MAGIC       0x31444359UL  /* "YCD1" */
#define BENCH_REPS        20
#define BENCH_MAX_DET     2100          /* anchors at 320 px */
#define BENCH_IOU         0.7f
#define BENCH_MAX_KEEP    300

/* The same decoder compiled with -O3 (app_decode_bench_o3.c); the application itself is built with -Os. */
int32_t ycd_init_o3(ycd_ctx_t *ctx, const ycd_level_t *lv, int32_t n_levels, const ycd_cfg_t *cfg);
int32_t ycd_decode_o3(ycd_ctx_t *ctx, const ycd_level_t *lv, ycd_det_t *out, int32_t max_out, int32_t *n_pass);
int32_t ycd_nms_o3(ycd_det_t *d, int32_t n, float iou_thr, int32_t max_keep);

/* Layout of the data written by decode_bench_data.py (little endian, all fields 4 bytes). */
typedef struct { uint32_t h, w, stride; float box_scale; int32_t box_zp; float cls_scale; int32_t cls_zp; } bench_level_t;
typedef struct { uint32_t size, nc, n_images, bytes_per_image; bench_level_t lv[3]; } bench_set_t;
typedef struct { uint32_t magic, n_sets; } bench_head_t;

/* One series of measurements in CPU cycles: smallest, largest and sum (for the mean). min starts at 0xFFFFFFFF. */
typedef struct { uint32_t min, max; uint64_t sum; } stat_t;

/* Tables of the decoder, built again by ycd_init for every configuration. */
static ycd_ctx_t ctx;
/* Score thresholds in thousandths (0.25, 0.05, 0.001), the same as CONF_MILLI in decode_bench_data.py. */
static const uint32_t conf_milli[] = { 250, 50, 1 };

/* Add one measurement (CPU cycles) to a series. */
static void stat_add(stat_t *s, uint32_t v)
{
  if (v < s->min) { s->min = v; }
  if (v > s->max) { s->max = v; }
  s->sum += v;
}

/* HWC copy of one CHW tensor */
static void to_hwc(int8_t *dst, const int8_t *src, uint32_t channels, uint32_t cells)
{
  for (uint32_t c = 0; c < channels; c++)
  {
    for (uint32_t i = 0; i < cells; i++) { dst[i * channels + c] = src[c * cells + i]; }
  }
}

/*
 * The whole benchmark. For every test image, memory layout (CHW, HWC), optimization level (-Os, -O3) and threshold:
 * time ycd_init once, then ycd_decode with warm and with cold data cache and ycd_nms, BENCH_REPS times each, and print
 * one "@DEC run" line with min/mean/max in CPU cycles. Prints "@DEC end" when done and does not return.
 */
void app_decode_bench_run(void)
{
  const bench_head_t *head = (const bench_head_t *) BENCH_DATA_ADDR;
  /* switch on the DWT cycle counter (it only counts with the trace enable bit set) */
  DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
  SystemCoreClockUpdate();
  printf("@DEC init cpu_hz=%lu reps=%d iou_milli=700 max_keep=%d magic=%s\n", SystemCoreClock, BENCH_REPS, BENCH_MAX_KEEP,
         (head->magic == BENCH_MAGIC) ? "ok" : "missing");
  /* no test data in the RAM: report it and stop here */
  if (head->magic != BENCH_MAGIC)
  {
    printf("@DEC end\n");
    for (;;) { }
  }

  const uint8_t *p = (const uint8_t *) (head + 1);
  for (uint32_t s = 0; s < head->n_sets; s++)
  {
    /* One set: header, the image numbers, then the tensors of all images.
       Scratch area: CHW copy, HWC copy (both rounded up to 32 bytes), detections, copy of the detections for the NMS. */
    const bench_set_t *set = (const bench_set_t *) p;
    const uint32_t *image_index = (const uint32_t *) (set + 1);
    const int8_t *data = (const int8_t *) (image_index + set->n_images);
    const uint32_t bytes = set->bytes_per_image;
    int8_t *chw = (int8_t *) BENCH_SCRATCH;
    int8_t *hwc = chw + ((bytes + 31U) & ~31U);
    ycd_det_t *det = (ycd_det_t *) (hwc + ((bytes + 31U) & ~31U));
    ycd_det_t *det2 = det + BENCH_MAX_DET;

    for (uint32_t img = 0; img < set->n_images; img++)
    {
      ycd_level_t lv[2][3];              /* [0]: CHW, [1]: HWC */
      uint32_t off = 0;
      memcpy(chw, data + (size_t) img * bytes, bytes);
      for (uint32_t l = 0; l < 3; l++)
      {
        const bench_level_t *b = &set->lv[l];
        const uint32_t cells = b->h * b->w;
        for (uint32_t k = 0; k < 2; k++)
        {
          /* same quantization and grid for both layouts, only the tensor pointers differ */
          lv[k][l].box_scale = b->box_scale; lv[k][l].box_zp = b->box_zp;
          lv[k][l].cls_scale = b->cls_scale; lv[k][l].cls_zp = b->cls_zp;
          lv[k][l].h = (int32_t) b->h; lv[k][l].w = (int32_t) b->w; lv[k][l].stride = (int32_t) b->stride;
        }
        lv[0][l].box = chw + off; lv[1][l].box = hwc + off;
        to_hwc(hwc + off, chw + off, 4 * YCD_REG_MAX, cells);
        off += 4 * YCD_REG_MAX * cells;
        lv[0][l].cls = chw + off; lv[1][l].cls = hwc + off;
        to_hwc(hwc + off, chw + off, set->nc, cells);
        off += set->nc * cells;
      }

      for (uint32_t k = 0; k < 2; k++)                      /* layout */
      {
        int8_t *tensors = (k == 0) ? chw : hwc;
        for (uint32_t o = 0; o < 2; o++)                    /* 0: -Os, 1: -O3 */
        {
          for (uint32_t ci = 0; ci < sizeof(conf_milli) / sizeof(conf_milli[0]); ci++)
          {
            ycd_cfg_t cfg = { (int32_t) set->nc, (k == 0) ? YCD_LAYOUT_CHW : YCD_LAYOUT_HWC, (float) conf_milli[ci] / 1000.0f };
            stat_t warm = { 0xFFFFFFFFUL, 0, 0 }, cold = { 0xFFFFFFFFUL, 0, 0 }, nms = { 0xFFFFFFFFUL, 0, 0 };
            int32_t n = 0, n_pass = 0, keep = 0;
            uint32_t t0, t_init, sum = 0;

            t0 = DWT->CYCCNT;
            if (o == 0) { ycd_init(&ctx, lv[k], 3, &cfg); } else { ycd_init_o3(&ctx, lv[k], 3, &cfg); }
            t_init = DWT->CYCCNT - t0;

            for (int32_t r = -1; r < BENCH_REPS; r++)       /* warm: back to back, the first run is not counted */
            {
              /* interrupts are off while the cycles are counted, so no interrupt handler runs inside the measured span */
              __disable_irq();
              t0 = DWT->CYCCNT;
              n = (o == 0) ? ycd_decode(&ctx, lv[k], det, BENCH_MAX_DET, &n_pass) : ycd_decode_o3(&ctx, lv[k], det, BENCH_MAX_DET, &n_pass);
              t0 = DWT->CYCCNT - t0;
              __enable_irq();
              if (r >= 0) { stat_add(&warm, t0); }
            }
            for (int32_t r = 0; r < BENCH_REPS; r++)        /* cold: the tensors are not in the data cache, as after an inference */
            {
              SCB_CleanInvalidateDCache_by_Addr(tensors, (int32_t) bytes);
              __disable_irq();
              t0 = DWT->CYCCNT;
              n = (o == 0) ? ycd_decode(&ctx, lv[k], det, BENCH_MAX_DET, &n_pass) : ycd_decode_o3(&ctx, lv[k], det, BENCH_MAX_DET, &n_pass);
              t0 = DWT->CYCCNT - t0;
              __enable_irq();
              stat_add(&cold, t0);
            }
            /* checksum over anchors and classes; decode_bench_run.py compares it with the PC run */
            for (int32_t i = 0; i < n; i++) { sum += (uint32_t) det[i].anchor * 31U + (uint32_t) det[i].cls; }
            for (int32_t r = 0; r < BENCH_REPS; r++)        /* NMS on a fresh copy each time */
            {
              memcpy(det2, det, (size_t) n * sizeof(ycd_det_t));
              __disable_irq();
              t0 = DWT->CYCCNT;
              keep = (o == 0) ? ycd_nms(det2, n, BENCH_IOU, BENCH_MAX_KEEP) : ycd_nms_o3(det2, n, BENCH_IOU, BENCH_MAX_KEEP);
              t0 = DWT->CYCCNT - t0;
              __enable_irq();
              stat_add(&nms, t0);
            }
            printf("@DEC run size=%lu img=%lu layout=%s opt=%s conf_milli=%lu pass=%ld keep=%ld sum=%lu init=%lu "
                   "warm=%lu/%lu/%lu cold=%lu/%lu/%lu nms=%lu/%lu/%lu\n",
                   set->size, image_index[img], (k == 0) ? "chw" : "hwc", (o == 0) ? "Os" : "O3", conf_milli[ci], n_pass, keep, sum, t_init,
                   warm.min, (uint32_t) (warm.sum / BENCH_REPS), warm.max, cold.min, (uint32_t) (cold.sum / BENCH_REPS), cold.max,
                   nms.min, (uint32_t) (nms.sum / BENCH_REPS), nms.max);
          }
        }
      }
    }
    /* the next set starts on a 4-byte boundary (decode_bench_data.py pads every set) */
    p = (const uint8_t *) data + (size_t) set->n_images * bytes;
    p = (const uint8_t *) (((uintptr_t) p + 3U) & ~(uintptr_t) 3U);
  }
  printf("@DEC end\n");
  for (;;) { }
}

#endif /* APP_DECODE_BENCH */
