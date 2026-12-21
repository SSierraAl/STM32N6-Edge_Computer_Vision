/**
 * @file    yolo_cut_decode.h
 * @brief   Decoding of a "cut head" YOLOv8 / YOLO11 detector on the CPU (plain C99, no dependencies).
 *
 * A cut-head model ends after the last convolution of each head branch. Per scale (stride 8, 16, 32) it returns
 *   - one box tensor  with 4 x 16 = 64 channels (DFL bins of the distances left, top, right, bottom) and
 *   - one class tensor with nc channels (logits),
 * both INT8 with their own scale and zero point. This module does the rest of the head:
 *   1. score threshold directly on the INT8 class logits (sigmoid is monotone, so no sigmoid per anchor),
 *   2. for the anchors that pass: sigmoid of the best class from a 256-entry table,
 *      DFL softmax and expectation from a 256-entry exp table, distance-to-box
 *      (both tables are built once by ycd_init, so no exp is evaluated per image),
 *   3. optional greedy NMS per class.
 * The result equals tools/decode_cut.py followed by a confidence filter (checked by tools/decode_cut_c_check.py).
 */
#ifndef YOLO_CUT_DECODE_H
#define YOLO_CUT_DECODE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define YCD_REG_MAX 16                 /* DFL bins per box side */

/** Memory layout of a tensor. HWC: all channels of a cell lie together. CHW: one plane of h x w cells per channel. */
typedef enum { YCD_LAYOUT_HWC = 0, YCD_LAYOUT_CHW = 1 } ycd_layout_t;

/** One scale of the head: the two INT8 output tensors of the network and their quantization. */
typedef struct
{
  const int8_t *box;                   /* 64 channels, h x w cells */
  const int8_t *cls;                   /* nc channels, h x w cells */
  float box_scale;  int32_t box_zp;    /* real = box_scale * (q - box_zp) */
  float cls_scale;  int32_t cls_zp;
  int32_t h, w;                        /* grid size, e.g. 32 x 32 for stride 8 at 256 px */
  int32_t stride;                      /* 8, 16 or 32 */
} ycd_level_t;

/** Settings of the decoder, fixed for one model and one threshold (ycd_init copies them into the context). */
typedef struct
{
  int32_t nc;                          /* number of classes */
  ycd_layout_t layout;                 /* memory layout of the tensors */
  float conf;                          /* keep anchors whose best class score is greater than conf */
} ycd_cfg_t;

/* Limits of the fixed-size tables in ycd_ctx_t; ycd_init returns -1 for a model that exceeds them. */
#define YCD_MAX_LEVELS 3
#define YCD_MAX_CELLS  6400            /* largest grid: 80 x 80 (640 px at stride 8) */

/** Tables and work space, filled once by ycd_init for a model and a threshold (about 32 KiB). */
typedef struct
{
  ycd_cfg_t cfg;
  int32_t n_levels;
  int32_t q_thr[YCD_MAX_LEVELS];       /* smallest INT8 class value that can pass the threshold */
  float sig[YCD_MAX_LEVELS][256];      /* sigmoid of every INT8 class value */
  float ex[YCD_MAX_LEVELS][256];       /* exp(-box_scale * k): weight of a DFL bin k steps below the largest bin */
  int8_t best[YCD_MAX_CELLS];          /* per cell of the current scale: largest class value ... */
  int16_t best_c[YCD_MAX_CELLS];       /* ... and its class */
} ycd_ctx_t;

/** One detection in input pixels: box centre, width, height, score and class. */
typedef struct
{
  float cx, cy, w, h;
  float score;
  int32_t cls;
  int32_t anchor;                      /* running anchor index (stride 8 first, row-major), for checks */
} ycd_det_t;

/**
 * Build the tables. Call once after the network is loaded (the scales and zero points of lv are used, not the data)
 * and again only if the threshold changes. Returns 0, or -1 if the model does not fit the limits above.
 */
int32_t ycd_init(ycd_ctx_t *ctx, const ycd_level_t *lv, int32_t n_levels, const ycd_cfg_t *cfg);

/**
 * Decode all scales of one image. Returns the number of detections written to out (at most max_out; further ones are
 * dropped). n_pass, if not NULL, receives the number of anchors that passed the threshold (also those that were dropped).
 */
int32_t ycd_decode(ycd_ctx_t *ctx, const ycd_level_t *lv, ycd_det_t *out, int32_t max_out, int32_t *n_pass);

/**
 * Greedy NMS per class, in place: sorts by score (descending) and keeps a box unless it overlaps an already kept box
 * of the same class with IoU greater than iou_thr. Returns the number of kept detections (at the start of d).
 */
int32_t ycd_nms(ycd_det_t *d, int32_t n, float iou_thr, int32_t max_keep);

#ifdef __cplusplus
}
#endif

#endif /* YOLO_CUT_DECODE_H */
