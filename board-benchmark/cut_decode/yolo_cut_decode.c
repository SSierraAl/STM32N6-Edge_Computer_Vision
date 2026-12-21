/**
 * @file    yolo_cut_decode.c
 * @brief   Decoding of a "cut head" YOLOv8 / YOLO11 detector on the CPU, see yolo_cut_decode.h.
 */
#include "yolo_cut_decode.h"
#include <math.h>
#include <stdlib.h>

/* Build the tables in ctx for the scales lv and the settings cfg. Returns 0, or -1 if the model exceeds the limits. */
int32_t ycd_init(ycd_ctx_t *ctx, const ycd_level_t *lv, int32_t n_levels, const ycd_cfg_t *cfg)
{
  /* the class index is stored as int16 (best_c) */
  if (n_levels > YCD_MAX_LEVELS || cfg->nc > 32767) { return -1; }
  ctx->cfg = *cfg;
  ctx->n_levels = n_levels;
  /* score > conf  <=>  logit > log(conf / (1 - conf)); compared on the INT8 value in ycd_decode */
  const float logit_thr = logf(cfg->conf / (1.0f - cfg->conf));
  for (int32_t l = 0; l < n_levels; l++)
  {
    if (lv[l].h * lv[l].w > YCD_MAX_CELLS) { return -1; }
    /* first INT8 value that can pass; one step of margin, the exact test on the float score follows in ycd_decode */
    int32_t q_thr = (int32_t) floorf(logit_thr / lv[l].cls_scale) + lv[l].cls_zp;
    ctx->q_thr[l] = (q_thr < -128) ? -128 : q_thr;
    /* sigmoid of every possible INT8 class value, index q + 128 */
    for (int32_t q = -128; q < 128; q++)
    {
      ctx->sig[l][q + 128] = 1.0f / (1.0f + expf(-lv[l].cls_scale * (float) (q - lv[l].cls_zp)));
    }
    /* exp of every possible distance between two INT8 bin values (0..255), see the softmax in ycd_decode */
    for (int32_t k = 0; k < 256; k++)
    {
      ctx->ex[l][k] = expf(-lv[l].box_scale * (float) k);
    }
  }
  return 0;
}

/* Largest class value and its class for every cell of one scale (the first class wins a tie). */
static void best_class(ycd_ctx_t *ctx, const ycd_level_t *L, int32_t cells)
{
  const int32_t nc = ctx->cfg.nc;
  int8_t *best = ctx->best;
  int16_t *best_c = ctx->best_c;
  if (ctx->cfg.layout == YCD_LAYOUT_HWC)
  {
    for (int32_t i = 0; i < cells; i++)
    {
      const int8_t *p = &L->cls[i * nc];
      int8_t b = p[0];
      int16_t bc = 0;
      for (int32_t c = 1; c < nc; c++) { if (p[c] > b) { b = p[c]; bc = (int16_t) c; } }
      best[i] = b;
      best_c[i] = bc;
    }
  }
  else
  {
    /* one class plane after the other: every plane is read front to back */
    const int8_t *p = L->cls;
    for (int32_t i = 0; i < cells; i++) { best[i] = p[i]; best_c[i] = 0; }
    for (int32_t c = 1; c < nc; c++)
    {
      p += cells;
      for (int32_t i = 0; i < cells; i++) { if (p[i] > best[i]) { best[i] = p[i]; best_c[i] = (int16_t) c; } }
    }
  }
}

/* Decode one image: score filter on the INT8 class values, then DFL and box only for the anchors that pass.
   Returns the number of detections written to out; boxes are in input pixels. */
int32_t ycd_decode(ycd_ctx_t *ctx, const ycd_level_t *lv, ycd_det_t *out, int32_t max_out, int32_t *n_pass)
{
  int32_t n = 0, passed = 0, anchor0 = 0;
  const float conf = ctx->cfg.conf;

  for (int32_t l = 0; l < ctx->n_levels; l++)
  {
    const ycd_level_t *L = &lv[l];
    const int32_t cells = L->h * L->w;
    const int32_t q_thr = ctx->q_thr[l];
    const float *sig = ctx->sig[l], *ex = ctx->ex[l];

    best_class(ctx, L, cells);
    for (int32_t i = 0; i < cells; i++)
    {
      const int32_t best = ctx->best[i];
      /* integer test first: anchors clearly below the threshold need no table lookup and no float operation */
      if (best < q_thr) { continue; }
      const float score = sig[best + 128];
      if (!(score > conf)) { continue; }
      passed++;
      /* out is full: the anchor is still counted in n_pass, but not decoded */
      if (n >= max_out) { continue; }

      /* DFL: expectation of the bin index under the softmax of the 16 bins, for left, top, right, bottom */
      float dist[4];
      for (int32_t s = 0; s < 4; s++)
      {
        int32_t q[YCD_REG_MAX], qmax = -129;
        for (int32_t b = 0; b < YCD_REG_MAX; b++)
        {
          const int32_t ch = s * YCD_REG_MAX + b;
          q[b] = (ctx->cfg.layout == YCD_LAYOUT_HWC) ? L->box[i * 4 * YCD_REG_MAX + ch] : L->box[ch * cells + i];
          if (q[b] > qmax) { qmax = q[b]; }
        }
        float sum = 0.0f, acc = 0.0f;
        for (int32_t b = 0; b < YCD_REG_MAX; b++)
        {
          /* softmax relative to the largest bin: exp(x_b - x_max) from the table, so the largest term is 1 */
          const float e = ex[qmax - q[b]];
          sum += e;
          acc += e * (float) b;
        }
        dist[s] = acc / sum;           /* in grid cells */
      }
      /* anchor point = centre of cell i (row-major), in grid cells; the stride turns grid cells into pixels */
      const float ax = (float) (i % L->w) + 0.5f, ay = (float) (i / L->w) + 0.5f;
      const float x1 = ax - dist[0], y1 = ay - dist[1], x2 = ax + dist[2], y2 = ay + dist[3];
      ycd_det_t *d = &out[n++];
      d->cx = 0.5f * (x1 + x2) * (float) L->stride;
      d->cy = 0.5f * (y1 + y2) * (float) L->stride;
      d->w = (x2 - x1) * (float) L->stride;
      d->h = (y2 - y1) * (float) L->stride;
      d->score = score;
      d->cls = ctx->best_c[i];
      d->anchor = anchor0 + i;
    }
    anchor0 += cells;
  }
  if (n_pass != NULL) { *n_pass = passed; }
  return n;
}

/* Order for qsort in ycd_nms: higher score first, equal scores by anchor index. */
static int by_score_desc(const void *a, const void *b)
{
  const ycd_det_t *x = (const ycd_det_t *) a, *y = (const ycd_det_t *) b;
  if (x->score > y->score) { return -1; }
  if (x->score < y->score) { return 1; }
  return (x->anchor > y->anchor) - (x->anchor < y->anchor);   /* fixed order for equal scores */
}

/* Intersection over union of two boxes given as centre, width and height; 0 if they do not overlap. */
static float iou(const ycd_det_t *a, const ycd_det_t *b)
{
  const float ax1 = a->cx - 0.5f * a->w, ay1 = a->cy - 0.5f * a->h, ax2 = a->cx + 0.5f * a->w, ay2 = a->cy + 0.5f * a->h;
  const float bx1 = b->cx - 0.5f * b->w, by1 = b->cy - 0.5f * b->h, bx2 = b->cx + 0.5f * b->w, by2 = b->cy + 0.5f * b->h;
  const float iw = fminf(ax2, bx2) - fmaxf(ax1, bx1), ih = fminf(ay2, by2) - fmaxf(ay1, by1);
  if (iw <= 0.0f || ih <= 0.0f) { return 0.0f; }
  const float inter = iw * ih;
  return inter / (a->w * a->h + b->w * b->h - inter);
}

/* Greedy NMS per class, in place. Returns the number of kept detections, which then stand at the start of d. */
int32_t ycd_nms(ycd_det_t *d, int32_t n, float iou_thr, int32_t max_keep)
{
  int32_t kept = 0;
  qsort(d, (size_t) n, sizeof(ycd_det_t), by_score_desc);
  for (int32_t i = 0; i < n && kept < max_keep; i++)
  {
    int32_t keep = 1;
    for (int32_t k = 0; k < kept; k++)
    {
      if (d[k].cls == d[i].cls && iou(&d[k], &d[i]) > iou_thr) { keep = 0; break; }
    }
    /* kept <= i, so this never overwrites a detection that is still to be visited */
    if (keep) { d[kept++] = d[i]; }
  }
  return kept;
}
