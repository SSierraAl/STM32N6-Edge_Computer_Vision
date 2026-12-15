/**
 * @file    yolo_cut_decode.c
 * @brief   Decoding of a "cut head" YOLOv8 / YOLO11 detector on the CPU, see yolo_cut_decode.h.
 */
#include "yolo_cut_decode.h"
#include <math.h>
#include <stdlib.h>

/* value of channel c at cell i (0 .. h*w-1) */
static inline int8_t at(const int8_t *t, ycd_layout_t layout, int32_t c, int32_t i, int32_t channels, int32_t cells)
{
  return (layout == YCD_LAYOUT_HWC) ? t[i * channels + c] : t[c * cells + i];
}

int32_t ycd_decode(const ycd_level_t *lv, int32_t n_levels, const ycd_cfg_t *cfg,
                   ycd_det_t *out, int32_t max_out, int32_t *n_pass)
{
  int32_t n = 0, passed = 0, anchor0 = 0;
  /* score > conf  <=>  logit > log(conf / (1 - conf)); compared on the INT8 value below */
  const float logit_thr = logf(cfg->conf / (1.0f - cfg->conf));

  for (int32_t l = 0; l < n_levels; l++)
  {
    const ycd_level_t *L = &lv[l];
    const int32_t cells = L->h * L->w;
    float sig[256];                    /* sigmoid of every possible INT8 class value */
    float ex[256];                     /* exp(-box_scale * k), k = distance of a bin to the largest bin of its side */

    /* first INT8 value that can pass; one step of margin, the exact test on the float score follows */
    int32_t q_thr = (int32_t) floorf(logit_thr / L->cls_scale) + L->cls_zp;
    if (q_thr < -128) { q_thr = -128; }
    for (int32_t q = -128; q < 128; q++)
    {
      sig[q + 128] = 1.0f / (1.0f + expf(-L->cls_scale * (float) (q - L->cls_zp)));
    }
    for (int32_t k = 0; k < 256; k++)
    {
      ex[k] = expf(-L->box_scale * (float) k);
    }

    for (int32_t i = 0; i < cells; i++)
    {
      /* best class of this anchor on the INT8 values (first one wins a tie) */
      int32_t best = -129, best_c = 0;
      if (cfg->layout == YCD_LAYOUT_HWC)
      {
        const int8_t *p = &L->cls[i * cfg->nc];
        for (int32_t c = 0; c < cfg->nc; c++) { if (p[c] > best) { best = p[c]; best_c = c; } }
      }
      else
      {
        for (int32_t c = 0; c < cfg->nc; c++)
        {
          const int32_t v = L->cls[c * cells + i];
          if (v > best) { best = v; best_c = c; }
        }
      }
      if (best < q_thr) { continue; }
      const float score = sig[best + 128];
      if (!(score > cfg->conf)) { continue; }
      passed++;
      if (n >= max_out) { continue; }

      /* DFL: expectation of the bin index under the softmax of the 16 bins, for left, top, right, bottom */
      float dist[4];
      for (int32_t s = 0; s < 4; s++)
      {
        int32_t q[YCD_REG_MAX], qmax = -129;
        for (int32_t b = 0; b < YCD_REG_MAX; b++)
        {
          q[b] = at(L->box, cfg->layout, s * YCD_REG_MAX + b, i, 4 * YCD_REG_MAX, cells);
          if (q[b] > qmax) { qmax = q[b]; }
        }
        float sum = 0.0f, acc = 0.0f;
        for (int32_t b = 0; b < YCD_REG_MAX; b++)
        {
          const float e = ex[qmax - q[b]];
          sum += e;
          acc += e * (float) b;
        }
        dist[s] = acc / sum;           /* in grid cells */
      }
      const float ax = (float) (i % L->w) + 0.5f, ay = (float) (i / L->w) + 0.5f;
      const float x1 = ax - dist[0], y1 = ay - dist[1], x2 = ax + dist[2], y2 = ay + dist[3];
      ycd_det_t *d = &out[n++];
      d->cx = 0.5f * (x1 + x2) * (float) L->stride;
      d->cy = 0.5f * (y1 + y2) * (float) L->stride;
      d->w = (x2 - x1) * (float) L->stride;
      d->h = (y2 - y1) * (float) L->stride;
      d->score = score;
      d->cls = best_c;
      d->anchor = anchor0 + i;
    }
    anchor0 += cells;
  }
  if (n_pass != NULL) { *n_pass = passed; }
  return n;
}

static int by_score_desc(const void *a, const void *b)
{
  const ycd_det_t *x = (const ycd_det_t *) a, *y = (const ycd_det_t *) b;
  if (x->score > y->score) { return -1; }
  if (x->score < y->score) { return 1; }
  return (x->anchor > y->anchor) - (x->anchor < y->anchor);   /* fixed order for equal scores */
}

static float iou(const ycd_det_t *a, const ycd_det_t *b)
{
  const float ax1 = a->cx - 0.5f * a->w, ay1 = a->cy - 0.5f * a->h, ax2 = a->cx + 0.5f * a->w, ay2 = a->cy + 0.5f * a->h;
  const float bx1 = b->cx - 0.5f * b->w, by1 = b->cy - 0.5f * b->h, bx2 = b->cx + 0.5f * b->w, by2 = b->cy + 0.5f * b->h;
  const float iw = fminf(ax2, bx2) - fmaxf(ax1, bx1), ih = fminf(ay2, by2) - fmaxf(ay1, by1);
  if (iw <= 0.0f || ih <= 0.0f) { return 0.0f; }
  const float inter = iw * ih;
  return inter / (a->w * a->h + b->w * b->h - inter);
}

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
    if (keep) { d[kept++] = d[i]; }
  }
  return kept;
}
