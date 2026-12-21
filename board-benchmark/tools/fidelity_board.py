"""Fidelity of board outputs against the FP32 model on the same 100 COCO test images.

Idea: every quantized variant tries to reproduce the FP32 model. Comparing each board output with the FP32
output on the same image removes the large image-to-image variance of mAP against ground truth, so paired
differences between variants become measurable with the existing 100 images.

Per image and variant:
  f1      detection F1 against the FP32 detections (conf >= 0.25, NMS 0.7, same class, IoU >= 0.5)
  miou    mean IoU of the board box and the FP32 box at the same anchor, over anchors where FP32 max score >= 0.25
  sc_err  mean |score_board - score_fp32| of the max class score, over anchors where either is >= 0.05
  cls_ok  share of those anchors (FP32 >= 0.25) whose arg-max class agrees with FP32
usage: fidelity_board.py <board-benchmark dir> <out.json> < list of variant names (one per line)
For cut-head variants and other test sets use fidelity_eval.py, which takes the output files and the reference explicitly.
"""
import sys, os, json, numpy as np, torch
from pathlib import Path
W = Path(sys.argv[1])
sys.path.insert(0, str(W / "tools"))
import score as SC
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou

S = 256
def xywh2xyxy(b):
    """Boxes (n, 4) from centre, width, height to corners (x1, y1, x2, y2)."""
    x, y, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)
def iou_pair(a, b):
    """IoU of box a[k] with box b[k], row by row (both as corners)."""
    lt = np.maximum(a[:, :2], b[:, :2]); rb = np.minimum(a[:, 2:], b[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(1)
    ua = (a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter
    return inter / np.maximum(ua, 1e-9)

ref = SC.assemble(np.load(W / "work/yolov8n_256_fp32_host100.npz"), S)[:100]
ref_det = ops.non_max_suppression(torch.from_numpy(ref.copy()), conf_thres=0.25, iou_thres=0.7, max_det=300)

def per_image(y):
    """The four fidelity values of every image for one joint output y (N, 4 + nc, A), against the FP32 reference.

    Images without an anchor to compare get NaN in that metric and are left out of the mean.
    """
    det = ops.non_max_suppression(torch.from_numpy(y.copy()), conf_thres=0.25, iou_thres=0.7, max_det=300)
    f1, miou, scerr, clsok = [], [], [], []
    for i in range(len(y)):
        p, g = det[i], ref_det[i]
        if len(g) == 0 and len(p) == 0:
            f1.append(1.0)
        elif len(g) == 0 or len(p) == 0:
            f1.append(0.0)
        else:
            iou = box_iou(g[:, :4], p[:, :4]) * (g[:, 5:6] == p[:, 5].unsqueeze(0))
            # greedy one-to-one matching, highest IoU first
            m = torch.nonzero(iou >= 0.5)
            tp = 0
            if len(m):
                v = iou[m[:, 0], m[:, 1]]
                m = m[v.argsort(descending=True)].numpy()
                # the pairs are sorted by IoU, so np.unique keeps the best pair of every prediction, then one pair of every FP32 box
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
                tp = len(m)
            prec, rec = tp / len(p), tp / len(g)
            f1.append(0.0 if tp == 0 else 2 * prec * rec / (prec + rec))
        rs, bs = ref[i, 4:], y[i, 4:]
        rmax, bmax = rs.max(0), bs.max(0)
        # box and class agreement only where FP32 sees an object; the score error also where only the variant does
        rel = rmax >= 0.25
        if rel.any():
            miou.append(float(iou_pair(xywh2xyxy(ref[i, :4][:, rel].T),
                                       xywh2xyxy(y[i, :4][:, rel].T)).mean()))
            clsok.append(float((rs[:, rel].argmax(0) == bs[:, rel].argmax(0)).mean()))
        else:
            miou.append(np.nan); clsok.append(np.nan)
        sel = (rmax >= 0.05) | (bmax >= 0.05)
        scerr.append(float(np.abs(rmax[sel] - bmax[sel]).mean()) if sel.any() else np.nan)
    return {"f1": f1, "miou": miou, "sc_err": scerr, "cls_ok": clsok}

names = [l.strip() for l in sys.stdin if l.strip()]
out = {}
for n in names:
    f = W / "variants" / n / "board.npz"
    if not f.exists():
        print("missing", n, file=sys.stderr); continue
    y = SC.assemble(np.load(f), S)[:100]
    r = per_image(y)
    res = json.load(open(W / "variants" / n / "result.json"))
    r["mAP"] = res["mAP50-95"]; r["ms"] = res["ms"]
    out[n] = r
    print(n, "mAP %.3f  F1vsFP32 %.4f  mIoU %.4f  scoreErr %.4f  clsAgree %.4f" % (
        r["mAP"], np.mean(r["f1"]), np.nanmean(r["miou"]), np.nanmean(r["sc_err"]), np.nanmean(r["cls_ok"])), flush=True)
json.dump(out, open(sys.argv[2], "w"))
