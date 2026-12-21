"""Do the fidelity verdicts depend on the score threshold of the metrics?

The fidelity metrics (fidelity_board.py, fidelity_eval.py) use a score threshold of 0.25: detections for "F1 against FP32"
start there, and "box mIoU" and "class agreement" look at the anchors where FP32 reaches it. The threshold was set in
advance. This script repeats the paired comparisons with 0.10 and 0.50 and lists the verdicts next to those at 0.25.
The second threshold (0.05, anchors that enter the score error) and the IoU of a match (0.5) stay as they are.
Statistics as before: paired bootstrap of the mean per-image difference (10000 resamples), Wilcoxon signed-rank test,
Holm correction per metric within each family (16 comparisons of 8 Dec 2026, 6 cut-head comparisons of 15 Dec 2026).
usage: fidelity_thresholds.py <board-benchmark dir> <out.json>
"""
import sys, os, json, numpy as np, torch
from pathlib import Path
from scipy.stats import wilcoxon
W = Path(sys.argv[1])
sys.path.insert(0, str(W / "tools"))
import score as SC
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou

def xywh2xyxy(b):
    """Boxes (n, 4) from centre, width, height to corners (x1, y1, x2, y2)."""
    x, y, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 1)
def iou_pair(a, b):
    """IoU of box a[k] with box b[k], row by row (both as corners)."""
    lt = np.maximum(a[:, :2], b[:, :2]); rb = np.minimum(a[:, 2:], b[:, 2:])
    inter = np.clip(rb - lt, 0, None).prod(1)
    return inter / np.maximum((a[:, 2:] - a[:, :2]).prod(1) + (b[:, 2:] - b[:, :2]).prod(1) - inter, 1e-9)

def per_image(y, ref, thr):
    """The four fidelity values of every image for the output y against the FP32 output ref.

    thr is the score threshold for the detections and for the anchors that enter box mIoU and class agreement.
    """
    nms = lambda v: ops.non_max_suppression(torch.from_numpy(v.copy()), conf_thres=thr, iou_thres=0.7, max_det=300)
    det, ref_det = nms(y), nms(ref)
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
            m = torch.nonzero(iou >= 0.5); tp = 0
            if len(m):
                v = iou[m[:, 0], m[:, 1]]
                m = m[v.argsort(descending=True)].numpy()
                # the pairs are sorted by IoU, so np.unique keeps the best pair of every prediction, then one pair of every FP32 box
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
                tp = len(m)
            f1.append(0.0 if tp == 0 else 2 * (tp / len(p)) * (tp / len(g)) / (tp / len(p) + tp / len(g)))
        rs, bs = ref[i, 4:], y[i, 4:]
        rmax, bmax = rs.max(0), bs.max(0)
        # box and class agreement only where FP32 sees an object; the score error also where only the variant does
        rel = rmax >= thr
        if rel.any():
            miou.append(float(iou_pair(xywh2xyxy(ref[i, :4][:, rel].T), xywh2xyxy(y[i, :4][:, rel].T)).mean()))
            clsok.append(float((rs[:, rel].argmax(0) == bs[:, rel].argmax(0)).mean()))
        else:
            miou.append(np.nan); clsok.append(np.nan)
        sel = (rmax >= 0.05) | (bmax >= 0.05)
        scerr.append(float(np.abs(rmax[sel] - bmax[sel]).mean()) if sel.any() else np.nan)
    return {"f1": f1, "miou": miou, "sc_err": scerr, "cls_ok": clsok}

REF = {"coco256": ("work/yolov8n_256_fp32_host100.npz", 256), "coco320": ("work/yolov8n_320_fp32_host100.npz", 320),
       "ip102": ("work/ip102v8n_256_split_host.npz", 256)}
OLD = [("v8n_tflite_perchannel", "v8n_tflite_pertensor"), ("v8n_qdq_split", "v8n_qdq_minmax"), ("v8n_split_percentile", "v8n_qdq_split"),
       ("v8n_split_entropy", "v8n_qdq_split"), ("v8n_split_taac", "v8n_qdq_split"), ("v8n_split_minmax_silu6", "v8n_qdq_split"),
       ("v8n_split_percentile_silu6", "v8n_split_percentile"), ("v8n_dsplit_percentile", "v8n_split_percentile"),
       ("v8n_dsplit_percentile_silu6_sig8", "v8n_split_percentile_silu6"), ("v8n_dsplit_percentile_silu6_sig6", "v8n_dsplit_percentile_silu6_sig8"),
       ("v8n_split_brecq_percentile_silu6", "v8n_split_percentile_silu6"), ("v8n_split_qattop16_percentile", "v8n_split_percentile"),
       ("v8n_split_quark_adaquant_silu6", "v8n_split_minmax_silu6"), ("v8n_qdq_split_expsoftmax", "v8n_qdq_split"),
       ("v8n_qdq_decodefloat", "v8n_qdq_minmax"), ("v8n_dsplit_percentile_silu6_sig8", "v8n_tflite_pertensor")]
CUT = [("v8n_cut_split_percentile_silu6", "v8n_split_percentile_silu6"), ("v8n_cut_split_percentile_silu6", "v8n_dsplit_percentile_silu6_sig8"),
       ("v8n_320_cut_split_minmax", "v8n_320_qdq_split"), ("v8n_320_cut_split_percentile_silu6", "v8n_320_cut_split_minmax"),
       ("v8n_320_cut_split_percentile_silu6", "v8n_320_qdq_split"), ("ip102_cut_ip102_percentile_silu6", "ip102_split_ip102_percentile")]
group = lambda n: "ip102" if n.startswith("ip102") else ("coco320" if "_320_" in n else "coco256")
refs = {k: SC.assemble(np.load(W / f), s)[:100] for k, (f, s) in REF.items()}
def load(n):
    """Joint output of variant n on its 100 test images: the decoded file of a cut-head run if there is one, else board.npz."""
    d = W / "variants" / n
    f = d / "board_decoded.npz" if (d / "board_decoded.npz").exists() else d / "board.npz"
    return SC.assemble(np.load(f), REF[group(n)][1])[:100]
names = sorted({n for p in OLD + CUT for n in p})
out = {"thresholds": [0.1, 0.25, 0.5], "per_variant": {}, "comparisons": []}
rng = np.random.default_rng(0)
for thr in out["thresholds"]:
    M = {n: per_image(load(n), refs[group(n)], thr) for n in names}
    out["per_variant"][str(thr)] = {n: {k: float(np.nanmean(v)) for k, v in m.items()} for n, m in M.items()}
    for fam, pairs in (("8 Dec (16)", OLD), ("cut head (6)", CUT)):
        for metric, better in (("f1", 1), ("sc_err", -1), ("miou", 1)):
            rows = []
            for a, b in pairs:
                x, y = np.array(M[a][metric], float), np.array(M[b][metric], float)
                ok = ~(np.isnan(x) | np.isnan(y)); dd = (x - y)[ok]; n = len(dd)
                lo, hi = np.percentile(dd[rng.integers(0, n, (10000, n))].mean(1), [2.5, 97.5])
                # with at most 5 differences other than zero the test is skipped and p is set to 1
                p = wilcoxon(dd[dd != 0]).pvalue if (dd != 0).sum() > 5 else 1.0
                rows.append([a, b, float(dd.mean()), float(lo), float(hi), float(p), n])
            # Holm: the k-th smallest p-value (k from 0) times m - k, capped at 1 and never below the value before it
            order = np.argsort([r[5] for r in rows]); m = len(rows); adj = [0.0] * m; run = 0.0
            for k, i in enumerate(order):
                run = max(run, min(1.0, (m - k) * rows[i][5])); adj[i] = run
            for r, pa in zip(rows, adj):
                a, b, mean, lo, hi, p, n = r
                verdict = "confirmed" if (lo > 0 or hi < 0) and pa < 0.05 else ("bootstrap only" if (lo > 0 or hi < 0) else "not confirmed")
                out["comparisons"].append(dict(threshold=thr, family=fam, metric=metric, a=a, b=b, diff=mean, lo=lo, hi=hi, p=p, p_holm=pa, n=n,
                                               verdict=verdict, direction="equal" if mean == 0 else ("better" if mean * better > 0 else "worse")))
    print("threshold", thr, "done", flush=True)
json.dump(out, open(sys.argv[2], "w"), indent=1)
