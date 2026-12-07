"""COCO-style mAP from raw head outputs (PC or board), matched like Ultralytics' validator.
usage: score.py <outputs.npz> [size] -> prints json   (EVAL=<prefix> scores against work/<prefix>_gt_<size>.npy)
"""
import sys, os, json, numpy as np, torch
from pathlib import Path
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou, ap_per_class
W = Path(__file__).resolve().parents[1]
def assemble(z, S):
    """Join the raw output tensors of one run into one array (images, 4 + classes, anchors).

    Works for the joint output and for the split outputs (xy, wh, classes) of PC and board runs.
    Boxes come first as (cx, cy, w, h), scaled from 0..1 to pixels; class scores follow.
    """
    arrs = [z[k] for k in sorted(k for k in z.files if k.startswith("out"))]
    fix = []
    for a in arrs:                                    # bring every tensor to (N, C, A): C is 2, 4, nc or nc+4 and always smaller than the anchor count A
        a = a.reshape(a.shape[0], *[d for d in a.shape[1:] if d != 1]) if a.ndim > 3 else a
        if a.shape[1] > a.shape[2]:
            a = a.transpose(0, 2, 1)
        fix.append(a)
    if len(fix) > 1:
        two = [a for a in fix if a.shape[1] == 2]
        rest = [a for a in fix if a.shape[1] != 2]
        if len(two) == 2:                              # xy has values spread over 0..1, wh is smaller on average -> keep export order by name
            fix = two + rest
        fix = sorted(fix, key=lambda a: a.shape[1] > 4)
    y = np.concatenate(fix, 1).astype(np.float32)
    assert y.shape[1] > 5, y.shape
    y[:, :4] *= S
    return y
def score(y, gts, conf_fixed=0.25):
    """COCO-style metrics of assembled outputs y against the labels gts (one [class, x1, y1, x2, y2] array per image).

    NMS and matching follow Ultralytics' validator (conf 0.001, IoU 0.7, at most 300 boxes), so the numbers are
    comparable with its mAP. Precision and recall are also given at the fixed confidence conf_fixed.
    """
    iouv = torch.linspace(0.5, 0.95, 10)
    tp, cf, pc, tc = [], [], [], []
    TP = FP = NGT = 0
    preds = ops.non_max_suppression(torch.from_numpy(y), conf_thres=0.001, iou_thres=0.7, max_det=300)
    for p, g in zip(preds, gts):
        g = torch.from_numpy(np.asarray(g, np.float32)).reshape(-1, 5)
        tc.append(g[:, 0])
        NGT += len(g)
        c = torch.zeros(len(p), 10, dtype=torch.bool)
        if len(p) and len(g):
            # Greedy matching as in Ultralytics' validator: per IoU threshold, highest IoU first, every label and
            # every detection used at most once, classes must agree.
            iou = box_iou(g[:, 1:], p[:, :4]) * (g[:, 0:1] == p[:, 5])
            for i, t in enumerate(iouv):
                m = torch.nonzero(iou >= t)
                if len(m):
                    v = iou[m[:, 0], m[:, 1]]
                    m = m[v.argsort(descending=True)].numpy()
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                    c[m[:, 1], i] = True
        k = p[:, 4] >= conf_fixed  # precision and recall at one fixed confidence (IoU 0.5), comparable between variants
        TP += int(c[k, 0].sum())
        FP += int((~c[k, 0]).sum())
        tp.append(c)
        cf.append(p[:, 4])
        pc.append(p[:, 5])
    r = ap_per_class(torch.cat(tp).numpy(), torch.cat(cf).numpy(), torch.cat(pc).numpy(), torch.cat(tc).numpy())
    ap = r[5]
    return {"mAP50-95": float(ap.mean()), "mAP50": float(ap[:, 0].mean()), "P_maxF1": float(r[2].mean()), "R_maxF1": float(r[3].mean()),
            "P@0.25": TP / max(TP + FP, 1), "R@0.25": TP / max(NGT, 1), "dets@0.25": TP + FP}
if __name__ == "__main__":
    S = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    z = np.load(sys.argv[1])
    y = assemble(z, S)
    gts = np.load(W/f"work/{os.environ.get('EVAL', 'eval')}_gt_{S}.npy", allow_pickle=True)[:len(y)]  # EVAL=<prefix> selects another test set
    res = score(y, gts)
    res["n_images"] = len(y)
    if "meta" in z.files:
        res["meta"] = json.loads(str(z["meta"]))
    print(json.dumps(res))
