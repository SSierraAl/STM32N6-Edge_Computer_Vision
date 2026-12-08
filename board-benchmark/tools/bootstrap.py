"""Paired bootstrap over the test images: how certain is the mAP50-95 difference between two board runs?
Labels: work/<EVAL>_gt_<size>.npy; EVAL defaults to eval, the COCO board test set (EVAL=ip102eval for the insect models).
usage: bootstrap.py <a.npz> <b.npz> [size] [resamples]   prints the difference (a - b) on all images and a 95 % interval"""
import os, sys, json, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import score as SC
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou, ap_per_class
W = Path(__file__).resolve().parents[1]
def per_image(npz, S, gts):
    """Match the detections of every image against its labels, kept per image so images can be resampled.

    Returns, per image: true-positive table for the IoU thresholds 0.5..0.95, confidences, predicted classes, true classes.
    NMS and matching are the same as in score.py.
    """
    y = SC.assemble(np.load(npz), S)[:len(gts)]
    iouv = torch.linspace(0.5, 0.95, 10)
    out = []
    for p, g in zip(ops.non_max_suppression(torch.from_numpy(y), conf_thres=0.001, iou_thres=0.7, max_det=300), gts):
        g = torch.from_numpy(np.asarray(g, np.float32)).reshape(-1, 5)
        c = torch.zeros(len(p), 10, dtype=torch.bool)
        if len(p) and len(g):
            iou = box_iou(g[:, 1:], p[:, :4]) * (g[:, 0:1] == p[:, 5])
            for i, t in enumerate(iouv):
                m = torch.nonzero(iou >= t)
                if len(m):
                    v = iou[m[:, 0], m[:, 1]]
                    m = m[v.argsort(descending=True)].numpy()
                    m = m[np.unique(m[:, 1], return_index=True)[1]]
                    m = m[np.unique(m[:, 0], return_index=True)[1]]
                    c[m[:, 1], i] = True
        out.append((c.numpy(), p[:, 4].numpy(), p[:, 5].numpy(), g[:, 0].numpy()))
    return out
def mAP(items, idx):
    """mAP50-95 over the images listed in idx (an image may appear several times)."""
    tp = np.concatenate([items[i][0] for i in idx])
    cf = np.concatenate([items[i][1] for i in idx])
    pc = np.concatenate([items[i][2] for i in idx])
    tc = np.concatenate([items[i][3] for i in idx])
    return float(ap_per_class(tp, cf, pc, tc)[5].mean())
def compare(a, b, S=256, R=400, seed=0):
    """Paired bootstrap of the mAP50-95 difference a - b over R resamples.

    Both runs are resampled with the same image indices, so only the variants differ, not the image mix.
    Returns the difference on all images, the 2.5 % and 97.5 % percentiles, the standard deviation and the image count.
    """
    gts = np.load(W/f"work/{os.environ.get('EVAL', 'eval')}_gt_{S}.npy", allow_pickle=True)  # EVAL=<prefix> as in score.py
    n = min(len(np.load(a)["out0"]), len(np.load(b)["out0"]), len(gts))
    gts = gts[:n]
    A, B = per_image(a, S, gts), per_image(b, S, gts)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(R):
        idx = rng.integers(0, n, n)
        d.append(mAP(A, idx) - mAP(B, idx))
    d = np.array(d)
    full = mAP(A, range(n)) - mAP(B, range(n))
    return {"diff": full, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "sd": float(d.std()), "n": n}
if __name__ == "__main__":
    S = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 400
    print(json.dumps(compare(sys.argv[1], sys.argv[2], S, R)))
