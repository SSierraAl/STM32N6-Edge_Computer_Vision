"""Calibration and test sets from the insect data set IP102 (letterbox like prep_data.py).
Writes work/ip102calib_u8_<S>.npy (the 300 calibration images of the training run, all from the train split)
and work/ip102eval_u8_<S>.npy + ip102eval_gt_<S>.npy (test split, evenly sampled, fixed shuffle so every prefix is representative).
usage: prep_ip102.py [size=256] [n_eval=500]"""
import sys, numpy as np, cv2
from pathlib import Path
W = Path(__file__).resolve().parents[1]
D = W.parent/"detection-runs"
S = int(sys.argv[1]) if len(sys.argv) > 1 else 256
NE = int(sys.argv[2]) if len(sys.argv) > 2 else 500
def load(p):
    """Read an image as RGB and letterbox it like prep_data.py. Returns the image, scale and offsets."""
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    r = min(S/h, S/w)
    nw, nh = round(w*r), round(h*r)
    dw, dh = (S-nw)//2, (S-nh)//2
    out = np.full((S, S, 3), 114, np.uint8)
    out[dh:dh+nh, dw:dw+nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, dw, dh, w, h
# The same 300 images the insect training run used for its own INT8 export, all from the train split.
cal = [Path(l.strip()) for l in (D/"ip102-20epochs/calibration-images.txt").read_text().splitlines() if l.strip()]
assert all("/train/" in str(p) for p in cal)
np.save(W/f"work/ip102calib_u8_{S}.npy", np.stack([load(p)[0] for p in cal]))
test = sorted((D/"ip102-data/images/test").glob("*.jpg"))
# Spread evenly over the sorted test split, then shuffled with a fixed seed, so that every prefix
# (for example the first 100 images used on the board) is representative as well.
idx = np.linspace(0, len(test)-1, NE).round().astype(int)
idx = idx[np.random.default_rng(42).permutation(len(idx))]
ev, gts = [], []
for p in (test[i] for i in idx):
    im, r, dw, dh, w, h = load(p)
    ev.append(im)
    rows = []
    f = D/"ip102-data/labels/test"/(p.stem+".txt")
    if f.exists():
        for line in f.read_text().splitlines():
            v = np.array(line.split(), np.float32)
            if len(v) == 5:
                rows.append([v[0], (v[1]-v[3]/2)*w*r+dw, (v[2]-v[4]/2)*h*r+dh, (v[1]+v[3]/2)*w*r+dw, (v[2]+v[4]/2)*h*r+dh])
    gts.append(np.array(rows, np.float32).reshape(-1, 5))
np.save(W/f"work/ip102eval_u8_{S}.npy", np.stack(ev))
np.save(W/f"work/ip102eval_gt_{S}.npy", np.array(gts, dtype=object), allow_pickle=True)
print("calib", len(cal), "eval", len(ev), "boxes", sum(len(g) for g in gts), "classes in eval", len({int(c) for g in gts for c in g[:, 0]}))
