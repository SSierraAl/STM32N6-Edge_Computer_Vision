"""Build calibration and test sets from COCO val2017 (letterbox to the input size, pad value 114 as in Ultralytics).

Images come from the sorted file list: index 0..299 -> work/calib_u8_<S>.npy (calibration),
index 300..300+n-1 -> work/<prefix>_u8_<S>.npy with labels in work/<prefix>_gt_<S>.npy (test).
usage: prep_data.py [size=256] [n_test=200] [prefix=eval]   (a prefix other than eval leaves the calibration set alone)
"""
import sys, numpy as np, cv2
from pathlib import Path
W = Path(__file__).resolve().parents[1]
S = int(sys.argv[1]) if len(sys.argv) > 1 else 256
imgs = sorted((W/"data/val2017").glob("*.jpg"))
lab = W/"data/coco/labels/val2017"
def letterbox(im):
    """Fit im into S x S with its aspect ratio kept, centred, rest grey (114). Returns the image, scale and offsets."""
    h, w = im.shape[:2]
    r = min(S/h, S/w)
    nw, nh = round(w*r), round(h*r)
    im2 = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (S-nw)//2, (S-nh)//2  # centred with grey 114 as in Ultralytics, so PC, board and training see the same input
    out = np.full((S, S, 3), 114, np.uint8)
    out[dh:dh+nh, dw:dw+nw] = im2
    return out, r, dw, dh, w, h
def load(p):
    """Read an image file as RGB and letterbox it."""
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    return letterbox(im)
NC, NE = 300, int(sys.argv[2]) if len(sys.argv) > 2 else 200
PFX = sys.argv[3] if len(sys.argv) > 3 else "eval"  # third argument: other name for the test set, calibration set is then left alone
if PFX == "eval":
    np.save(W/f"work/calib_u8_{S}.npy", np.stack([load(p)[0] for p in imgs[:NC]]))
ev, gts = [], []
for p in imgs[NC:NC+NE]:
    im, r, dw, dh, w, h = load(p)
    ev.append(im)
    f = lab/(p.stem+".txt")
    g = np.zeros((0, 5), np.float32)
    if f.exists() and f.stat().st_size:
        rows = []
        for line in f.read_text().splitlines():
            v = np.array(line.split(), np.float32)
            c, pts = v[0], v[1:].reshape(-1, 2)
            if len(v) == 5:
                cx, cy, bw, bh = v[1:]
                x1, y1, x2, y2 = cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2
            else:  # polygon label (segment): use its bounding box
                x1, y1, x2, y2 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
            rows.append([c, x1*w*r+dw, y1*h*r+dh, x2*w*r+dw, y2*h*r+dh])
        g = np.array(rows, np.float32).reshape(-1, 5)
    gts.append(g)
np.save(W/f"work/{PFX}_u8_{S}.npy", np.stack(ev))
np.save(W/f"work/{PFX}_gt_{S}.npy", np.array(gts, dtype=object), allow_pickle=True)
print(S, PFX, len(ev), sum(len(g) for g in gts), "gt boxes")
