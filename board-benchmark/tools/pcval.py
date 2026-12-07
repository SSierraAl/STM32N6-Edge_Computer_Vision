"""PC validation set: COCO val2017 images 565-764 (sorted file list, index 564..763), with labels.
Never used for calibration, range selection or the board test.
Importing the module builds the set once (work/pcval_u8.npy, work/pcval_gt.npy) and loads it.
usage: pcval.py <model.onnx> [...]   prints mAP50-95 of each model
"""
import numpy as np, cv2, onnxruntime as ort, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import score as SC
W = Path(__file__).resolve().parents[1]
S = 256
def _build():
    """Letterbox the 200 images to 256 px, convert their labels to pixel boxes and cache both in work/."""
    allimg = sorted((W/"data/val2017").glob("*.jpg"))
    lab = W/"data/coco/labels/val2017"
    X, G = [], []
    for p in allimg[564:764]:
        im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
        h, w = im.shape[:2]
        r = min(S/h, S/w)
        nw, nh = round(w*r), round(h*r)
        out = np.full((S, S, 3), 114, np.uint8)
        dw, dh = (S-nw)//2, (S-nh)//2
        out[dh:dh+nh, dw:dw+nw] = cv2.resize(im, (nw, nh))
        X.append(out)
        rows = []
        f = lab/(p.stem+".txt")
        if f.exists():
            for line in f.read_text().splitlines():
                v = np.array(line.split(), np.float32)
                if len(v) < 5:
                    continue
                if len(v) == 5:
                    x1, y1, x2, y2 = v[1]-v[3]/2, v[2]-v[4]/2, v[1]+v[3]/2, v[2]+v[4]/2
                else:  # polygon label (segment): use its bounding box
                    q = v[1:].reshape(-1, 2)
                    x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
                rows.append([v[0], x1*w*r+dw, y1*h*r+dh, x2*w*r+dw, y2*h*r+dh])
        G.append(np.array(rows, np.float32).reshape(-1, 5))
    np.save(W/"work/pcval_u8.npy", np.stack(X))
    np.save(W/"work/pcval_gt.npy", np.array(G, dtype=object), allow_pickle=True)
if not (W/"work/pcval_u8.npy").exists():
    _build()
VX = np.load(W/"work/pcval_u8.npy").transpose(0, 3, 1, 2).astype(np.float32) / 255
VG = list(np.load(W/"work/pcval_gt.npy", allow_pickle=True))
def evaluate(path, full=False):
    """Run an ONNX model on the 200 images and score it with score.py; returns mAP50-95, or all metrics if full=True."""
    so = ort.SessionOptions()
    so.log_severity_level = 3
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    o = [s.run(None, {"images": VX[i:i+1]}) for i in range(len(VX))]
    d = {f"out{j}": np.concatenate([b[j] for b in o]) for j in range(len(o[0]))}
    Z = type("Z", (), {"files": list(d), "__getitem__": lambda self, k: d[k]})()  # npz-like object, as score.assemble expects
    r = SC.score(SC.assemble(Z, S), VG)
    return r if full else r["mAP50-95"]
if __name__ == "__main__":
    for p in sys.argv[1:]:
        print(f"{evaluate(p):.4f}  {p}")
