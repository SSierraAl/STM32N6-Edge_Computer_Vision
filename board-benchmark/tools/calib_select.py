"""Data-aware calibration: which images should be used to calibrate? (budget-limited, automatic)
Compares on the PC (validation images 565-764, never the board test images 301-500):
  all 300 pool images | 5 random draws of 96 | diversity-based 96 with protected rare cases | adaptive growth 32 -> 96 with stop rule
Writes work/<model>_256_split_div<budget>_qdq.onnx and work/<model>_256_calib_select_report.json
(its diverse_idx list is reused by quark_quant.py).
usage: calib_select.py <model> [budget]
"""
import sys, json, time, numpy as np, onnx, onnxruntime as ort, cv2
from pathlib import Path
from onnx import numpy_helper
from onnxruntime.quantization import quantize_static, CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
sys.path.insert(0, str(Path(__file__).parent))
import score as SC
W = Path(__file__).resolve().parents[1]
M = sys.argv[1]
B = int(sys.argv[2]) if len(sys.argv) > 2 else 96
S = 256
fp = str(W/f"work/{M}_{S}_split.onnx")
allimg = sorted((W/"data/val2017").glob("*.jpg"))
lab = W/"data/coco/labels/val2017"
pool = np.load(W/f"work/calib_u8_{S}.npy")
prep = lambda u: u.transpose(0, 3, 1, 2).astype(np.float32) / 255
def lb(p):
    """Read an image as RGB and letterbox it to S x S (pad 114). Returns the image, scale and offsets for the labels."""
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    r = min(S/h, S/w)
    nw, nh = round(w*r), round(h*r)
    out = np.full((S, S, 3), 114, np.uint8)
    dw, dh = (S-nw)//2, (S-nh)//2
    out[dh:dh+nh, dw:dw+nw] = cv2.resize(im, (nw, nh))
    return out, r, dw, dh, w, h
def boxes(p, r, dw, dh, w, h):
    """Read the YOLO label file of image p as [class, x1, y1, x2, y2] in letterboxed pixels (polygons become their bounding box)."""
    f = lab/(p.stem+".txt")
    rows = []
    if f.exists():
        for line in f.read_text().splitlines():
            v = np.array(line.split(), np.float32)
            if len(v) < 5:
                continue
            if len(v) == 5:
                x1, y1, x2, y2 = v[1]-v[3]/2, v[2]-v[4]/2, v[1]+v[3]/2, v[2]+v[4]/2
            else:
                q = v[1:].reshape(-1, 2)
                x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
            rows.append([v[0], x1*w*r+dw, y1*h*r+dh, x2*w*r+dw, y2*h*r+dh])
    return np.array(rows, np.float32).reshape(-1, 5)
# validation set for the PC comparison: sorted val2017 index 564..763, the same images as pcval.py
vx, vg = [], []
for p in allimg[564:764]:
    im, *t = lb(p)
    vx.append(im)
    vg.append(boxes(p, *t))
VX = prep(np.stack(vx))
so = ort.SessionOptions()
so.log_severity_level = 3
def evaluate(path):
    """mAP50-95 of an ONNX model on the 200 PC validation images."""
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    o = [s.run(None, {"images": VX[i:i+1]}) for i in range(len(VX))]
    # score.assemble expects an npz-like object (attribute `files` and item access): Z2 below wraps the dict.
    # The object z is a leftover and not used.
    z = type("Z", (), {})()
    d = {f"out{j}": np.concatenate([b[j] for b in o]) for j in range(3)}
    z.files = list(d)
    z.__getitem__ = lambda self, k: d[k]
    return SC.score(SC.assemble(type("Z2", (), {"files": list(d), "__getitem__": lambda self, k: d[k]})(), S), vg)["mAP50-95"]
class R(CalibrationDataReader):
    """Calibration reader that feeds the pool images with the given indices, one at a time."""
    def __init__(s, idx):
        """idx: indices of the pool images to feed, in this order."""
        s.idx, s.i = list(idx), 0
    def get_next(s):
        """Return the next image as a float NCHW input (0..1), or None when all images are used."""
        if s.i >= len(s.idx):
            return None
        a = prep(pool[s.idx[s.i]:s.idx[s.i]+1])
        s.i += 1
        return {"images": a}
def quant(idx, dst):
    """MinMax QDQ quantization in the ST scheme, calibrated only with the pool images idx. Returns dst."""
    quantize_static(fp, dst, R(idx), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, extra_options={"ActivationSymmetric": False, "WeightSymmetric": True})
    return dst
def scales(path):
    """Scales of all activation QuantizeLinear nodes of a QDQ model, in graph order (weights excluded)."""
    m = onnx.load(path)
    ini = {i.name: i for i in m.graph.initializer}
    return np.array([float(numpy_helper.to_array(ini[n.input[1]])) for n in m.graph.node if n.op_type == "QuantizeLinear" and n.input[0] not in ini])
# ---- image features (automatic): photo statistics, annotations, FP32 activation fingerprint
# Per pool image: brightness, contrast, number of labelled objects (capped at 15), share of small objects
# (< 32 x 32 px, the COCO limit for "small"), FP32 detections above 0.25 (capped at 60), and the largest |value|
# at every 6th conv output. The model's three outputs come first in `out`, the probed conv outputs after them.
t0 = time.time()
fs = ort.InferenceSession(fp, so, providers=["CPUExecutionProvider"])
feats, meta = [], []
m2 = onnx.load(fp)
probe = [n.output[0] for n in m2.graph.node if n.op_type == "Conv"][::6]
m2.graph.output.extend([onnx.helper.make_empty_tensor_value_info(t) for t in probe])
ps = ort.InferenceSession(m2.SerializeToString(), so, providers=["CPUExecutionProvider"])
for i, p in enumerate(allimg[:len(pool)]):
    im, *t = lb(p)
    g = boxes(p, *t)
    gray = cv2.cvtColor(pool[i], cv2.COLOR_RGB2GRAY).astype(np.float32)
    area = (g[:, 3]-g[:, 1])*(g[:, 4]-g[:, 2]) if len(g) else np.array([])
    out = ps.run(None, {"images": prep(pool[i:i+1])})
    act = [float(np.abs(a).max()) for a in out[3:]]
    ndet = int((out[2].max(1) > 0.25).sum())
    meta.append(dict(bright=float(gray.mean()), contrast=float(gray.std()), n_obj=len(g), n_small=int((area < 1024).sum()), ndet=ndet))
    feats.append([gray.mean()/255, gray.std()/128, min(len(g), 15)/15, float((area < 1024).mean()) if len(g) else 0, min(ndet, 60)/60] + act)
F = np.array(feats, np.float32)
F[:, 5:] /= F[:, 5:].max(0) + 1e-9
F = (F - F.mean(0)) / (F.std(0) + 1e-9)  # standardize every feature so k-means weighs them equally
def kmeans_pick(k, seed=0):
    """Plain k-means (25 iterations) on the image features F; returns the image closest to each non-empty cluster centre."""
    rng = np.random.default_rng(seed)
    c = F[rng.choice(len(F), k, replace=False)]
    for _ in range(25):
        a = ((F[:, None] - c[None]) ** 2).sum(2).argmin(1)
        c = np.array([F[a == j].mean(0) if (a == j).any() else c[j] for j in range(k)])
    d = ((F[:, None] - c[None]) ** 2).sum(2)
    return sorted({int(np.where(a == j)[0][d[a == j, j].argmin()]) for j in range(k) if (a == j).any()})
bright = np.array([m["bright"] for m in meta])
nobj = np.array([m["n_obj"] for m in meta])
nsmall = np.array([m["n_small"] for m in meta])
amax = F[:, 5:].max(1)
# Critical groups that random picks may miss. The German names are keys in the JSON report and stay as they are.
groups = {"kleine Objekte": np.where(nsmall >= 2)[0], "dunkel": np.argsort(bright)[:30], "hell": np.argsort(-bright)[:30], "leere Szenen": np.where(nobj == 0)[0],
          "viele Objekte": np.where(nobj >= 8)[0], "seltene Aktivierungen": np.argsort(-amax)[:20]}
def diverse(budget):
    """Choose `budget` pool images.

    First a protected minimum from every critical group (small objects, dark, bright, empty, crowded, rare activations),
    then one representative per k-means cluster, then random images until the budget is full.
    """
    rng = np.random.default_rng(0)
    sel = set()
    for name, idx in groups.items():                      # protected minimum coverage: about 8 % of the budget per critical group
        take = min(len(idx), max(2, budget // 12))
        sel |= set(rng.choice(idx, take, replace=False).tolist())
    for j in kmeans_pick(budget):                         # fill the rest with one representative per cluster
        if len(sel) >= budget:
            break
        sel.add(j)
    rest = [j for j in rng.permutation(len(F)) if j not in sel]
    return sorted(list(sel) + rest[:max(0, budget - len(sel))])[:budget]
res = {"budget": B, "pool": len(pool), "val_images": len(VX), "groups": {k: int(len(v)) for k, v in groups.items()}}
tmp = str(W/"work/_cs_tmp.onnx")
res["all_300"] = evaluate(quant(range(len(pool)), tmp))
s_all = scales(tmp)
print("all 300", round(res["all_300"], 4), f"{time.time()-t0:.0f}s", flush=True)
rnd = []
for seed in range(5):
    idx = np.random.default_rng(100 + seed).choice(len(pool), B, replace=False)
    rnd.append(evaluate(quant(sorted(idx.tolist()), tmp)))
    print("random", seed, round(rnd[-1], 4), flush=True)
res["random_runs"] = rnd
res["random_mean"] = float(np.mean(rnd))
res["random_std"] = float(np.std(rnd))
dv = diverse(B)
dst = str(W/f"work/{M}_{S}_split_div{B}_qdq.onnx")
res["diverse"] = evaluate(quant(dv, dst))
res["diverse_idx"] = dv
print("diverse", round(res["diverse"], 4), flush=True)
# adaptive growth with stop rule: stop when the activation scales change by < 1 % (median) or the budget is reached
grow, n, prev = [], 32, None
while n <= B:
    idx = diverse(n)
    a = evaluate(quant(idx, tmp))
    sc = scales(tmp)
    ch = float(np.median(np.abs(sc - prev) / prev)) if prev is not None else None
    grow.append({"n": n, "mAP": a, "median_scale_change": ch})
    print("grow", n, round(a, 4), ch, flush=True)
    if ch is not None and ch < 0.01:
        break
    prev, n = sc, n + 16
res["adaptive"] = grow
res["seconds"] = time.time() - t0
json.dump(res, open(W/f"work/{M}_{S}_calib_select_report.json", "w"), indent=1)
print("done", json.dumps({k: res[k] for k in ("all_300", "random_mean", "random_std", "diverse")}))
