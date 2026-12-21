"""TAAC v1 - Task-Aware Adaptive Calibration (experimental).
Picks, per activation tensor, the clipping range (MinMax / Percentile / Entropy / MSE candidates) that minimises a detection-aware loss
measured against the FP32 model. Output stays in the ST scheme: int8 per-channel symmetric weights, int8 per-tensor asymmetric activations, QDQ.
usage: taac.py <model> [size] [passes]      e.g. taac.py yolov8n 256 1   (run from board-benchmark/, the work/ paths are relative)
Data: ranges from calibration images (val2017 1-300), choice of range on optimisation images (501-564), never the test images (301-500).
Writes work/<model>_<size>_split_taac_qdq.onnx and work/<model>_<size>_split_taac_report.json.
"""
import sys, json, time, numpy as np, onnx, onnxruntime as ort, cv2
from pathlib import Path
from onnx import numpy_helper
from onnxruntime.quantization import quantize_static, CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
W = Path(__file__).resolve().parents[1]
M = sys.argv[1]
S = int(sys.argv[2]) if len(sys.argv) > 2 else 256
PASSES = int(sys.argv[3]) if len(sys.argv) > 3 else 1
WEIGHTS = dict(quant=0.2, box=0.3, cls=0.2, small=0.3)  # weights of the four loss terms, see terms() below
fp = str(W/f"work/{M}_{S}_split.onnx")
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
so.log_severity_level = 3
def sess(b):
    """ONNX Runtime CPU session for a model given as file path or serialized bytes."""
    return ort.InferenceSession(b, so, providers=["CPUExecutionProvider"])
def prep(u8):
    """uint8 NHWC images -> float NCHW in 0..1, the model input."""
    return u8.transpose(0, 3, 1, 2).astype(np.float32) / 255
def letterbox(p):
    """Read an image as RGB and letterbox it to S x S (pad 114), like prep_data.py."""
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    r = min(S/h, S/w)
    nw, nh = round(w*r), round(h*r)
    out = np.full((S, S, 3), 114, np.uint8)
    dw, dh = (S-nw)//2, (S-nh)//2
    out[dh:dh+nh, dw:dw+nw] = cv2.resize(im, (nw, nh))
    return out
allimg = sorted((W/"data/val2017").glob("*.jpg"))
calib = np.load(W/f"work/calib_u8_{S}.npy")
opt = np.stack([letterbox(p) for p in allimg[500:564]])  # optimisation images: choosing ranges on the test images would only measure overfitting
class R(CalibrationDataReader):
    """Calibration reader: the first n images of work/calib_u8_<S>.npy, one at a time."""
    def __init__(s, n):
        """n: number of calibration images to feed."""
        s.i, s.n = 0, n
    def get_next(s):
        """Return the next image as a float NCHW input (0..1), or None when all images are used."""
        if s.i >= s.n:
            return None
        a = prep(calib[s.i:s.i+1])
        s.i += 1
        return {"images": a}
def build(dst, method, n, overrides=None, bias=True):
    """Quantize the FP32 split model to dst in the ST scheme with one ONNX Runtime calibration method.

    overrides: fixed ranges per tensor (TensorQuantOverrides). bias=False keeps biases in float (search model).
    """
    ex = {"ActivationSymmetric": False, "WeightSymmetric": True, "QuantizeBias": bias}
    if method != "MinMax":
        ex["CalibMaxIntermediateOutputs"] = 10
    if method == "Percentile":
        ex["CalibPercentile"] = 99.999
    if overrides:
        ex["TensorQuantOverrides"] = overrides
    quantize_static(fp, dst, R(n), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=getattr(CalibrationMethod, method), extra_options=ex)
def act_params(path):
    """tensor -> (scale_init_name, zp_init_name, rmin, rmax) for every activation QuantizeLinear"""
    m = onnx.load(path)
    ini = {i.name: i for i in m.graph.initializer}
    d = {}
    for n in m.graph.node:
        if n.op_type == "QuantizeLinear" and n.input[0] not in ini:
            s = float(numpy_helper.to_array(ini[n.input[1]]))
            z = int(numpy_helper.to_array(ini[n.input[2]]))
            d[n.input[0].removesuffix("_QuantizeLinear_Input")] = (n.input[1], n.input[2], (-128 - z) * s, (127 - z) * s)
    return m, d
t0 = time.time()
tag = f"work/{M}_{S}_split"
# 1) candidate ranges from the three standard calibrators (their QDQ models are reused if they already exist)
cand = {}
for meth, n in (("MinMax", 300), ("Percentile", 100), ("Entropy", 100)):
    p = f"{tag}_{meth}_qdq.onnx"
    if not Path(p).exists():
        build(p, meth, n)
    for t, (_, _, lo, hi) in act_params(p)[1].items():
        cand.setdefault(t, {})[meth] = (lo, hi)
# 2) MSE candidate from histograms of the FP32 activations (ONNX Runtime has no MSE calibrator): shrink the MinMax
#    range by a factor 0.3..1.0 and keep the factor with the smallest squared rounding and clipping error
tens = [t for t in cand if t != "images"]
m2 = onnx.load(fp)
have = {o.name for o in m2.graph.output}
m2.graph.output.extend([onnx.helper.make_empty_tensor_value_info(t) for t in tens if t not in have])
s2 = sess(m2.SerializeToString())
names = [o.name for o in s2.get_outputs()]
hist = {}
for t in tens:
    lo, hi = cand[t]["MinMax"]
    hist[t] = [np.zeros(2048), lo, hi]
for i in range(60):
    for nme, a in zip(names, s2.run(None, {"images": prep(calib[i:i+1])})):
        if nme in hist:
            h = hist[nme]
            h[0] += np.histogram(a, bins=2048, range=(h[1], h[2]))[0]
for t in tens:
    h, lo, hi = hist[t]
    c = (np.arange(2048) + 0.5) / 2048 * (hi - lo) + lo
    best = (1e30, lo, hi)
    for f in np.linspace(0.3, 1.0, 36):
        l2, h2 = (lo * f if lo < 0 else lo), hi * f
        sc = (h2 - l2) / 255
        if sc <= 0:
            continue
        q = np.clip(np.round((c - l2) / sc), 0, 255) * sc + l2
        e = float((h * (c - q) ** 2).sum())
        if e < best[0]:
            best = (e, l2, h2)
    cand[t]["MSE"] = (best[1], best[2])
del s2, m2
# 3) simulation model (float bias, so changing one activation scale never makes a bias inconsistent)
#    In a QDQ model the int32 bias of a conv uses input scale x weight scale. Editing a scale in place would leave
#    a quantized bias wrong, so the search model keeps float biases; changing a range then takes 2 s instead of
#    30 s for a full re-quantization.
sim_path = f"{tag}_taac_sim.onnx"
build(sim_path, "MinMax", 300, bias=False)
sim, prm = act_params(sim_path)
ini = {i.name: i for i in sim.graph.initializer}
def set_range(t, lo, hi):
    """Set the range of activation t in the search model in place: scale and zero point as ONNX Runtime computes them."""
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    sc = max((hi - lo) / 255, 1e-9)
    zp = int(np.clip(round(-128 - lo / sc), -128, 127))
    ini[prm[t][0]].CopyFrom(numpy_helper.from_array(np.array(sc, np.float32), prm[t][0]))
    ini[prm[t][1]].CopyFrom(numpy_helper.from_array(np.array(zp, np.int8), prm[t][1]))
X = prep(opt)
ref_s = sess(open(fp, "rb").read())
onames = [o.name for o in ref_s.get_outputs()]
def run(s):
    """Outputs of session s on the 64 optimisation images, each concatenated over the images."""
    o = [s.run(None, {"images": X[i:i+1]}) for i in range(len(X))]
    return [np.concatenate([b[j] for b in o]) for j in range(len(onames))]
REF = run(ref_s)
xy, wh, sc_ = REF
smax = sc_.max(1)
rel = smax > 0.05  # relevant anchors: FP32 class score above 0.05
small = rel & ((wh[:, 0] * wh[:, 1] * S * S) < 1024)  # relevant anchors with boxes under 32 x 32 px (COCO "small")
wgt = smax[rel]
def iou(a_xy, a_wh, b_xy, b_wh):
    """IoU of the box at the same anchor in two outputs (not all pairs); boxes as centre and size, shape (images, 2, anchors)."""
    a1, a2, b1, b2 = a_xy - a_wh / 2, a_xy + a_wh / 2, b_xy - b_wh / 2, b_xy + b_wh / 2
    i = np.clip(np.minimum(a2, b2) - np.maximum(a1, b1), 0, None).prod(1)
    u = np.clip(a_wh, 0, None).prod(1) + np.clip(b_wh, 0, None).prod(1) - i
    return i / np.maximum(u, 1e-9)
def terms(out):
    """The four loss terms of a quantized output against the FP32 reference.

    quant: output error (MSE / variance, summed over the outputs); box: 1 - IoU on relevant anchors, weighted by the
    FP32 score; cls: largest class-score change on relevant anchors; small: both on relevant anchors with boxes under 32 x 32 px.
    """
    qxy, qwh, qsc = out
    io = iou(qxy, qwh, xy, wh)
    dcl = np.abs(qsc - sc_).max(1)
    return dict(quant=float(sum(((a - b) ** 2).mean() / (b.var() + 1e-12) for a, b in zip(out, REF))),
                box=float(((1 - io)[rel] * wgt).sum() / wgt.sum()), cls=float(dcl[rel].mean()),
                small=float(((1 - io)[small] + dcl[small]).mean()) if small.any() else 0.0)
def loss():
    """Run the search model; return (weighted loss, terms).

    Each term is divided by its value for plain MinMax (BASE), so the loss starts at 1.0 and the weights compare like with like.
    """
    t = terms(run(sess(sim.SerializeToString())))
    return sum(WEIGHTS[k] * t[k] / BASE[k] for k in WEIGHTS), t
BASE = dict(quant=1, box=1, cls=1, small=1)
_, BASE = loss()
BASE = {k: max(v, 1e-9) for k, v in BASE.items()}
print(f"setup {time.time()-t0:.0f}s  tensors {len(tens)}  relevant anchors {int(rel.sum())}  small {int(small.sum())}  baseline terms {BASE}", flush=True)
# 4) greedy search in graph order: one tensor at a time, earlier choices stay fixed. Not guaranteed to find the
#    global optimum, but all combinations are impossible and an independent choice per tensor ignores interactions.
order = [c for c in (n.input[0].removesuffix("_QuantizeLinear_Input") for n in sim.graph.node if n.op_type == "QuantizeLinear") if c in cand and c in prm and c != "images"]
choice = {t: "MinMax" for t in order}
cur = 1.0
log = []
for p in range(PASSES):
    for k, t in enumerate(order):
        best = (cur, choice[t])
        for meth, (lo, hi) in cand[t].items():
            if meth == choice[t]:
                continue
            c0 = cand[t][choice[t]]
            if abs(hi - c0[1]) + abs(lo - c0[0]) < 0.02 * (c0[1] - c0[0]):
                continue  # less than 2 % away from the current range: not worth a model run
            set_range(t, lo, hi)
            l, _ = loss()
            if l < best[0] - 1e-4:  # change only for a real improvement, not for noise
                best = (l, meth)
        set_range(t, *cand[t][best[1]])
        if best[1] != choice[t]:
            log.append((t, choice[t], best[1], round(best[0], 4)))
        choice[t] = best[1]
        cur = best[0]
        if k % 10 == 0:
            print(f"pass {p} tensor {k}/{len(order)} loss {cur:.4f} {time.time()-t0:.0f}s", flush=True)
final_l, final_t = loss()
# 5) deployable model with the chosen ranges (quantized bias again): ONNX Runtime quantizes the FP32 model anew with
#    the ranges fixed by TensorQuantOverrides, so the int32 biases match the new scales.
ov = {t: [{"rmin": np.array(min(cand[t][c][0], 0), np.float32), "rmax": np.array(max(cand[t][c][1], 0), np.float32)}] for t, c in choice.items()}
dst = f"{tag}_taac_qdq.onnx"
build(dst, "MinMax", 300, overrides=ov)
cnt = {}
[cnt.__setitem__(c, cnt.get(c, 0) + 1) for c in choice.values()]
json.dump({"model": M, "size": S, "weights": WEIGHTS, "baseline_terms": BASE, "final_terms": final_t, "final_loss": final_l, "chosen_per_method": cnt,
           "choice": choice, "changes": log, "seconds": time.time() - t0}, open(f"{tag}_taac_report.json", "w"), indent=1)
print("done", dst, "loss", round(final_l, 4), cnt, f"{time.time()-t0:.0f}s")
