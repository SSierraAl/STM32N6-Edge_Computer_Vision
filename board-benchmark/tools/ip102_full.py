"""Accuracy of the IP102 insect models on the whole test split (3798 images), computed on the PC with the board protocol.

The board test uses the first 100 of the 500 images in work/ip102eval (prep_ip102.py), and summarize.py arch uses all 500.
This script runs the same model files (split outputs; FP32 and INT8 with insect calibration, MinMax and Percentile) on every
image of the test split, so that the intervals become narrower and the values can be set next to the training pipeline
(Notebooks/detection/pipeline.py), which evaluates its TFLite exports on the same 3798 images.

Two protocols differ between the pipeline and the board. The pipeline's NMS keeps several classes per box (multi_label=True,
like Ultralytics' validator); score.py and the board keep one class per box. The FP32 models are therefore scored both
ways, so that the effect of the protocol can be told apart from the effect of the image subset.
Steps:
  run    letterbox like prep_ip102.py, run each model, NMS and matching like score.py (FP32 also with multi-label NMS), and
         keep the detections of every image in work/ip102_full/<variant>.npz. A variant whose file exists is skipped.
  stats  values on all images, on the 500 images of work/ip102eval and on the first 100 of them (the board images), paired
         bootstrap over all images (pceval_large.Boot with 102 classes) -> results/ip102_full_pc.json
usage: ip102_full.py run [variant ...] | stats [resamples=1000] | list
THREADS (default 2) limits ONNX Runtime and PyTorch.
"""
import os, sys
THREADS = int(os.environ.get("THREADS", "2"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))  # must be set before numpy and torch are imported
sys.dont_write_bytecode = True
import json, time, hashlib
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).parent))
import score as SC
import pceval_large as PL
from ultralytics.utils import ops
from ultralytics.utils.metrics import ap_per_class
torch.set_num_threads(THREADS)
cv2.setNumThreads(1)
BB = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("STM32N6_BB_DATA", BB)).expanduser()
WORK, OUT = DATA/"work", DATA/"work/ip102_full"
RUNS = Path(os.environ.get("STM32N6_RUNS", BB.parent/"detection-runs")).expanduser()
TEST = sorted((RUNS/"ip102-data/images/test").glob("*.jpg"))
LAB = RUNS/"ip102-data/labels/test"
S, NC = 256, 102
MODELS = {"v8n_lr3": "YOLOv8n, AdamW lr0 0.001", "y11n_lr3": "YOLO11n, AdamW lr0 0.001", "mnv2": "MobileNetV2 detector, AdamW lr0 0.001",
          "v8n": "YOLOv8n, first run with optimizer=auto (lr0 9.4e-5)"}
KINDS = {"fp32": ("", "FP32"), "minmax": ("_ip102calib_MinMax_qdq", "INT8, insect calibration, MinMax"),
         "percentile": ("_ip102calib_Percentile_qdq", "INT8, insect calibration, Percentile")}
VARIANTS = {f"{t}_{k}": (f"ip102{t}_256_split{suf}.onnx", f"{md}, {kd}") for t, md in MODELS.items() for k, (suf, kd) in KINDS.items()}
# Further variants: calibration with COCO images and Entropy (the calibration experiment of the first YOLOv8n run), the SiLU bound,
# the joint output (one tensor for boxes and classes, quantized like the split models), and the TFLite exports of the training
# pipeline (detection-runs/<run>/<model>/<model>-{fp32,int8}.tflite), all scored with the board protocol.
TFL = {"v8n_lr3": "ip102-compare-lr1e3/yolov8n/yolov8n", "y11n_lr3": "ip102-compare-lr1e3/yolo11n/yolo11n",
       "mnv2": "ip102-compare-mnv2/mobilenetv2-yolo/mobilenetv2-yolo"}
VARIANTS |= {
    "v8n_coco_minmax": ("ip102v8n_256_split_calib_MinMax_qdq.onnx", f"{MODELS['v8n']}, INT8, COCO calibration, MinMax"),
    "v8n_coco_percentile": ("ip102v8n_256_split_calib_Percentile_qdq.onnx", f"{MODELS['v8n']}, INT8, COCO calibration, Percentile"),
    "v8n_coco_entropy": ("ip102v8n_256_split_calib_Entropy_qdq.onnx", f"{MODELS['v8n']}, INT8, COCO calibration, Entropy"),
    "v8n_entropy": ("ip102v8n_256_split_ip102calib_Entropy_qdq.onnx", f"{MODELS['v8n']}, INT8, insect calibration, Entropy"),
    "v8n_percentile_silu6": ("ip102v8n_256_split_ip102calib_Percentile_silu6_qdq.onnx", f"{MODELS['v8n']}, INT8, insect calibration, Percentile + SiLU bound"),
    **{f"{t}_joint_minmax": (f"ip102{t}_256_full_ip102calib_MinMax_qdq.onnx", f"{MODELS[t]}, INT8, joint output, insect calibration, MinMax")
       for t in ("v8n_lr3", "y11n_lr3", "mnv2")},
    **{f"{t}_tflite_{k}": (str(RUNS/f"{f}-{k}.tflite"), f"{MODELS[t]}, TFLite export of the training pipeline, {k.upper()}")
       for t, f in TFL.items() for k in ("fp32", "int8")}}
MULTI = "_ml"                                          # suffix of the multi-label result of an FP32 model


def letterbox(p):
    """Read an image as RGB and letterbox it to S x S (pad 114) with its labels in pixels, exactly as prep_ip102.py does."""
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    r = min(S/h, S/w)
    nw, nh = round(w*r), round(h*r)
    dw, dh = (S-nw)//2, (S-nh)//2
    out = np.full((S, S, 3), 114, np.uint8)
    out[dh:dh+nh, dw:dw+nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rows = []
    f = LAB/(p.stem+".txt")
    if f.exists():
        for line in f.read_text().splitlines():
            v = np.array(line.split(), np.float32)
            if len(v) == 5:
                rows.append([v[0], (v[1]-v[3]/2)*w*r+dw, (v[2]-v[4]/2)*h*r+dh, (v[1]+v[3]/2)*w*r+dw, (v[2]+v[4]/2)*h*r+dh])
    return out, np.array(rows, np.float32).reshape(-1, 5)


def labels():
    """Labels of all test images, one [class, x1, y1, x2, y2] array per image, kept in work/ip102_full/gt_256.npy."""
    g = OUT/"gt_256.npy"
    if not g.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        np.save(g, PL.objarr([letterbox(p)[1] for p in TEST]), allow_pickle=True)
    return list(np.load(g, allow_pickle=True))


def eval_idx(n=500):
    """Positions of the images of work/ip102eval in the sorted test split, in their order (prep_ip102.py)."""
    idx = np.linspace(0, len(TEST)-1, n).round().astype(int)
    return idx[np.random.default_rng(42).permutation(len(idx))]


def detect(f, G, multi):
    """Run f on every test image, NMS like score.py (one class per box) and, if multi, also with several classes per box."""
    res = {m: dict(N=[], BOX=[], CF=[], CL=[], TP=[]) for m in ([False, True] if multi else [False])}
    for i, p in enumerate(TEST):
        o = f(letterbox(p)[0])
        d = {f"out{j}": o[j] for j in range(len(o))}
        y = SC.assemble(type("Z", (), {"files": list(d), "__getitem__": lambda self, k: d[k]})(), S)
        for m, r in res.items():
            # a copy for every call: the NMS converts the boxes in place
            q = ops.non_max_suppression(torch.from_numpy(y.copy()), conf_thres=0.001, iou_thres=0.7, max_det=300, multi_label=m)[0]
            r["TP"].append(PL.match(q, G[i]))
            r["N"].append(len(q))
            r["BOX"].append(q[:, :4].numpy())
            r["CF"].append(q[:, 4].numpy())
            r["CL"].append(q[:, 5].numpy().astype(np.uint8))
    return {m: dict(n=np.array(r["N"], np.int32), box=np.concatenate(r["BOX"]), conf=np.concatenate(r["CF"]), cls=np.concatenate(r["CL"]),
                    tp=np.packbits(np.concatenate(r["TP"]), axis=1)) for m, r in res.items()}


def run(names):
    """Evaluate the listed variants (all if empty) one after the other; existing results are kept."""
    OUT.mkdir(parents=True, exist_ok=True)
    G = labels()
    for name in names or list(VARIANTS):
        f, desc = VARIANTS[name]
        path = WORK/f                                  # an absolute f (the TFLite exports) replaces WORK
        multi = name in {f"{t}_fp32" for t in MODELS}  # the FP32 ONNX models are also scored with multi-label NMS
        outs = {False: OUT/f"{name}.npz", True: OUT/f"{name}{MULTI}.npz"}
        if outs[False].exists() and (not multi or outs[True].exists()):
            print("skip", name, "(done)", flush=True)
            continue
        if not path.exists():
            print("skip", name, "(model file missing)", flush=True)
            continue
        fn, rt = PL.runner(path)
        t0 = time.time()
        res = detect(fn, G, multi)
        for m, r in res.items():
            meta = {"file": f, "md5": hashlib.md5(path.read_bytes()).hexdigest(), "size": S, "n_images": len(TEST), "multi_label": m,
                    "seconds": round(time.time() - t0, 1), "runtime": rt, "threads": THREADS}
            tmp = OUT/f"{name}{MULTI if m else ''}.tmp.npz"
            np.savez_compressed(tmp, meta=json.dumps(meta), **r)
            os.replace(tmp, outs[m])                     # the result appears only when it is complete
            print(f"{name + (MULTI if m else ''):24s} {meta['seconds']:7.1f} s  {len(r['conf'])} detections", flush=True)


def load(name):
    """Detections of one variant as flat arrays: image position, confidence, class, true-positive table."""
    z = np.load(OUT/f"{name}.npz")
    return dict(img=np.repeat(np.arange(len(z["n"])), z["n"]), conf=z["conf"], cls=z["cls"].astype(np.float32),
                tp=np.unpackbits(z["tp"], axis=1, count=10).astype(bool), meta=json.loads(str(z["meta"])))


def point(d, G, idx):
    """Metrics on the images at the positions idx, computed like score.py (Ultralytics ap_per_class)."""
    k = np.isin(d["img"], idx)
    tc = np.concatenate([G[i][:, 0] for i in idx])
    r = ap_per_class(d["tp"][k], d["conf"][k], d["cls"][k], tc)
    hi = k & (d["conf"] >= 0.25)
    TP = int(d["tp"][hi, 0].sum())
    return {"mAP50-95": float(r[5].mean()), "mAP50": float(r[5][:, 0].mean()), "P@0.25": TP / max(int(hi.sum()), 1),
            "R@0.25": TP / max(len(tc), 1), "P_maxF1": float(r[2].mean()), "R_maxF1": float(r[3].mean())}


def pairs():
    """(a, b, question) of every paired comparison."""
    out = []
    for k in KINDS:
        out += [(f"mnv2_{k}", f"v8n_lr3_{k}", "architecture"), (f"y11n_lr3_{k}", f"v8n_lr3_{k}", "architecture"),
                (f"mnv2_{k}", f"y11n_lr3_{k}", "architecture"), (f"v8n_lr3_{k}", f"v8n_{k}", "learning rate")]
    out += [(f"v8n_lr3_fp32{MULTI}", f"v8n_fp32{MULTI}", "learning rate, multi-label NMS"),
            (f"mnv2_fp32{MULTI}", f"v8n_lr3_fp32{MULTI}", "architecture, multi-label NMS"),
            (f"y11n_lr3_fp32{MULTI}", f"v8n_lr3_fp32{MULTI}", "architecture, multi-label NMS")]
    for t in MODELS:
        out += [(f"{t}_minmax", f"{t}_fp32", "quantization"), (f"{t}_percentile", f"{t}_fp32", "quantization"),
                (f"{t}_percentile", f"{t}_minmax", "calibration method"), (f"{t}_fp32{MULTI}", f"{t}_fp32", "NMS protocol")]
    out += [("v8n_minmax", "v8n_coco_minmax", "calibration images (insects - COCO)"), ("v8n_percentile", "v8n_coco_percentile", "calibration images (insects - COCO)"),
            ("v8n_entropy", "v8n_coco_entropy", "calibration images (insects - COCO)"), ("v8n_coco_minmax", "v8n_fp32", "quantization"),
            ("v8n_coco_percentile", "v8n_fp32", "quantization"), ("v8n_coco_entropy", "v8n_fp32", "quantization"), ("v8n_entropy", "v8n_fp32", "quantization"),
            ("v8n_percentile_silu6", "v8n_percentile", "SiLU bound")]
    for t in TFL:
        out += [(f"{t}_minmax", f"{t}_joint_minmax", "split - joint output"), (f"{t}_joint_minmax", f"{t}_fp32", "quantization"),
                (f"{t}_tflite_int8", f"{t}_tflite_fp32", "quantization (TFLite export)"), (f"{t}_tflite_fp32", f"{t}_fp32", "TFLite - ONNX (FP32)"),
                (f"{t}_percentile", f"{t}_tflite_int8", "board recipe - TFLite export (INT8)")]
    return out


def stats(R=1000):
    """Point values, bootstrap intervals and paired differences of all evaluated variants -> results/ip102_full_pc.json."""
    t0 = time.time()
    G = labels()
    n = len(G)
    W = PL.weights(n, R)
    e500 = eval_idx()
    sets = {"all": np.arange(n), "eval500": e500, "board100": e500[:100]}
    names = [v + s for v in VARIANTS for s in ("", MULTI) if (OUT/f"{v}{s}.npz").exists()]
    res, vec = {}, {}
    for name in names:
        d = load(name)
        base = name[:-len(MULTI)] if name.endswith(MULTI) else name
        f = Path(VARIANTS[base][0])
        e = {"file": "/".join(f.parts[-4:]) if f.is_absolute() else f.name, "desc": VARIANTS[base][1],   # no absolute paths in results/ "nms": "multi-label" if name.endswith(MULTI) else "one class per box (board)",
             "seconds": d["meta"]["seconds"], "runtime": d["meta"]["runtime"]}
        for s, idx in sets.items():
            e[s] = {"n": len(idx), **{k: round(v, 4) for k, v in point(d, G, idx).items()}}
        cache = OUT/f"{name}.boot{R}.npz"                # bootstrap vectors, kept while the detections are unchanged
        src = OUT/f"{name}.npz"
        bv = dict(np.load(cache)) if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime else {}
        if "map" not in bv:
            bs = PL.Boot(d, G, n, nc=NC)
            full = bs.ap(np.ones(n, np.int64)).mean()
            assert abs(full - e["all"]["mAP50-95"]) < 1e-4, (name, full, e["all"]["mAP50-95"])  # same value as ap_per_class
            bv = bs.vectors(W)
            np.savez(cache, **bv)
        vec[name] = bv["map"], bv["map50"]
        e["all"]["mAP50-95_ci"], e["all"]["mAP50_ci"] = PL.ci(bv["map"]), PL.ci(bv["map50"])
        res[name] = e
        print(f"{name:24s} all {e['all']['mAP50-95']:.4f} [{e['all']['mAP50-95_ci'][0]:.4f}, {e['all']['mAP50-95_ci'][1]:.4f}]"
              f"  500 {e['eval500']['mAP50-95']:.4f}  100 {e['board100']['mAP50-95']:.4f}", flush=True)
    comp = []
    for a, b, q in pairs():
        if a not in vec or b not in vec:
            continue
        r = {"a": a, "b": b, "question": q, "n": n}
        for k, j in (("mAP50-95", 0), ("mAP50", 1)):
            dd = vec[a][j] - vec[b][j]
            lo, hi = PL.ci(dd)
            p = min(1.0, 2 * min(float((dd <= 0).mean()), float((dd >= 0).mean())))
            r[k] = {"a": res[a]["all"][k], "b": res[b]["all"][k], "diff": round(res[a]["all"][k] - res[b]["all"][k], 4), "lo": lo, "hi": hi,
                    "sd": round(float(dd.std()), 4), "p": round(p, 4), "significant": bool(lo > 0 or hi < 0)}
            r[f"{k}_eval500_diff"] = round(res[a]["eval500"][k] - res[b]["eval500"][k], 4)
        comp.append(r)
        m = r["mAP50-95"]
        print(f"{a:24s} vs {b:24s} {m['diff']:+.4f} [{m['lo']:+.4f}, {m['hi']:+.4f}]  (500 images: {r['mAP50-95_eval500_diff']:+.4f})", flush=True)
    doc = {"description": "IP102 insect models on the whole test split (3798 images) on the PC with the board protocol (tools/ip102_full.py). "
                          "The board computes like the PC, so these numbers stand for the board accuracy of the same files.",
           "method": f"ONNX Runtime CPU, letterbox and labels as prep_ip102.py, NMS conf 0.001 / IoU 0.7 / 300 boxes and greedy matching as "
                     f"score.py (FP32 also with multi-label NMS as in the training pipeline), 101-point AP per class (Ultralytics ap_per_class). "
                     f"Paired bootstrap over all images: {R} resamples (seed 0), the same resampled images for every variant, 95 % percentile "
                     f"intervals, two-sided bootstrap p-value; significant = the interval of the difference excludes 0.",
           "sets": {"all": "sorted test split of detection-runs/ip102-data (3798 images)",
                    "eval500": "the 500 images of work/ip102eval (prep_ip102.py), used by summarize.py arch",
                    "board100": "the first 100 of them, the images of the board runs"},
           "resamples": R, "variants": res, "comparisons": comp}
    json.dump(doc, open(BB/"results/ip102_full_pc.json", "w"), indent=1)
    print(f"{len(res)} variants, {len(comp)} comparisons, {time.time()-t0:.0f} s -> results/ip102_full_pc.json")


def show():
    """List the variants: "done" if the detections are stored, MISSING if the model file is not in the work folder."""
    for name, (f, desc) in VARIANTS.items():
        print(f"{name:24s} {'done' if (OUT/f'{name}.npz').exists() else '    '} {'' if (WORK/f).exists() else 'MISSING '}{f}")


if __name__ == "__main__":
    a = sys.argv[1:] or ["list"]
    if a[0] == "run":
        run(a[1:])
    elif a[0] == "stats":
        stats(int(a[1]) if len(a) > 1 else 1000)
    elif a[0] == "list":
        show()
    else:
        sys.exit(__doc__)
