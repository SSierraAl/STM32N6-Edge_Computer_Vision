"""Do the gains of the head variants survive at score thresholds that an application uses?

mAP50-95 counts every detection down to a score of 0.001. This script repeats the comparison of the head variants on the
4436 PC images (set A of tools/pceval_large.py) in two ways: mAP50-95 when only detections above a small minimum score
count, and precision, recall and F1 (IoU 0.5) at the fixed thresholds 0.1, 0.25 and 0.5. Differences get a 95 % interval
from a paired bootstrap over the images. mAP is not reported for high minimum scores: the AP of Ultralytics extends a
truncated precision-recall curve linearly to recall 1, which inflates the value.
usage: threshold_check.py     (run from board-benchmark/ with ../.venv/bin/python; needs work/large_eval/; about two minutes)
Result: results/threshold_check.json"""
import sys, json, numpy as np
from pathlib import Path
BB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BB/"tools")); sys.argv = sys.argv[:1]
import pceval_large as P

NAMES = ["fp32_v8n_256d", "v8n_split_percentile_silu6", "v8n_dsplit_percentile_silu6", "v8n_dsplit_percentile_silu6_sig8",
         "v8n_dsplit_percentile_silu6_sig6", "v8n_cut_split_percentile_silu6"]
PAIRS = [("v8n_dsplit_percentile_silu6_sig6", "v8n_dsplit_percentile_silu6", "Sigmoid bound -6 vs none"),
         ("v8n_dsplit_percentile_silu6_sig8", "v8n_dsplit_percentile_silu6", "Sigmoid bound -8 vs none"),
         ("v8n_dsplit_percentile_silu6", "v8n_split_percentile_silu6", "decoupled head vs standard head"),
         ("v8n_cut_split_percentile_silu6", "v8n_split_percentile_silu6", "cut head vs no cut"),
         ("v8n_cut_split_percentile_silu6", "v8n_dsplit_percentile_silu6_sig6", "cut head vs decoupled head with Sigmoid bound -6"),
         ("v8n_cut_split_percentile_silu6", "fp32_v8n_256d", "cut head vs FP32")]

def main(R_map=300, R_f1=1000):
    """Compute both tables and write results/threshold_check.json."""
    n = len(P.SETS["A"]); G = P.labels(256); D = {nm: P.load(nm) for nm in NAMES}
    labels = np.array([len(g) for g in G[:n]], float)
    doc = {"description": "Head variants on the 4436 PC images at practical score thresholds (tools/threshold_check.py). Differences are a - b "
                          "with a 95 % interval from a paired bootstrap over the images.",
           "n": n, "map_min_score": {}, "f1": {}}
    W = P.weights(n, R_map)
    for t in (0.001, 0.01, 0.05):                    # mAP50-95 with a minimum score
        pt, vec = {}, {}
        for nm in NAMES:
            d = D[nm]; k = d["conf"] >= t
            b = P.Boot({a: (v[k] if a != "meta" else v) for a, v in d.items()}, G, n)
            pt[nm] = float(b.ap(np.ones(n, np.int64)).mean()); vec[nm] = b.vectors(W)["map"]
        doc["map_min_score"][str(t)] = {"values": {nm: round(pt[nm], 4) for nm in NAMES},
                                        "pairs": [{"a": a, "b": b, "question": q, "diff": round(pt[a] - pt[b], 4), "ci": P.ci(vec[a] - vec[b])} for a, b, q in PAIRS]}
        print("min score", t, {q: doc["map_min_score"][str(t)]["pairs"][i]["diff"] for i, (_, _, q) in enumerate(PAIRS)}, flush=True)
    W = P.weights(n, R_f1).astype(float)
    for t in (0.1, 0.25, 0.5):                       # precision, recall and F1 at a fixed threshold
        val, vec = {}, {}
        for nm in NAMES:
            d = D[nm]; k = (d["img"] < n) & (d["conf"] >= t)
            tp = np.bincount(d["img"][k], weights=d["tp"][k, 0].astype(float), minlength=n)    # true positives per image at IoU 0.5
            al = np.bincount(d["img"][k], minlength=n).astype(float)                             # all detections per image
            def prf(w):
                T, A, L = w @ tp, w @ al, w @ labels
                p, r = T / np.maximum(A, 1), T / L
                return p, r, 2 * p * r / (p + r)
            p, r, f = prf(np.ones((1, n)))
            val[nm] = {"P": round(float(p[0]), 4), "R": round(float(r[0]), 4), "F1": round(float(f[0]), 4)}; vec[nm] = (float(f[0]), prf(W)[2])
        doc["f1"][str(t)] = {"values": val, "pairs": [{"a": a, "b": b, "question": q, "diff": round(vec[a][0] - vec[b][0], 4), "ci": P.ci(vec[a][1] - vec[b][1])} for a, b, q in PAIRS]}
        print("threshold", t, {q: doc["f1"][str(t)]["pairs"][i]["diff"] for i, (_, _, q) in enumerate(PAIRS)}, flush=True)
    json.dump(doc, open(BB/"results/threshold_check.json", "w"), indent=1)

if __name__ == "__main__":
    main()
