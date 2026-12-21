"""How reliable are paired bootstrap intervals from a small test set? A check against a large one.

The board runs use 100 images. Their paired bootstrap intervals (bootstrap.py) are only useful if a 95 % interval contains the
difference that many more images would give in about 95 % of cases. This script treats the detections on a large set as the
population: the IP102 test split (3798 images, tools/ip102_full.py) or the 4436 COCO images of tools/pceval_large.py. It draws
K random subsets of m images, computes the paired difference of two variants on each subset with three bootstrap intervals
(percentile, as in bootstrap.py; basic; BCa with jackknife acceleration), and counts how often each interval contains the
difference on the whole set (coverage), how often it excludes zero, and how wide it is. The spread of the subset differences
around the full-set difference is the actual sampling error at m images; the mean bootstrap standard deviation should match it.
usage: subset_check.py ip102|coco [m=100] [K=100] [R=200] [pair ...]   -> results/subset_check_<set>_<m>.json
       subset_check.py ip102|coco curve [K=100] [pair ...]                -> results/subset_curve_<set>.json
       pair = variantA-variantB (default: a fixed list). curve: the mean paired difference on random subsets of 100, 250, 500,
       1000 and 2000 images and on the whole set, to see whether a small test set only adds noise or also shifts the difference.
"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True
import json, time
from statistics import NormalDist
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import pceval_large as PL
BB = Path(__file__).resolve().parents[1]
N01 = NormalDist()
PAIRS = {"ip102": ["mnv2_fp32-v8n_lr3_fp32", "y11n_lr3_fp32-v8n_lr3_fp32", "v8n_lr3_fp32-v8n_fp32", "v8n_lr3_percentile-v8n_lr3_fp32",
                   "v8n_lr3_minmax-v8n_lr3_fp32", "v8n_minmax-v8n_coco_minmax", "v8n_lr3_fp32_ml-v8n_lr3_fp32"],
         "coco": ["v8n_split_percentile-v8n_qdq_split", "v8n_qdq_split-v8n_tflite_pertensor", "v8n_split_taac-v8n_qdq_split",
                  "v8n_split_percentile_silu6-v8n_split_percentile", "v8n_qdq_minmax-fp32_v8n_256", "v8n_split_percentile-fp32_v8n_256"]}


def source(name):
    """Detections loader, labels and class count of a data set."""
    if name == "ip102":
        import ip102_full as F
        return F.load, F.labels(), F.NC
    n = len(PL.SETS["A"])
    return PL.load, PL.labels(256)[:n], 80


def restrict(d, idx):
    """Detections of the images at the sorted positions idx, renumbered 0..len(idx)-1."""
    k = np.isin(d["img"], idx)
    return dict(img=np.searchsorted(idx, d["img"][k]), conf=d["conf"][k], cls=d["cls"][k], tp=d["tp"][k])


def vectors(boot, W, m, jack):
    """Point value, bootstrap values (one per row of W) and jackknife values (leave one image out) of one variant."""
    one = np.ones(m, np.int64)
    v = dict(point=boot.ap(one).mean(), boot=np.array([boot.ap(w).mean() for w in W]))
    if jack:
        j = np.empty(m)
        for i in range(m):
            w = one.copy(); w[i] = 0
            j[i] = boot.ap(w).mean()
        v["jack"] = j
    return v


def intervals(va, vb):
    """Paired difference a - b of one subset with percentile, basic and BCa intervals (BC without jackknife values)."""
    full, d = va["point"] - vb["point"], va["boot"] - vb["boot"]
    lo, hi = np.percentile(d, [2.5, 97.5])
    out = {"diff": full, "boot_sd": float(d.std()), "bias": float(d.mean() - full), "pct": (lo, hi), "basic": (2 * full - hi, 2 * full - lo)}
    R = len(d)
    z0 = N01.inv_cdf(min(max(((d < full).sum() + 0.5 * (d == full).sum()) / R, 1 / (2 * R)), 1 - 1 / (2 * R)))
    a = 0.0
    if "jack" in va:
        u = (va["jack"] - vb["jack"]).mean() - (va["jack"] - vb["jack"])
        a = float((u ** 3).sum() / (6 * ((u ** 2).sum()) ** 1.5)) if (u ** 2).sum() > 0 else 0.0
    q = [N01.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in (N01.inv_cdf(0.025), N01.inv_cdf(0.975))]
    out["bca"] = tuple(np.percentile(d, [100 * q[0], 100 * q[1]]))
    return out


def coverage(ds, m, K, R, pairs, load, G, nc):
    """Intervals on K random subsets of m images against the difference on all images."""
    n = len(G)
    names = sorted({x for p in pairs for x in p})
    D = {x: load(x) for x in names}
    full = {x: PL.Boot(D[x], G, n, nc=nc).ap(np.ones(n, np.int64)).mean() for x in names}
    rng = np.random.default_rng(1)
    W = PL.weights(m, R, seed=2)                          # the same resamples for both variants of a pair
    jack = m <= 200                                       # the jackknife costs m AP evaluations; above 200 images BC replaces BCa
    res = {f"{a}-{b}": [] for a, b in pairs}
    t0 = time.time()
    for k in range(K):
        idx = np.sort(rng.choice(n, m, replace=False))
        Gs = [G[i] for i in idx]
        v = {x: vectors(PL.Boot(restrict(D[x], idx), Gs, m, nc=nc), W, m, jack) for x in names}
        for a, b in pairs:
            res[f"{a}-{b}"].append(intervals(v[a], v[b]))
        if k % 10 == 9:
            print(f"{k+1}/{K} subsets, {time.time()-t0:.0f} s", flush=True)
    summary = {}
    for a, b in pairs:
        key, rs, truth = f"{a}-{b}", res[f"{a}-{b}"], full[a] - full[b]
        diffs = np.array([r["diff"] for r in rs])
        s = {"full_diff": round(float(truth), 4), "n_full": n, "m": m, "K": K, "R": R, "third_interval": "BCa" if jack else "BC",
             "subset_diff_mean": round(float(diffs.mean()), 4), "subset_diff_sd": round(float(diffs.std()), 4),
             "boot_sd_mean": round(float(np.mean([r["boot_sd"] for r in rs])), 4), "boot_bias_mean": round(float(np.mean([r["bias"] for r in rs])), 4)}
        for kind in ("pct", "basic", "bca"):
            lo = np.array([r[kind][0] for r in rs]); hi = np.array([r[kind][1] for r in rs])
            s[kind] = {"coverage": round(float(((lo <= truth) & (truth <= hi)).mean()), 3), "excludes_zero": round(float(((lo > 0) | (hi < 0)).mean()), 3),
                       "width_mean": round(float((hi - lo).mean()), 4), "misses_low": round(float((hi < truth).mean()), 3), "misses_high": round(float((lo > truth).mean()), 3)}
        summary[key] = s
        print(f"{key:44s} full {100*truth:+5.1f}  subsets {100*s['subset_diff_mean']:+5.1f} sd {100*s['subset_diff_sd']:4.1f} (boot sd {100*s['boot_sd_mean']:4.1f}, bias {100*s['boot_bias_mean']:+4.1f}) | "
              + "  ".join(f"{k} cov {s[k]['coverage']:.2f} w {100*s[k]['width_mean']:4.1f}" for k in ("pct", "basic", "bca")), flush=True)
    f = BB/f"results/subset_check_{ds}_{m}.json"
    old = json.load(open(f))["pairs"] if f.exists() else {}  # pairs of earlier calls are kept, the same pair is replaced
    doc = {"description": f"Coverage of paired bootstrap intervals from {m} random images against the difference on all {n} images ({ds}).",
           "method": f"K = {K} random subsets of m = {m} images without replacement (seed 1); per subset R = {R} bootstrap resamples (the same for both "
                     f"variants), percentile, basic and {'BCa (jackknife acceleration)' if jack else 'BC (bias correction, no acceleration)'} 95 % intervals "
                     "of the mAP50-95 difference; fast AP of pceval_large.Boot.",
           "pairs": old | summary}
    json.dump(doc, open(f, "w"), indent=1)
    print(f"{time.time()-t0:.0f} s -> results/subset_check_{ds}_{m}.json")


def curve(ds, sizes, K, pairs, load, G, nc):
    """Mean and spread of the paired difference on K random subsets for every test-set size in sizes."""
    n = len(G)
    names = sorted({x for p in pairs for x in p})
    D = {x: load(x) for x in names}
    rng = np.random.default_rng(3)
    out = {f"{a}-{b}": {} for a, b in pairs}
    for m in sizes + [n]:
        pts = {k: [] for k in out}
        for _ in range(K if m < n else 1):
            idx = np.sort(rng.choice(n, m, replace=False)) if m < n else np.arange(n)
            Gs = [G[i] for i in idx]
            p = {x: PL.Boot(restrict(D[x], idx), Gs, m, nc=nc).ap(np.ones(m, np.int64)).mean() for x in names}
            for a, b in pairs:
                pts[f"{a}-{b}"].append(p[a] - p[b])
        for k, v in pts.items():
            v = np.array(v)
            out[k][str(m)] = {"mean": round(float(v.mean()), 4), "sd": round(float(v.std()), 4), "p2.5": round(float(np.percentile(v, 2.5)), 4),
                              "p97.5": round(float(np.percentile(v, 97.5)), 4), "K": len(v)}
        print(f"m = {m}: " + "  ".join(f"{k} {100*out[k][str(m)]['mean']:+.1f} (sd {100*out[k][str(m)]['sd']:.1f})" for k in out), flush=True)
    f = BB/f"results/subset_curve_{ds}.json"
    old = json.load(open(f))["pairs"] if f.exists() else {}  # pairs of earlier calls are kept, the same pair is replaced
    json.dump({"description": f"Paired mAP50-95 difference on random subsets of the {ds} set, by subset size (mean, standard deviation and "
                              f"2.5/97.5 % points over K = {K} subsets, seed 3; the last size is the whole set).", "pairs": old | out},
              open(f, "w"), indent=1)


def main(argv):
    """Command line: with "curve" the difference by subset size, otherwise the coverage of the intervals at m images."""
    ds = argv[0] if argv else "ip102"
    load, G, nc = source(ds)
    if len(argv) > 1 and argv[1] == "curve":
        K = int(argv[2]) if len(argv) > 2 else 100
        pairs = [p.split("-") for p in (argv[3:] or PAIRS[ds])]
        curve(ds, [100, 250, 500, 1000, 2000], K, pairs, load, G, nc)
        return
    m = int(argv[1]) if len(argv) > 1 else 100
    K = int(argv[2]) if len(argv) > 2 else 100
    R = int(argv[3]) if len(argv) > 3 else 200
    pairs = [p.split("-") for p in (argv[4:] or PAIRS[ds])]
    coverage(ds, m, K, R, pairs, load, G, nc)


if __name__ == "__main__":
    main(sys.argv[1:])
