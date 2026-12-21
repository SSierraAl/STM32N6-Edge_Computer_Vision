"""Paired comparison on per-image fidelity metrics (from fidelity_eval.py), pairs given on the command line.
Paired bootstrap of the mean difference (10000 resamples) and Wilcoxon signed-rank test, Holm-corrected per metric
over all pairs of the call (same rule as fidelity_holm.py: confirmed = interval excludes 0 and Holm p < 0.05).
usage: fidelity_holm_pairs.py <out.json> <fid.json>:<a>:<b> [<fid.json>:<a>:<b> ...]
"""
import json, sys, numpy as np
from scipy.stats import wilcoxon
rng = np.random.default_rng(0)
cache, rows = {}, []
trip = [t.rsplit(":", 2) for t in sys.argv[2:]]
for metric, better in [("f1", +1), ("sc_err", -1), ("miou", +1), ("cls_ok", +1)]:
    for f, a, b in trip:
        d = cache.setdefault(f, json.load(open(f)))
        x = np.array(d[a][metric], float); y = np.array(d[b][metric], float)
        ok = ~(np.isnan(x) | np.isnan(y)); dd = (x - y)[ok]; n = len(dd)
        bs = dd[rng.integers(0, n, (10000, n))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        try:
            p = wilcoxon(dd[dd != 0]).pvalue if (dd != 0).sum() > 5 else 1.0
        except Exception:
            p = float("nan")
        rows.append([metric, a, b, float(dd.mean()), float(lo), float(hi), float(p), n, better, float(x[ok].mean()), float(y[ok].mean())])
out = []
for metric in ["f1", "sc_err", "miou", "cls_ok"]:
    r = [x for x in rows if x[0] == metric]
    order = np.argsort([x[6] for x in r]); m = len(r); adj = [0] * m; run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (m - k) * r[i][6])); adj[i] = run
    for x, pa in zip(r, adj):
        metric, a, b, mean, lo, hi, p, n, better, ma, mb = x
        verdict = "confirmed" if (lo > 0 or hi < 0) and pa < 0.05 else ("bootstrap only" if (lo > 0 or hi < 0) else "not confirmed")
        direction = "equal" if mean == 0 else ("better" if mean * better > 0 else "worse")
        out.append(dict(metric=metric, a=a, b=b, mean_a=ma, mean_b=mb, diff=mean, lo=lo, hi=hi, p=p, p_holm=pa, n=n, verdict=verdict, direction=direction))
        print(f"{metric:6s} {a:38s} - {b:34s} {mean:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.2g} holm={pa:.2g} n={n} {verdict} ({direction})")
    print()
json.dump(out, open(sys.argv[1], "w"), indent=1)
