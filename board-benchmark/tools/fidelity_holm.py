"""Paired comparison of board variants on per-image fidelity metrics (from fidelity_board.py), fixed list of 16 pairs.
Paired bootstrap of the mean difference (10000 resamples) and Wilcoxon signed-rank test, Holm-corrected.
A difference counts as confirmed if the bootstrap interval excludes 0 and the Holm-corrected p is below 0.05.
usage: fidelity_holm.py <fidelity.json> <out.json>"""
import json, sys, numpy as np
from scipy.stats import wilcoxon
d = json.load(open(sys.argv[1]))
pairs = [
    ("v8n_tflite_perchannel", "v8n_tflite_pertensor"),
    ("v8n_qdq_split", "v8n_qdq_minmax"),
    ("v8n_split_percentile", "v8n_qdq_split"),
    ("v8n_split_entropy", "v8n_qdq_split"),
    ("v8n_split_taac", "v8n_qdq_split"),
    ("v8n_split_minmax_silu6", "v8n_qdq_split"),
    ("v8n_split_percentile_silu6", "v8n_split_percentile"),
    ("v8n_dsplit_percentile", "v8n_split_percentile"),
    ("v8n_dsplit_percentile_silu6_sig8", "v8n_split_percentile_silu6"),
    ("v8n_dsplit_percentile_silu6_sig6", "v8n_dsplit_percentile_silu6_sig8"),
    ("v8n_split_brecq_percentile_silu6", "v8n_split_percentile_silu6"),
    ("v8n_split_qattop16_percentile", "v8n_split_percentile"),
    ("v8n_split_quark_adaquant_silu6", "v8n_split_minmax_silu6"),
    ("v8n_qdq_split_expsoftmax", "v8n_qdq_split"),
    ("v8n_qdq_decodefloat", "v8n_qdq_minmax"),
    ("v8n_dsplit_percentile_silu6_sig8", "v8n_tflite_pertensor"),
]
rng = np.random.default_rng(0)
rows = []
for metric, better in [("f1", +1), ("sc_err", -1), ("miou", +1)]:
    for a, b in pairs:
        x = np.array(d[a][metric], float); y = np.array(d[b][metric], float)
        ok = ~(np.isnan(x) | np.isnan(y)); dd = (x - y)[ok]
        n = len(dd)
        bs = dd[rng.integers(0, n, (10000, n))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        try:
            p = wilcoxon(dd[dd != 0]).pvalue if (dd != 0).sum() > 5 else 1.0
        except Exception:
            p = float("nan")
        rows.append([metric, a, b, dd.mean(), lo, hi, p, n, better])
# Holm per metric
out = []
for metric in ["f1", "sc_err", "miou"]:
    r = [x for x in rows if x[0] == metric]
    order = np.argsort([x[6] for x in r]); m = len(r); adj = [0] * m; run = 0
    for k, i in enumerate(order):
        run = max(run, min(1, (m - k) * r[i][6])); adj[i] = run
    for x, pa in zip(r, adj):
        metric, a, b, mean, lo, hi, p, n, better = x
        verdict = "confirmed" if (lo > 0 or hi < 0) and pa < 0.05 else ("bootstrap only" if (lo > 0 or hi < 0) else "not confirmed")
        direction = "better" if mean * better > 0 else "worse"
        out.append(dict(metric=metric, a=a, b=b, diff=mean, lo=lo, hi=hi, p=p, p_holm=pa, n=n, verdict=verdict, direction=direction))
        print(f"{metric:6s} {a:36s} - {b:30s} {mean:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f} holm={pa:.4f} n={n} {verdict} ({direction})")
    print()
json.dump(out, open(sys.argv[2], "w"), indent=1)
