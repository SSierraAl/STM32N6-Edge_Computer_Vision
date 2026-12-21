"""Paired bootstrap of the mAP50-95 difference (bootstrap.py) for a list of output files, for example PC runs of cut-head models.
usage: boot_pairs.py <out.json> < lines "a.npz b.npz"     (R=<resamples>, default 400; EVAL=<prefix> as in score.py)
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bootstrap as BT
R = int(os.environ.get("R", "400"))
pairs = [l.split() for l in sys.stdin if l.strip()]
res = {}
for a, b in pairs:
    r = BT.compare(a, b, 256, R)
    res[os.path.basename(a) + " - " + os.path.basename(b)] = r
    print(os.path.basename(a), "-", os.path.basename(b), "diff %+.4f  95%% [%+.4f, %+.4f]  sd %.4f  n %d" % (r["diff"], r["lo"], r["hi"], r["sd"], r["n"]), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
