"""Equal scores in INT8 detectors: does the order of tied detections change the mAP?

An INT8 model returns its class scores on the grid of its output scale: the board variants give only 18 to 151 distinct
confidences for several thousand detections (FP32: one per detection). Ultralytics' ap_per_class (like pycocotools) sorts
the detections by confidence and treats every detection as one point of the precision-recall curve, so the order of
detections with the same confidence, which depends on the sort and on the image order, changes the AP. The tie-aware AP
here evaluates precision and recall only at the distinct confidences, as a threshold sweep does; it does not depend on the
order. Everything else (NMS, matching, 101-point interpolation of the precision envelope) is the same as in score.py.
usage: tie_check.py board <variant> ...    board runs on their 100 test images (variants/<name>/board.npz)
       tie_check.py ip102 <variant> ...    IP102 variants of tools/ip102_full.py, all test images and the 100 board images
       -> results/tie_check_<board|ip102>.json
"""
import sys, os, json
import numpy as np
BB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # board-benchmark/
sys.path.insert(0, BB + "/tools")
from ultralytics.utils.metrics import ap_per_class, compute_ap


def map_tie(tp, conf, cls, tc):
    """mAP50-95 with ties handled as one threshold: the PR curve has one point per distinct confidence (per class)."""
    aps = []
    for c in np.unique(tc):
        ngt = (tc == c).sum()
        k = cls == c
        if not k.any():
            aps.append(np.zeros(10)); continue
        o = np.argsort(-conf[k], kind="stable")
        cf, t = conf[k][o], tp[k][o].astype(float)
        last = np.r_[cf[1:] != cf[:-1], True]              # last detection of every block of equal confidence
        tpc = np.cumsum(t, 0)[last]
        n = np.cumsum(np.ones(len(cf)))[last]
        rec, pre = tpc / ngt, tpc / n[:, None]
        aps.append(np.array([compute_ap(rec[:, j], pre[:, j])[0] for j in range(10)]))
    return float(np.mean(aps))


def map_std(tp, conf, cls, tc):
    """mAP50-95 of Ultralytics' ap_per_class, where every detection is one point of the PR curve (element 5 is the AP array)."""
    return float(ap_per_class(tp, conf, cls, tc)[5].mean())


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ip102"
    out = {}
    if which == "ip102":
        import ip102_full as F
        G = F.labels(); tc_all = np.concatenate([g[:, 0] for g in G])
        e = F.eval_idx(); sets = {"all": np.arange(len(G)), "board100": e[:100]}
        for name in sys.argv[2:]:
            d = F.load(name)
            r = {}
            for s, idx in sets.items():
                k = np.isin(d["img"], idx); tc = np.concatenate([G[i][:, 0] for i in idx])
                r[s] = (map_std(d["tp"][k], d["conf"][k], d["cls"][k], tc), map_tie(d["tp"][k], d["conf"][k], d["cls"][k], tc))
            out[name] = r
            print(f"{name:24s} distinct conf {len(np.unique(d['conf'])):6d}  all: std {r['all'][0]:.4f} tie {r['all'][1]:.4f} ({100*(r['all'][1]-r['all'][0]):+.2f})"
                  f"   100: std {r['board100'][0]:.4f} tie {r['board100'][1]:.4f} ({100*(r['board100'][1]-r['board100'][0]):+.2f})", flush=True)
    else:  # board runs on the 100 COCO (or insect) board images: board.npz of every variant
        import score as SC, torch
        from ultralytics.utils import ops
        from ultralytics.utils.metrics import box_iou
        for name in sys.argv[2:]:
            ev = "ip102eval" if name.startswith(("ip102_", "mnv2_ip102", "y11n_ip102", "v8n_ip102")) else "eval"
            gts = np.load(f"{BB}/work/{ev}_gt_256.npy", allow_pickle=True)
            f = f"{BB}/variants/{name}/board_decoded.npz" if os.path.exists(f"{BB}/variants/{name}/board_decoded.npz") else f"{BB}/variants/{name}/board.npz"
            y = SC.assemble(np.load(f), 256)
            gts = gts[:len(y)]
            iouv = torch.linspace(0.5, 0.95, 10)
            TP, CF, PC, TC = [], [], [], []
            for i in range(len(y)):
                p = ops.non_max_suppression(torch.from_numpy(y[i:i+1].copy()), conf_thres=0.001, iou_thres=0.7, max_det=300)[0]
                g = torch.from_numpy(np.asarray(gts[i], np.float32)).reshape(-1, 5)
                c = torch.zeros(len(p), 10, dtype=torch.bool)
                if len(p) and len(g):
                    iou = box_iou(g[:, 1:], p[:, :4]) * (g[:, 0:1] == p[:, 5])
                    for j, t in enumerate(iouv):
                        m = torch.nonzero(iou >= t)
                        if len(m):
                            v = iou[m[:, 0], m[:, 1]]
                            m = m[v.argsort(descending=True)].numpy()
                            m = m[np.unique(m[:, 1], return_index=True)[1]]
                            m = m[np.unique(m[:, 0], return_index=True)[1]]
                            c[m[:, 1], j] = True
                TP.append(c.numpy()); CF.append(p[:, 4].numpy()); PC.append(p[:, 5].numpy()); TC.append(g[:, 0].numpy())
            tp, conf, cls, tc = np.concatenate(TP), np.concatenate(CF), np.concatenate(PC), np.concatenate(TC)
            s, t = map_std(tp, conf, cls, tc), map_tie(tp, conf, cls, tc)
            out[name] = {"std": s, "tie": t, "distinct": int(len(np.unique(conf))), "n": int(len(conf))}
            print(f"{name:40s} distinct conf {len(np.unique(conf)):6d} of {len(conf):6d}: std {s:.4f} tie {t:.4f} ({100*(t-s):+.2f})", flush=True)
    json.dump(out, open(f"{BB}/results/tie_check_{which}.json", "w"), indent=1)
