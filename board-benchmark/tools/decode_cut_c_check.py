"""Check the C decoding of the cut head (cut_decode/yolo_cut_decode.c) against tools/decode_cut.py on stored board outputs.

Builds the C file as a shared library for the PC, turns the stored (dequantized) board outputs back into the INT8
values the board produced (scale and zero point are in the `meta` of board.npz), runs the C decoder on them and compares:
  1. anchors, classes, scores and boxes at conf 0.25 with decode_cut.py followed by the same confidence filter,
     for both memory layouts (CHW and HWC),
  2. the detections after the C NMS with Ultralytics' NMS (conf 0.25, IoU 0.7),
  3. mAP50-95 at conf 0.001 with the value from the Python decoding (score.py), and the number of images in which the
     float rounding of the boxes flips an NMS decision.
It also reports how many anchors pass the threshold per image, which is what the decoding time on the CPU depends on.
No board needed. usage: decode_cut_c_check.py <variant> [size=256] [out.json]     (EVAL=<prefix> as in score.py)
"""
import sys, os, json, ctypes, subprocess, tempfile, numpy as np, torch
from pathlib import Path
W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "tools"))
import decode_cut as DC, score as SC
from ultralytics.utils import ops

class Level(ctypes.Structure):
    """ycd_level_t of yolo_cut_decode.h: one scale of the head. The fields must keep the order of the C struct."""
    _fields_ = [("box", ctypes.POINTER(ctypes.c_int8)), ("cls", ctypes.POINTER(ctypes.c_int8)), ("box_scale", ctypes.c_float),
                ("box_zp", ctypes.c_int32), ("cls_scale", ctypes.c_float), ("cls_zp", ctypes.c_int32), ("h", ctypes.c_int32),
                ("w", ctypes.c_int32), ("stride", ctypes.c_int32)]
class Cfg(ctypes.Structure):
    """ycd_cfg_t: number of classes, memory layout (0 = HWC, 1 = CHW) and confidence threshold."""
    _fields_ = [("nc", ctypes.c_int32), ("layout", ctypes.c_int), ("conf", ctypes.c_float)]
class Det(ctypes.Structure):
    """ycd_det_t: one detection in input pixels. DET below is the same record as a numpy dtype."""
    _fields_ = [("cx", ctypes.c_float), ("cy", ctypes.c_float), ("w", ctypes.c_float), ("h", ctypes.c_float), ("score", ctypes.c_float),
                ("cls", ctypes.c_int32), ("anchor", ctypes.c_int32)]
DET = np.dtype([("cx", "f4"), ("cy", "f4"), ("w", "f4"), ("h", "f4"), ("score", "f4"), ("cls", "i4"), ("anchor", "i4")])

def build():
    """Compile yolo_cut_decode.c into a shared library in a temporary folder and load it with ctypes."""
    lib = Path(tempfile.mkdtemp()) / "libycd.so"
    subprocess.check_call(["cc", "-std=c99", "-O2", "-Wall", "-Wextra", "-fPIC", "-shared", "-o", str(lib), str(W / "cut_decode/yolo_cut_decode.c"), "-lm"])
    L = ctypes.CDLL(str(lib))
    L.ycd_decode.restype = ctypes.c_int32; L.ycd_nms.restype = ctypes.c_int32
    L.ycd_nms.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_int32]
    return L

def main():
    """Run the three checks of the module text on one variant, print the result as JSON and write it if a file is given."""
    name, S = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 256
    z = np.load(W / "variants" / name / "board.npz", allow_pickle=True)
    meta = json.loads(str(z["meta"]))["outputs"]
    keys = sorted(k for k in z.files if k.startswith("out"))
    assert len(keys) == 6, "not a cut-head run"
    f = [z[k] for k in keys]                                   # float, (N, C, H, W)
    # back to the INT8 values of the board; the two asserts make sure that this step loses nothing
    q = [np.round(a / m["scale"]).astype(np.int32) + m["zp"] for a, m in zip(f, meta)]
    assert all(x.min() >= -128 and x.max() <= 127 for x in q)
    assert all(np.array_equal(((x - m["zp"]) * np.float32(m["scale"])).astype(np.float32), a) for x, a, m in zip(q, f, meta)), "INT8 values not recovered exactly"
    q = [x.astype(np.int8) for x in q]
    N = len(q[0]); nc = next(x.shape[1] for x in q if x.shape[1] != 64)
    # box tensors have 64 channels, class tensors nc; largest grid first, that is stride 8, 16, 32
    box = sorted([i for i in range(6) if q[i].shape[1] == 64], key=lambda i: -q[i].shape[2])
    cls = sorted([i for i in range(6) if q[i].shape[1] != 64], key=lambda i: -q[i].shape[2])
    ref = DC.decode(f, S); ref[:, :4] *= S                     # Python decoding: (N, 4 + nc, A), boxes in pixels
    A = ref.shape[2]
    L = build()
    buf = (Det * A)()
    ctx = ctypes.create_string_buffer(64 * 1024)               # ycd_ctx_t, about 32 KiB
    def run(img, conf, layout):
        """C decoding of image img at threshold conf (layout 1 = CHW, 0 = HWC). Returns the detections as a DET array."""
        lv = (Level * 3)(); keep = []
        for j, (b, c) in enumerate(zip(box, cls)):
            tb, tc = q[b][img], q[c][img]
            if layout == 0:
                tb, tc = tb.transpose(1, 2, 0), tc.transpose(1, 2, 0)
            # keep holds the arrays, so that they stay alive while the C code reads them through the pointers
            tb, tc = np.ascontiguousarray(tb), np.ascontiguousarray(tc); keep += [tb, tc]
            h = q[b].shape[2]
            lv[j] = Level(tb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), tc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                          meta[b]["scale"], meta[b]["zp"], meta[c]["scale"], meta[c]["zp"], h, q[b].shape[3], S // h)
        npass = ctypes.c_int32(0)
        assert L.ycd_init(ctx, lv, 3, ctypes.byref(Cfg(nc, layout, conf))) == 0
        n = L.ycd_decode(ctx, lv, buf, A, ctypes.byref(npass))
        assert n == npass.value
        return np.frombuffer(buf, DET, n).copy()
    out = {"variant": name, "size": S, "images": N, "anchors": A, "classes": int(nc)}
    # 1. decoding at conf 0.25, both layouts
    worst = {"box_px": 0.0, "score": 0.0}; npass = []
    for layout in (1, 0):
        for i in range(N):
            d = run(i, 0.25, layout)
            sc = ref[i, 4:]; m = sc.max(0) > 0.25
            idx = np.nonzero(m)[0]
            assert np.array_equal(d["anchor"], idx), (i, layout, "different anchors pass")
            assert np.array_equal(d["cls"], sc[:, idx].argmax(0)), (i, layout, "different classes")
            if len(idx):
                worst["score"] = max(worst["score"], float(np.abs(d["score"] - sc[:, idx].max(0)).max()))
                worst["box_px"] = max(worst["box_px"], float(np.abs(np.stack([d[k] for k in ("cx", "cy", "w", "h")]) - ref[i, :4][:, idx]).max()))
            if layout == 1:
                npass.append(len(idx))
    out["conf_0.25"] = {"same_anchors_and_classes": True, "max_abs_score_diff": worst["score"], "max_abs_box_diff_px": worst["box_px"],
                        "anchors_passing_per_image": {"mean": float(np.mean(npass)), "median": float(np.median(npass)), "max": int(np.max(npass))}}
    # 2. NMS at conf 0.25, IoU 0.7 against Ultralytics
    refdet = ops.non_max_suppression(torch.from_numpy(ref.copy()), conf_thres=0.25, iou_thres=0.7, max_det=300)
    same = 0; kept = []
    for i in range(N):
        d = run(i, 0.25, 1)
        arr = (Det * max(len(d), 1))()
        if len(d):
            ctypes.memmove(arr, d.ctypes.data, d.nbytes)
        k = L.ycd_nms(arr, len(d), 0.7, 300)
        dk = np.frombuffer(arr, DET, k).copy(); kept.append(k)
        r = refdet[i].numpy()
        a = sorted((int(c), round(float(s), 4)) for c, s in zip(dk["cls"], dk["score"]))
        b = sorted((int(c), round(float(s), 4)) for c, s in zip(r[:, 5], r[:, 4]))
        same += a == b
    out["nms_0.25_0.7"] = {"images_with_same_detections_as_ultralytics": same, "detections_per_image_mean": float(np.mean(kept)), "max": int(np.max(kept))}
    # 3. mAP at conf 0.001: C decoding into the dense layout (best class per anchor only, as the NMS in score.py uses it)
    gts = np.load(W / f"work/{os.environ.get('EVAL', 'eval')}_gt_{S}.npy", allow_pickle=True)[:N]
    y = np.zeros_like(ref); npass2 = []
    for i in range(N):
        d = run(i, 0.001, 1); npass2.append(len(d))
        for k, key in enumerate(("cx", "cy", "w", "h")):
            y[i, k, d["anchor"]] = d[key]
        y[i, 4 + d["cls"], d["anchor"]] = d["score"]
    # The boxes of both paths differ by float rounding only (see max_abs_box_diff_px). Such a difference can still flip a single NMS
    # decision that lies exactly at the IoU threshold; with 100 images one flip is visible in mAP. Count the images where that happens,
    # and score the C scores and classes with the Python boxes as well: that value must equal the Python decoding.
    nms = lambda v: ops.non_max_suppression(torch.from_numpy(v.copy()), conf_thres=0.001, iou_thres=0.7, max_det=300)   # copy: NMS writes into its input
    flips = sum(len(u) != len(v) or not torch.allclose(u, v, atol=1e-3) for u, v in zip(nms(y), nms(ref)))
    y_pybox = y.copy(); y_pybox[:, :4] = np.where((ref[:, 4:].max(1) > 0.001)[:, None, :], ref[:, :4], 0)
    out["mAP50-95"] = {"c_decoding": SC.score(y.copy(), gts)["mAP50-95"], "python_decoding": SC.score(ref.copy(), gts)["mAP50-95"],
                       "c_scores_with_python_boxes": SC.score(y_pybox, gts)["mAP50-95"]}
    out["conf_0.001"] = {"anchors_passing_per_image": {"mean": float(np.mean(npass2)), "max": int(np.max(npass2))},
                         "images_with_different_nms_output": int(flips)}
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
