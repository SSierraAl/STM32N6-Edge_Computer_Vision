"""Test data for the decode benchmark on the board (Application/NUCLEO-N657X0-Q/Src/app_decode_bench.c).

Takes the stored board outputs of cut-head variants, picks images (by default the one with the median number of anchors
above conf 0.25 and the one with the most), and writes their INT8 tensors into one binary file, which
tools/decode_bench_run.py loads into the RAM of the board.
Next to it, a JSON file holds what the C decoder returns for these images on the PC (anchors passing, detections after
NMS and a checksum, per threshold), so that tools/decode_bench_run.py can check the board against the PC.
usage: decode_bench_data.py <out.bin> <variant>:<size>[:<image>,<image>...] [<variant>:<size>...]
"""
import sys, json, struct, ctypes, numpy as np
from pathlib import Path
W = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(W / "tools"))
import decode_cut_c_check as T

CONF_MILLI = [250, 50, 1]                                    # as in app_decode_bench.c
IOU, MAX_KEEP = 0.7, 300

def load(name):
    """the INT8 tensors of one variant as the board produced them: (tensors, their scale and zero point, indices of the
    three box tensors, indices of the three class tensors), box and class tensors ordered stride 8, 16, 32"""
    z = np.load(W / "variants" / name / "board.npz", allow_pickle=True)
    meta = json.loads(str(z["meta"]))["outputs"]
    keys = sorted(k for k in z.files if k.startswith("out"))
    # board.npz holds the dequantized float outputs: turn them back into INT8 with scale and zero point
    q = [(np.round(z[k] / m["scale"]).astype(np.int32) + m["zp"]).astype(np.int8) for k, m in zip(keys, meta)]
    box = sorted([i for i in range(6) if q[i].shape[1] == 64], key=lambda i: -q[i].shape[2])
    cls = sorted([i for i in range(6) if q[i].shape[1] != 64], key=lambda i: -q[i].shape[2])
    return q, meta, box, cls

def pc_decode(L, q, meta, box, cls, S, img, conf_milli, layout=1):
    """the C decoder on the PC: (anchors passing, kept after NMS, checksum as in app_decode_bench.c)"""
    nc = q[cls[0]].shape[1]; A = sum(q[b].shape[2] * q[b].shape[3] for b in box)
    lv = (T.Level * 3)(); keep = []
    for j, (b, c) in enumerate(zip(box, cls)):
        tb, tc = q[b][img], q[c][img]
        if layout == 0:
            tb, tc = tb.transpose(1, 2, 0), tc.transpose(1, 2, 0)
        # keep holds the arrays, so that they stay alive while the C code reads them through the pointers
        tb, tc = np.ascontiguousarray(tb), np.ascontiguousarray(tc); keep += [tb, tc]
        h = q[b].shape[2]
        lv[j] = T.Level(tb.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), tc.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)),
                        meta[b]["scale"], meta[b]["zp"], meta[c]["scale"], meta[c]["zp"], h, q[b].shape[3], S // h)
    buf = (T.Det * A)(); ctx = ctypes.create_string_buffer(64 * 1024); npass = ctypes.c_int32(0)
    # the threshold as a float32 division, as app_decode_bench.c computes it, so that PC and board compare with the same value
    conf = float(np.float32(conf_milli) / np.float32(1000))
    assert L.ycd_init(ctx, lv, 3, ctypes.byref(T.Cfg(nc, layout, conf))) == 0
    n = L.ycd_decode(ctx, lv, buf, A, ctypes.byref(npass))
    d = np.frombuffer(buf, T.DET, n)
    chk = int((d["anchor"].astype(np.uint64) * 31 + d["cls"].astype(np.uint64)).sum() % 2**32)
    k = L.ycd_nms(buf, n, IOU, MAX_KEEP)
    return int(npass.value), int(k), chk

def main():
    """write the binary test data for the board and, next to it, the JSON with the PC results of the same images"""
    out = Path(sys.argv[1]); L = T.build()
    # file header: magic number ("YCD1", BENCH_MAGIC in app_decode_bench.c) and the number of sets; all fields little endian
    blob = bytearray(struct.pack("<II", 0x31444359, len(sys.argv) - 2)); expected = {"conf_milli": CONF_MILLI, "iou": IOU, "max_keep": MAX_KEEP, "sets": []}
    for spec in sys.argv[2:]:
        parts = spec.split(":"); name, S = parts[0], int(parts[1])
        q, meta, box, cls = load(name)
        N = len(q[0]); nc = q[cls[0]].shape[1]
        if len(parts) > 2:
            imgs = [int(x) for x in parts[2].split(",")]
        else:
            # no images given: the image with the median number of anchors above conf 0.25 and the one with the most
            cnt = np.array([pc_decode(L, q, meta, box, cls, S, i, 250)[0] for i in range(N)])
            order = np.argsort(cnt, kind="stable")
            imgs = [int(order[N // 2]), int(order[-1])]
        bytes_per_image = sum(q[i][0].size for i in box + cls)
        blob += struct.pack("<IIII", S, nc, len(imgs), bytes_per_image)
        for b, c in zip(box, cls):
            h, w = q[b].shape[2:]
            blob += struct.pack("<IIIfifi", h, w, S // h, meta[b]["scale"], meta[b]["zp"], meta[c]["scale"], meta[c]["zp"])
        blob += struct.pack(f"<{len(imgs)}I", *imgs)
        for i in imgs:
            for b, c in zip(box, cls):                      # per scale: box tensor, class tensor, both CHW
                blob += q[b][i].tobytes() + q[c][i].tobytes()
        # every set starts on a 4-byte boundary; app_decode_bench.c rounds its read pointer up the same way
        blob += b"\0" * (-len(blob) % 4)
        e = {"variant": name, "size": S, "classes": int(nc), "anchors": int(sum(q[b].shape[2] * q[b].shape[3] for b in box)),
             "bytes_per_image": int(bytes_per_image), "images": {}}
        for i in imgs:
            e["images"][str(i)] = {}
            for m in CONF_MILLI:
                r = [pc_decode(L, q, meta, box, cls, S, i, m, layout) for layout in (1, 0)]
                assert r[0] == r[1], "layouts disagree on the PC"
                e["images"][str(i)][str(m)] = dict(zip(("pass", "keep", "sum"), r[0]))
        expected["sets"].append(e)
        print(name, S, "images", imgs, {i: e["images"][str(i)]["250"] for i in imgs})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob); out.with_suffix(".json").write_text(json.dumps(expected, indent=1))
    print("written", out, len(blob), "bytes")

if __name__ == "__main__":
    main()
