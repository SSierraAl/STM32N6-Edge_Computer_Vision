"""Run the eval images through the model that is loaded on the board. usage: board_run.py <out.npz> [n_images] [size]"""
import sys, json, time, numpy as np
from pathlib import Path
np.fromstring = lambda s, dtype=float, **k: np.frombuffer(s, dtype=dtype).copy()  # ST runner still uses the removed numpy API
from stm_ai_runner import AiRunner
W = Path(__file__).resolve().parents[1]
out, n, S = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200, sys.argv[3] if len(sys.argv) > 3 else "256"
r = AiRunner()
import glob
r.connect(f"serial:{sorted(glob.glob('/dev/cu.usbmodem*'))[0]}:921600")
assert r.is_connected, r.get_error()
ii, oo = r.get_input_infos(), r.get_output_infos()
print("IN ", [{k: v for k, v in d.items() if k != 'io_tensor'} for d in ii])
print("OUT", [{k: v for k, v in d.items() if k != 'io_tensor'} for d in oo])
import os
x = np.load(W/f"work/{os.environ.get('EVAL', 'eval')}_u8_{S}.npy")[:n]  # EVAL=<prefix> selects another test set
i0 = ii[0]
dt = np.dtype(i0["type"])
shp = tuple(i0["shape"][1:])
if dt == np.uint8:
    xin = x
elif dt == np.int8:
    xin = (x.astype(np.int16) - 128).astype(np.int8)
else:
    xin = (x.astype(np.float32) / 255.0)
if shp != xin.shape[1:]:
    xin = np.ascontiguousarray(xin.transpose(0, 3, 1, 2))
    assert shp == xin.shape[1:], (shp, xin.shape)
outs, durs, t0 = [[] for _ in oo], [], time.time()
for k in range(0, n, 10):
    o, prof = r.invoke(xin[k:k+10], mode=AiRunner.Mode.IO_ONLY, disable_pb=True)
    durs += list(prof["c_durations"])
    for j, a in enumerate(o):
        d = oo[j]
        a = a.astype(np.float32)
        if np.dtype(d["type"]) != np.float32 and d.get("scale"):
            a = (a - d["zero_point"]) * d["scale"]
        outs[j].append(a)
    print(f"\r{k+10}/{n} {time.time()-t0:.0f}s", end="", flush=True)
r.disconnect()
res = {f"out{j}": np.concatenate(v) for j, v in enumerate(outs)}
meta = {"ms_mean": float(np.mean(durs)), "ms_min": float(np.min(durs)), "ms_max": float(np.max(durs)), "n": n,
        "inputs": [{"type": str(np.dtype(d["type"])), "shape": list(d["shape"]), "scale": float(d.get("scale") or 0), "zp": int(d.get("zero_point") or 0)} for d in ii],
        "outputs": [{"name": d.get("name"), "type": str(np.dtype(d["type"])), "shape": list(d["shape"]), "scale": float(d.get("scale") or 0), "zp": int(d.get("zero_point") or 0)} for d in oo]}
np.savez_compressed(out, meta=json.dumps(meta), **res)
print("\n", json.dumps(meta))
