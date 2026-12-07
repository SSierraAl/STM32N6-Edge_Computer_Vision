"""Send the test images to the model loaded on the board and save the raw outputs and the measured times.

Talks to ST's NPU_Validation firmware over the ST-Link serial port with ST's ai_runner (needs the .bbvenv
environment, see run_variant.sh). Input: work/<EVAL>_u8_<size>.npy (EVAL defaults to eval).
Output: one float array per model output (int8 outputs are dequantized) and, in `meta`, the inference time per image
as reported by the board, plus the input and output tensor descriptions.
usage: board_run.py <out.npz> [n_images=200] [size=256]
"""
import sys, json, time, numpy as np
from pathlib import Path
np.fromstring = lambda s, dtype=float, **k: np.frombuffer(s, dtype=dtype).copy()  # ST runner still uses the removed numpy API
from stm_ai_runner import AiRunner
W = Path(__file__).resolve().parents[1]
out, n, S = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200, sys.argv[3] if len(sys.argv) > 3 else "256"
r = AiRunner()
import glob
# The port name changes after a USB re-plug, so take the first ST-Link port. Keep 921600 baud:
# at 2764800 the ST-Link V3 hung until the cable was re-plugged.
r.connect(f"serial:{sorted(glob.glob('/dev/cu.usbmodem*'))[0]}:921600")
assert r.is_connected, r.get_error()
ii, oo = r.get_input_infos(), r.get_output_infos()
print("IN ", [{k: v for k, v in d.items() if k != 'io_tensor'} for d in ii])
print("OUT", [{k: v for k, v in d.items() if k != 'io_tensor'} for d in oo])
import os
x = np.load(W/f"work/{os.environ.get('EVAL', 'eval')}_u8_{S}.npy")[:n]  # EVAL=<prefix> selects another test set
# The test images are uint8 RGB in HWC order. Convert them to what the compiled model expects: uint8 unchanged
# (run_variant.sh compiles with --input-data-type uint8), int8 shifted by 128, float scaled to 0..1, NCHW if needed.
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
# IO_ONLY: only inputs and outputs travel over the serial port (about 5 s per image). c_durations is the
# inference time measured on the board itself, so the slow transfer does not count.
for k in range(0, n, 10):
    o, prof = r.invoke(xin[k:k+10], mode=AiRunner.Mode.IO_ONLY, disable_pb=True)
    durs += list(prof["c_durations"])
    for j, a in enumerate(o):
        d = oo[j]
        a = a.astype(np.float32)
        if np.dtype(d["type"]) != np.float32 and d.get("scale"):  # integer output: dequantize, so score.py sees floats as from the PC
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
