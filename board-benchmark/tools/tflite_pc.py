"""Run a full-integer TFLite detector on the PC (TFLite interpreter) on the board test images, save like host_run.
usage: tflite_pc.py <model.tflite> <out.npz> [n=100]"""
import sys, os, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))    # board-benchmark/
n = int(sys.argv[3]) if len(sys.argv) > 3 else 100
x = np.load(f"{W}/work/eval_u8_256.npy")[:n]           # (n, 256, 256, 3) uint8, RGB, letterboxed
it = tf.lite.Interpreter(model_path=sys.argv[1], num_threads=2); it.allocate_tensors()
inp = it.get_input_details()[0]; outs = it.get_output_details()
print("input", inp["dtype"], inp["shape"], inp["quantization"]); [print("output", o["dtype"], o["shape"], o["quantization"]) for o in outs]
res = []
for i in range(n):
    xi = x[i:i+1].astype(np.float32) / 255.0
    s, z = inp["quantization"]
    if inp["dtype"] != np.float32:
        xi = np.clip(np.round(xi / s + z), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
    it.set_tensor(inp["index"], xi); it.invoke()
    o = outs[0]; y = it.get_tensor(o["index"]).astype(np.float32)
    s, z = o["quantization"]
    if o["dtype"] != np.float32: y = (y - z) * s
    res.append(y)
y = np.concatenate(res)
np.savez_compressed(sys.argv[2], out0=y); print("saved", y.shape, "range", float(y.min()), float(y.max()))
