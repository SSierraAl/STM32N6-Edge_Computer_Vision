"""W8A16 for the decode part of the head: int8 per-channel weights everywhere, int16 activations (zero-point 0, power-of-two scale,
as ST requires) for the head decode tensors.
box_only restricts int16 to the box arithmetic (Mul, Sub, Add, Div, Slice outside the DFL).
Result with ST Edge AI 4.0.1: 16 bit before Sigmoid or Softmax stops the compiler; box_only compiles,
but the board returns wrong boxes (mAP 0). Needs version 4.1.
usage: quant_w8a16.py <fp32.onnx> <out.onnx> [all_head|box_only]
"""
import sys, math, numpy as np, onnx, onnxruntime as ort
from pathlib import Path
from onnxruntime.quantization import quantize_static, CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
W = Path(__file__).resolve().parents[1]
src, dst = sys.argv[1:3]
all_head = "all_head" in sys.argv
m = onnx.load(src)
g = m.graph
H = max(int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model."))
sel = [n for n in g.node if n.name.startswith(f"/model.{H}/") and (all_head or ("/cv2." not in n.name and "/cv3." not in n.name))]
box_only = "box_only" in sys.argv
if box_only:
    sel = [n for n in sel if n.op_type in ("Mul", "Sub", "Add", "Div", "Slice") and "/dfl/" not in n.name]
tens = sorted({o for n in sel for o in n.output})
print([n.name for n in sel])
# measure ranges of those tensors on calibration images
m2 = onnx.load(src)
have = {o.name for o in m2.graph.output}
m2.graph.output.extend([onnx.helper.make_empty_tensor_value_info(t) for t in tens if t not in have])
s = ort.InferenceSession(m2.SerializeToString(), providers=["CPUExecutionProvider"])
names = [o.name for o in s.get_outputs()]
x = np.load(W/"work/calib_u8_256.npy")
mx = {t: 0.0 for t in tens}
for i in range(100):
    for nme, a in zip(names, s.run(None, {"images": x[i:i+1].transpose(0, 3, 1, 2).astype(np.float32)/255})):
        if nme in mx:
            mx[nme] = max(mx[nme], float(np.abs(a).max()))
# Symmetric int16 with zero point 0 and the smallest power-of-two scale that still covers max|x|, as ST requires for W8A16.
ov = {t: [{"quant_type": QuantType.QInt16, "scale": np.array(2.0**math.ceil(math.log2(max(v, 1e-6)/32767)), np.float32), "zero_point": np.array(0, np.int16)}] for t, v in mx.items()}
# QuantizeLinear/DequantizeLinear accept int16 only from ONNX opset 21 on.
m21 = onnx.version_converter.convert_version(m, 21)
onnx.save(m21, dst+".op21.onnx")
class R(CalibrationDataReader):
    """Calibration reader: the first 300 calibration images, one at a time."""
    def __init__(s):
        """Start at the first calibration image."""
        s.i = 0
    def get_next(s):
        """Return the next image as a float NCHW input (0..1), or None when all images are used."""
        if s.i >= 300:
            return None
        a = x[s.i:s.i+1].transpose(0, 3, 1, 2).astype(np.float32)/255
        s.i += 1
        return {"images": a}
quantize_static(dst+".op21.onnx", dst, R(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                calibrate_method=CalibrationMethod.MinMax, extra_options={"ActivationSymmetric": False, "WeightSymmetric": True, "TensorQuantOverrides": ov})
print("ok", dst, len(tens), "tensors in int16")
