"""ONNX Runtime static QDQ quantization in the ST scheme (int8 per-channel symmetric weights, int8 per-tensor asymmetric activations).
usage: quant_qdq.py <fp32.onnx> <out.onnx> <MinMax|Percentile|Entropy> [decode_float] [size]"""
import sys, numpy as np, onnx
from pathlib import Path
from onnxruntime.quantization import quantize_static, CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
W = Path(__file__).resolve().parents[1]
src, dst, method = sys.argv[1:4]
decode_float = "decode_float" in sys.argv
head_float = "head_float" in sys.argv
S = [a for a in sys.argv[4:] if a.isdigit()]
S = S[0] if S else "256"
class R(CalibrationDataReader):
    def __init__(s, n):
        import os
        s.x = np.load(W/f"work/{os.environ.get('CALIB', 'calib')}_u8_{S}.npy")[:n]  # CALIB=<prefix> selects another calibration set
        s.i = 0
    def get_next(s):
        if s.i >= len(s.x):
            return None
        a = s.x[s.i:s.i+1].transpose(0, 3, 1, 2).astype(np.float32) / 255
        s.i += 1
        return {"images": a}
excl = []
if decode_float or head_float:
    g = onnx.load(src).graph
    H = max(int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model."))
    excl = [n.name for n in g.node if n.name.startswith(f"/model.{H}/") and (head_float or ("/cv2." not in n.name and "/cv3." not in n.name))]
    print("float nodes:", len(excl))
extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
if method != "MinMax":
    extra["CalibMaxIntermediateOutputs"] = 10
if method == "Percentile":
    extra["CalibPercentile"] = 99.999
n = 300 if method == "MinMax" else 100
quantize_static(src, dst, R(n), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                calibrate_method=getattr(CalibrationMethod, method), nodes_to_exclude=excl, extra_options=extra)
print("ok", dst, n, "calibration images")
