"""ONNX Runtime static QDQ quantization in the ST scheme (int8 per-channel symmetric weights, int8 per-tensor asymmetric activations).

This is the scheme the Neural-ART NPU executes; ST documents ONNX QDQ as the input format for the STM32N6.
decode_float keeps the box decoding at the end of the head in float, head_float the whole head (both run on the CPU then).
usage: quant_qdq.py <fp32.onnx> <out.onnx> <MinMax|Percentile|Entropy> [decode_float|head_float] [size]
       CALIB=<prefix> calibrates with work/<prefix>_u8_<size>.npy instead of work/calib_u8_<size>.npy
"""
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
    """Calibration reader: the first n images of the calibration set, one at a time."""
    def __init__(s, n):
        """Load the first n calibration images (uint8, NHWC) of the chosen input size."""
        import os
        s.x = np.load(W/f"work/{os.environ.get('CALIB', 'calib')}_u8_{S}.npy")[:n]  # CALIB=<prefix> selects another calibration set
        s.i = 0
    def get_next(s):
        """Return the next image as a float NCHW input (0..1), or None when all images are used."""
        if s.i >= len(s.x):
            return None
        a = s.x[s.i:s.i+1].transpose(0, 3, 1, 2).astype(np.float32) / 255
        s.i += 1
        return {"images": a}
excl = []
if decode_float or head_float:
    # The head is the last /model.<N>/ block. decode_float excludes everything in it except the cv2 (box) and
    # cv3 (class) conv branches, i.e. the decoding (DFL, anchors, Sigmoid); head_float excludes the whole head.
    g = onnx.load(src).graph
    H = max(int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model."))
    excl = [n.name for n in g.node if n.name.startswith(f"/model.{H}/") and (head_float or ("/cv2." not in n.name and "/cv3." not in n.name))]
    print("float nodes:", len(excl))
# ST scheme: weights symmetric (zero point 0) and per channel, activations asymmetric and per tensor.
extra = {"ActivationSymmetric": False, "WeightSymmetric": True}
if method != "MinMax":
    extra["CalibMaxIntermediateOutputs"] = 10  # collect activations in chunks of 10 images, keeps memory low
if method == "Percentile":
    extra["CalibPercentile"] = 99.999
# Percentile and Entropy keep histograms of every tensor in memory; with 8 GB of host RAM they get 100 images, MinMax 300.
n = 300 if method == "MinMax" else 100
quantize_static(src, dst, R(n), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                calibrate_method=getattr(CalibrationMethod, method), nodes_to_exclude=excl, extra_options=extra)
print("ok", dst, n, "calibration images")
