"""Weight-side methods via AMD Quark (the library ST integrates): base | adaround | adaquant | bc | cle
All in the ST scheme: int8 per-channel symmetric weights, int8 per-tensor asymmetric activations (MinMax), QDQ, split outputs.
Calibrates with the images chosen by calib_select.py (diverse_idx in its report), so run that first.
Needs the Quark environment (.quarkvenv) and, on macOS, the .dylib link described in README.md;
without it AdaRound and AdaQuant silently skip every layer.
usage (quark venv): quark_quant.py <model> <method> [iterations]
"""
import sys, json, time, numpy as np
from pathlib import Path
import quark.onnx as qo
from quark.onnx import QConfig, QLayerConfig, Int8Spec, ModelQuantizer, CalibMethod, QuantGranularity, AdaRoundConfig, AdaQuantConfig, BiasCorrectionConfig, CLEConfig
from onnxruntime.quantization import CalibrationDataReader
W = Path(__file__).resolve().parents[1]
M, meth = sys.argv[1], sys.argv[2]
it = int(sys.argv[3]) if len(sys.argv) > 3 else 300
S = 256
src = str(W/f"work/{M}_{S}_split.onnx")
dst = str(W/f"work/{M}_{S}_split_quark_{meth}_qdq.onnx")
calib = np.load(W/f"work/calib_u8_{S}.npy")
idx = json.load(open(W/f"work/{M}_{S}_calib_select_report.json"))["diverse_idx"]
class R(CalibrationDataReader):
    """Calibration reader over the selected calibration images."""
    def __init__(s):
        """Start at the first selected image."""
        s.i = 0
    def get_next(s):
        """Return the next image as a float NCHW input (0..1), or None when all images are used."""
        if s.i >= len(idx):
            return None
        a = calib[idx[s.i]:idx[s.i]+1].transpose(0, 3, 1, 2).astype(np.float32) / 255
        s.i += 1
        return {"images": a}
    def rewind(s):
        """Start again at the first image (Quark reads the data more than once)."""
        s.i = 0
# ST scheme expressed in Quark terms: activations asymmetric per tensor, weights symmetric per channel, MinMax.
g = QLayerConfig(activation=Int8Spec(symmetric=False, calibration_method=CalibMethod.MinMax, quant_granularity=QuantGranularity.Tensor),
                 weight=Int8Spec(symmetric=True, calibration_method=CalibMethod.MinMax, quant_granularity=QuantGranularity.Channel))
algo = {"base": [], "adaround": [AdaRoundConfig(num_iterations=it, data_size=64, learning_rate=0.1)],
        "adaquant": [AdaQuantConfig(num_iterations=it, data_size=64, learning_rate=1e-5)], "bc": [BiasCorrectionConfig()], "cle": [CLEConfig()]}[meth]
t0 = time.time()
ModelQuantizer(QConfig(global_config=g, algo_config=algo)).quantize_model(src, dst, R())
print("ok", dst, f"{time.time()-t0:.0f}s")
