"""Sequential empirical bias correction in the ST scheme. Convs are visited in graph order; for each one the per-channel mean difference
between the FP32 output and the quantized output (with all earlier corrections already applied) is added to its bias.
The corrected biases are then written into the FP32 model, which is quantized normally. usage: bias_correct.py <model>"""
import sys, json, time, numpy as np, onnx, onnxruntime as ort
from pathlib import Path
from onnx import numpy_helper
from onnxruntime.quantization import quantize_static, CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType
sys.path.insert(0, str(Path(__file__).parent))
import pcval
W = Path(__file__).resolve().parents[1]
M = sys.argv[1]
S = 256
N = 32
src = str(W/f"work/{M}_{S}_split.onnx")
calib = np.load(W/f"work/calib_u8_{S}.npy")
prep = lambda u: u.transpose(0, 3, 1, 2).astype(np.float32) / 255
X = prep(calib[:N])
class R(CalibrationDataReader):
    def __init__(s):
        s.i = 0
    def get_next(s):
        if s.i >= 300:
            return None
        a = prep(calib[s.i:s.i+1])
        s.i += 1
        return {"images": a}
def quant(fp, dst, bias=True):
    quantize_static(fp, dst, R(), quant_format=QuantFormat.QDQ, per_channel=True, activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax, extra_options={"ActivationSymmetric": False, "WeightSymmetric": True, "QuantizeBias": bias})
so = ort.SessionOptions()
so.log_severity_level = 3
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
def chan_mean(model, tensor):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    del m.graph.output[:]
    m.graph.output.append(onnx.helper.make_empty_tensor_value_info(tensor))
    s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return np.mean([s.run(None, {"images": X[i:i+1]})[0].mean(axis=(0, 2, 3)) for i in range(N)], axis=0)
t0 = time.time()
fpm = onnx.load(src)
convs = [(n.output[0], n.input[2]) for n in fpm.graph.node if n.op_type == "Conv" and len(n.input) > 2]
ref = {o: chan_mean(fpm, o) for o, _ in convs}
sim_p = str(W/f"work/{M}_{S}_split_bc_sim.onnx")
quant(src, sim_p, bias=False)
sim = onnx.load(sim_p)
ini = {i.name: i for i in sim.graph.initializer}
shifts = []
for k, (o, b) in enumerate(convs):
    d = (ref[o] - chan_mean(sim, o)).astype(np.float32)
    arr = numpy_helper.to_array(ini[b])
    ini[b].CopyFrom(numpy_helper.from_array((arr + d).astype(np.float32), b))
    shifts.append({"conv": o, "mean_abs_shift": float(np.abs(d).mean()), "rel_to_std": float(np.abs(d).mean() / (np.abs(ref[o]).mean() + 1e-9))})
    if k % 10 == 0:
        print(f"conv {k}/{len(convs)} shift {shifts[-1]['mean_abs_shift']:.4f} {time.time()-t0:.0f}s", flush=True)
fi = {i.name: i for i in fpm.graph.initializer}
for _, b in convs:
    fi[b].CopyFrom(ini[b])
cur = str(W/f"work/{M}_{S}_split_bc_fp.onnx")
onnx.save(fpm, cur)
q = str(W/f"work/{M}_{S}_split_bc_qdq.onnx")
quant(cur, q)
res = {"pcval_mAP_before": pcval.evaluate(str(W/f"work/{M}_{S}_split_MinMax_qdq.onnx")), "pcval_mAP_after": pcval.evaluate(q), "shifts": shifts, "seconds": time.time() - t0}
json.dump(res, open(W/f"work/{M}_{S}_bias_correct_report.json", "w"), indent=1)
print("done before", round(res["pcval_mAP_before"], 4), "after", round(res["pcval_mAP_after"], 4))
