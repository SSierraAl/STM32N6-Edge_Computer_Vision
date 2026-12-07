"""Where does the INT8 loss come from? Splits the quantization error into weights and activations and ranks every layer.
Stage table: FP32, W8A32 (only weights quantized), W32A8 (only activations quantized), W8A8.
Layer ranking: one conv weight quantized at a time, one activation tensor quantized at a time; error = deviation of the model outputs from FP32.
usage: decompose.py <fp32.onnx> <w8a8_qdq.onnx> <report.json> [n_images_for_ranking=64]   (PC only, nothing here runs on the board)"""
import sys, json, copy, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper as nh
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pcval
fp_path, q_path, rep = sys.argv[1:4]
NR = int(sys.argv[4]) if len(sys.argv) > 4 else 64
F, Q = onnx.load(fp_path), onnx.load(q_path)
TMP = str(Path(rep).with_suffix(".tmp.onnx"))

def deq(model, node):
    """float value that a DequantizeLinear on an initializer produces"""
    I = {i.name: i for i in model.graph.initializer}
    q, s, z = (nh.to_array(I[n]) for n in node.input[:3])
    ax = next((a.i for a in node.attribute if a.name == "axis"), None)
    if s.ndim and ax is not None:
        sh = [1] * q.ndim
        sh[ax] = -1
        s, z = s.reshape(sh), z.reshape(sh)
    return ((q.astype(np.float64) - z) * s).astype(np.float32)

def w8a32(only=None):
    """FP32 graph whose conv weights carry exactly the values the INT8 model uses (optionally only one layer)"""
    m = copy.deepcopy(F)
    I = {i.name: i for i in m.graph.initializer}
    QI = {i.name for i in Q.graph.initializer}
    for n in Q.graph.node:
        if n.op_type != "DequantizeLinear" or n.input[0] not in QI:
            continue
        base = n.input[0][:-len("_quantized")]
        if not base.endswith(".weight") or (only and base != only):
            continue
        I[base].CopyFrom(nh.from_array(deq(Q, n), base))
    return m

def strip(keep_weights=False, keep_act=None):
    """W8A8 graph with weight/bias/constant Q-DQ replaced by FP32 values, and all activation Q-DQ pairs removed except keep_act ('all' keeps every pair)"""
    m = copy.deepcopy(Q)
    g = m.graph
    FI = {i.name: i for i in F.graph.initializer}
    QI = {i.name for i in g.initializer}
    drop = []
    if not keep_weights:
        for n in g.node:
            if n.op_type == "DequantizeLinear" and n.input[0] in QI:
                base = n.input[0][:-len("_quantized")]
                g.initializer.append(nh.from_array(nh.to_array(FI[base]), n.output[0]))
                drop.append(n)
    if keep_act != "all":
        prod = {o: n for n in g.node for o in n.output}
        outs = {o.name for o in g.output}
        for d in [n for n in g.node if n.op_type == "DequantizeLinear" and n.input[0] not in QI]:
            qn = prod[d.input[0]]
            a, b = qn.input[0], d.output[0]
            if keep_act is not None and a == keep_act:
                continue
            if b in outs:                                   # keep the public output name: let the float producer write it directly
                for n in g.node:
                    for k, o in enumerate(n.output):
                        if o == a:
                            n.output[k] = b
                    for k, i in enumerate(n.input):
                        if i == a and n is not qn:
                            n.input[k] = b
            else:
                for n in g.node:
                    for k, i in enumerate(n.input):
                        if i == b:
                            n.input[k] = a
            drop += [qn, d]
    for n in drop:
        g.node.remove(n)
    used = {i for n in g.node for i in n.input}
    for i in [i for i in g.initializer if i.name not in used]:
        g.initializer.remove(i)
    return m

def act_tensors():
    """Names of all activation tensors that the W8A8 model quantizes (inputs of its activation QuantizeLinear nodes)."""
    QI = {i.name for i in Q.graph.initializer}
    prod = {o: n for n in Q.graph.node for o in n.output}
    return [prod[d.input[0]].input[0] for d in Q.graph.node if d.op_type == "DequantizeLinear" and d.input[0] not in QI]

# The ranking compares outputs with FP32, which needs no labels; NR of the PC validation images are enough and
# keep the 300 or so model runs affordable. The stage table uses mAP on all 200 images.
X = pcval.VX[:NR]
def run(model):
    """Run a model on the NR ranking images; returns each output concatenated over the images."""
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = 4
    s = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    o = [s.run(None, {"images": X[i:i+1]}) for i in range(len(X))]
    return [np.concatenate([b[j] for b in o]) for j in range(len(o[0]))]
REF = run(F)
def err(model):
    """relative RMS deviation of the outputs from FP32, in percent: boxes (first outputs) and class scores (largest output)"""
    o = run(model)
    r = [float(np.sqrt(((a - b) ** 2).mean()) / (np.sqrt((b ** 2).mean()) + 1e-12) * 100) for a, b in zip(o, REF)]
    c = int(np.argmax([b.shape[1] if b.shape[1] > 4 else 0 for b in REF]))
    box = [v for k, v in enumerate(r) if k != c]
    return {"box": float(np.mean(box)), "cls": r[c]}
def mAP(model):
    """mAP50-95 of an in-memory model on the 200 PC validation images (saved to a temporary file for pcval)."""
    onnx.save(model, TMP)
    v = pcval.evaluate(TMP)
    Path(TMP).unlink()
    return v

out = {"fp32": fp_path, "w8a8": q_path, "n_rank": NR, "stages": {}, "weights": [], "activations": []}
chk = err(strip(keep_act=None))
assert chk["box"] < 0.01 and chk["cls"] < 0.01, chk  # everything removed must equal FP32
for name, m in [("FP32", F), ("W8A32", w8a32()), ("W32A8", strip(keep_act="all")), ("W8A8", Q)]:
    out["stages"][name] = {"mAP50-95": mAP(m), **err(m)}
    print(name, out["stages"][name], flush=True)
# Ranking, part 1: quantize the weights of one conv at a time (everything else FP32).
QI = {i.name for i in Q.graph.initializer}
for n in Q.graph.node:
    if n.op_type == "DequantizeLinear" and n.input[0] in QI and n.input[0].endswith(".weight_quantized"):
        base = n.input[0][:-len("_quantized")]
        out["weights"].append({"layer": base, **err(w8a32(base))})
print("weights done", len(out["weights"]), flush=True)
# Ranking, part 2: quantize one activation tensor at a time (weights FP32, all other activations FP32).
for t in act_tensors():
    out["activations"].append({"tensor": t, **err(strip(keep_act=t))})
print("activations done", len(out["activations"]), flush=True)
for k in ("weights", "activations"):
    out[k].sort(key=lambda d: -(d["box"] + d["cls"]))
json.dump(out, open(rep, "w"), indent=1)
for k in ("weights", "activations"):
    print("\nTop 10", k)
    for d in out[k][:10]:
        print(f'  {d.get("layer", d.get("tensor")):50s} box {d["box"]:6.2f} %  cls {d["cls"]:6.2f} %')
