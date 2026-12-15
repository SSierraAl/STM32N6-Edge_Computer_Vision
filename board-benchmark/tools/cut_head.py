"""Cut a YOLOv8 / YOLO11 QDQ model after the last convolution of each head branch ("cut head").

The cut model keeps exactly the quantization parameters of the source model. It returns six tensors, per scale one box
tensor (64 = 4 x 16 DFL bins) and one class tensor (logits), each dequantized from INT8 with its own scale. The DFL
Softmax, the box arithmetic, the Sigmoid and the concatenations of the head are no longer part of the network: on the
PC tools/decode_cut.py does them, on the Cortex-M55 cut_decode/yolo_cut_decode.c.
usage: cut_head.py <source_qdq.onnx> <cut_qdq.onnx>     (source: a split-output QDQ model from quant_qdq.py, any input size)
"""
import sys, onnx
from onnx import utils as ou

src, dst = sys.argv[1], sys.argv[2]
g = onnx.load(src).graph
cons = {}
for n in g.node:
    for i in n.input:
        cons.setdefault(i, []).append(n)
inits = {i.name: onnx.numpy_helper.to_array(i) for i in g.initializer}
head = max(int(n.name.split("/")[1].split(".")[1]) for n in g.node if n.name.startswith("/model."))   # index of the Detect layer

def dequantized(t):
    """the DequantizeLinear output that follows tensor t, and the QuantizeLinear node in between"""
    q = [n for n in cons.get(t, []) if n.op_type == "QuantizeLinear"][0]
    d = [n for n in cons.get(q.output[0], []) if n.op_type == "DequantizeLinear"][0]
    return d.output[0], q

outs = []
for br in ("cv2", "cv3"):                               # cv2: box branch, cv3: class branch
    for i in range(3):                                  # stride 8, 16, 32
        t, q = dequantized(f"/model.{head}/{br}.{i}/{br}.{i}.2/Conv_output_0")
        outs.append(t)
        print(f"cut output {br}.{i}: scale {float(inits[q.input[1]]):.6f}, zero point {int(inits[q.input[2]])}")
ou.extract_model(src, dst, [g.input[0].name], outs)
print("saved", dst)
