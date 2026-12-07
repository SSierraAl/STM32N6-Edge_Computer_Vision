"""SiLU-aware lower bound. A conv output that only feeds SiLU (Sigmoid and Mul) does not need its negative range:
SiLU(x) is practically 0 below about -8. Cutting the lower bound there makes the INT8 steps of that tensor finer, at no cost on the board.
Rewrites scale and zero point of those tensors in a finished QDQ model. usage: silu_clip.py <in_qdq.onnx> <out_qdq.onnx> [L=8]"""
import sys, onnx, numpy as np
from onnx import numpy_helper as nh
src, dst = sys.argv[1:3]
L = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
m = onnx.load(src)
g = m.graph
I = {i.name: i for i in g.initializer}
prod = {o: n for n in g.node for o in n.output}
cons = {}
for n in g.node:
    for i in n.input:
        cons.setdefault(i, []).append(n)
changed = 0
for q in [n for n in g.node if n.op_type == "QuantizeLinear" and n.input[0] in prod and prod[n.input[0]].op_type == "Conv"]:
    dqs = [d for d in cons.get(q.output[0], []) if d.op_type == "DequantizeLinear"]
    users = [u for d in dqs for u in cons.get(d.output[0], [])]
    # SiLU is exported as x * Sigmoid(x): the conv output must feed exactly one Sigmoid and one Mul, nothing else.
    if not users or {u.op_type for u in users} != {"Sigmoid", "Mul"}:
        continue  # only pure SiLU inputs
    s = float(nh.to_array(I[q.input[1]]))
    z = int(nh.to_array(I[q.input[2]]))
    lo, hi = (-128 - z) * s, (127 - z) * s
    if lo >= -L:
        continue
    s2 = (hi + L) / 255  # new range [-L, hi] in 255 steps; the upper bound stays
    z2 = int(round(-128 + L / s2))  # zero point that maps -L to -128
    # Q and DQ must share the scale and zero-point initializers, so changing them keeps both nodes consistent.
    for node in [q] + dqs:
        assert node.input[1] == q.input[1] and node.input[2] == q.input[2]
    I[q.input[1]].CopyFrom(nh.from_array(np.array(s2, np.float32), q.input[1]))
    I[q.input[2]].CopyFrom(nh.from_array(np.array(z2, np.int8), q.input[2]))
    changed += 1
onnx.save(m, dst)
print("tensors changed", changed, "L", L, dst)
