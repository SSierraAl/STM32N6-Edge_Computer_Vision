"""Sigmoid-aware lower bound for class logits. A tensor that only reaches a plain Sigmoid (through Reshape, Concat or Transpose) does not need
values below about -8: Sigmoid(-8) = 0.0003, below the score threshold of the detector. Cutting there makes the INT8 steps of the class logits finer.
Only meaningful for the decoupled head, where class logits are not mixed with box logits. usage: sig_clip.py <in_qdq.onnx> <out_qdq.onnx> [L=8]"""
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
def qof(dq_out):
    """Return the QuantizeLinear node whose DequantizeLinear produces dq_out, or None (for example for weights)."""
    d = prod.get(dq_out)
    if d is None or d.op_type != "DequantizeLinear" or d.input[0] not in prod:
        return None
    q = prod[d.input[0]]
    return q if q.op_type == "QuantizeLinear" else None
def users(q):
    """All nodes that read the dequantized value of q."""
    return [u for d in cons.get(q.output[0], []) if d.op_type == "DequantizeLinear" for u in cons.get(d.output[0], [])]
done, changed = set(), []
def clip(q, allowed):
    """clip the tensor behind q if every consumer is in `allowed`, then walk further up through shape-only ops"""
    if q.name in done or any(u.name not in allowed for u in users(q)):
        return
    done.add(q.name)
    s = float(nh.to_array(I[q.input[1]]))
    z = int(nh.to_array(I[q.input[2]]))
    lo, hi = (-128 - z) * s, (127 - z) * s
    if lo < -L:
        # New range [-L, hi] in 255 steps; the zero point maps -L to -128. Q and DQ read the same scale and
        # zero-point initializers, so changing them here changes both nodes.
        s2 = (hi + L) / 255
        z2 = int(round(-128 + L / s2))
        I[q.input[1]].CopyFrom(nh.from_array(np.array(s2, np.float32), q.input[1]))
        I[q.input[2]].CopyFrom(nh.from_array(np.array(z2, np.int8), q.input[2]))
        changed.append((q.input[0], lo, hi))
    # Reshape, Concat and Transpose only move values. Their inputs can be clipped too, if they feed nothing else.
    p = prod.get(q.input[0])
    if p is not None and p.op_type in ("Reshape", "Concat", "Transpose"):
        for i in p.input:
            q2 = qof(i)
            if q2 is not None:
                clip(q2, {p.name})
for sgm in [n for n in g.node if n.op_type == "Sigmoid"]:
    q = qof(sgm.input[0])
    if q is None or any(u.op_type == "Mul" for u in users(q)):
        continue  # Sigmoid followed by Mul on the same tensor is SiLU, handled by silu_clip.py
    clip(q, {sgm.name})
onnx.save(m, dst)
print("tensors changed", len(changed), "L", L)
for t, lo, hi in changed:
    print(f"  {t[:60]:60s} {lo:7.1f}..{hi:5.1f} -> {-L:.0f}..{hi:.1f}")
