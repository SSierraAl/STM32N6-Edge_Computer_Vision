"""Give every Concat output the value range of its widest input (counter-test for the extra RAM with Percentile).

With MinMax the output range of a Concat is the union of its inputs, so it equals the range of one input and the compiler
writes that input straight into the output buffer. Percentile clips every tensor on its own; the output then matches none of
its inputs, each input is requantized into a buffer of its own, and at 320 px one of these buffers no longer fits into the
two NPU memory pools. This script copies scale and zero point of the widest input to the Concat output. The Concat nodes of
the detection head (model.22) are left alone. The accuracy of the result is not measured; tools/ram_320.py only compiles it.
usage: concat_align.py <in_qdq.onnx> <out_qdq.onnx>"""
import sys, onnx
from onnx import numpy_helper as nh

def align(src, dst):
    """Rewrite the Concat output ranges of the QDQ model src and save it as dst; returns the number of changed Concat nodes."""
    m = onnx.load(src); g = m.graph
    init = {i.name: i for i in g.initializer}
    prod = {o: n for n in g.node for o in n.output}
    done = 0
    for n in list(g.node):
        if n.op_type != "Concat" or "model.22" in n.name:
            continue
        ins = [prod.get(i) for i in n.input]
        if any(p is None or p.op_type != "DequantizeLinear" for p in ins):
            continue
        widest = max(ins, key=lambda p: float(nh.to_array(init[p.input[1]])))
        scale, zero = nh.to_array(init[widest.input[1]]), nh.to_array(init[widest.input[2]])
        for q in [c for c in g.node if c.op_type == "QuantizeLinear" and c.input[0] == n.output[0]]:
            # the Quantize node after the Concat and every Dequantize node that reads it share one range
            for u in [q] + [c for c in g.node if c.op_type == "DequantizeLinear" and c.input[0] == q.output[0]]:
                for idx, val in ((1, scale), (2, zero)):
                    new = nh.from_array(val, f"{u.input[idx]}_aligned{done}")
                    g.initializer.append(new); u.input[idx] = new.name
            done += 1
    onnx.save(m, dst)
    return done

if __name__ == "__main__":
    print("Concat nodes changed:", align(sys.argv[1], sys.argv[2]))
