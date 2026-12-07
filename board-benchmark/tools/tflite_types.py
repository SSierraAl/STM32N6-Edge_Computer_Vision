"""Counts the tensor data types of TFLite files: is the model really full integer? usage: tflite_types.py <a.tflite> [b.tflite ...]"""
import sys
from collections import Counter
try:
    from ai_edge_litert.interpreter import Interpreter
except Exception:
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter
for p in sys.argv[1:]:
    it = Interpreter(model_path=p)
    it.allocate_tensors()
    T = it.get_tensor_details()
    c = Counter(t["dtype"].__name__ for t in T)
    fl = [t["name"][:60] for t in T if t["dtype"].__name__.startswith("float")]
    io = [(d["name"][:30], d["dtype"].__name__) for d in it.get_input_details() + it.get_output_details()]
    pc = sum(1 for t in T if len(t["quantization_parameters"]["scales"]) > 1)
    print(p.split("/")[-1], dict(c), "| per-channel tensors:", pc, "| io:", io, "| float tensors:", fl[:5])
