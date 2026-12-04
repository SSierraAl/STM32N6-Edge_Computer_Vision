"""Run an ONNX model (FP32 or QDQ) on the PC as reference. usage: host_run.py <model.onnx> <out.npz> [n] [size]"""
import sys, numpy as np, onnxruntime as ort
from pathlib import Path
W = Path(__file__).resolve().parents[1]
n, S = int(sys.argv[3]) if len(sys.argv) > 3 else 200, sys.argv[4] if len(sys.argv) > 4 else "256"
import os; x = np.load(W/f"work/{os.environ.get('EVAL', 'eval')}_u8_{S}.npy")[:n].transpose(0, 3, 1, 2).astype(np.float32) / 255
s = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"]); name = s.get_inputs()[0].name
outs = [s.run(None, {name: x[i:i+1]}) for i in range(n)]
np.savez_compressed(sys.argv[2], **{f"out{j}": np.concatenate([o[j] for o in outs]) for j in range(len(outs[0]))})
