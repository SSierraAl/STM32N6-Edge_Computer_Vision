"""Decode the six raw head outputs of a "cut head" model (board or PC) into the joint layout used by score.py.

A cut-head model ends after the last convolution of each head branch: for every scale one box tensor
(64 = 4 x 16 DFL bins) and one class tensor (nc logits), each with its own INT8 scale. This script does on the
host what the Cortex-M55 would do in deployment: DFL softmax and expectation, distance-to-box, sigmoid.

Input : npz with out0..out5 (any order; NCHW or NHWC; already dequantized to float by board_run.py / host_run).
Output: npz with out0 = (N, 4 + nc, A) float32, boxes as (cx, cy, w, h) normalized to 0..1 like the exported head,
        anchors ordered stride 8, 16, 32, row-major (Ultralytics order). score.py / fidelity scripts read it unchanged.
usage : decode_cut.py <raw.npz> <decoded.npz> <image size, e.g. 256>   (run_variant.sh calls it for models with six outputs)
"""
import sys, numpy as np

def to_nchw(a, S):
    """Bring one output to (N, C, H, W); H = W = S / stride for stride 8, 16, 32."""
    a = np.asarray(a, np.float32)
    if a.ndim == 3:                      # (N, C, H*W) or (N, H*W, C)
        n, x, y = a.shape
        hw = x if x in (S // 8) ** 2 or x in ((S // 16) ** 2, (S // 32) ** 2) else y
        if a.shape[1] == hw: a = a.transpose(0, 2, 1)
        side = int(round(hw ** 0.5)); return a.reshape(n, -1, side, side)
    grids = {S // 8, S // 16, S // 32}
    if a.shape[1] in grids and a.shape[2] in grids and a.shape[3] not in grids:   # NHWC
        a = a.transpose(0, 3, 1, 2)
    return a

def decode(outs, S):
    """Decode the six head outputs of image size S into (N, 4 + nc, A) float32: boxes (cx, cy, w, h) in 0..1, then the class scores."""
    outs = [to_nchw(o, S) for o in outs]
    # box tensors have 64 channels, class tensors nc; largest grid first, that is stride 8, 16, 32
    box = sorted([o for o in outs if o.shape[1] == 64], key=lambda o: -o.shape[2])
    cls = sorted([o for o in outs if o.shape[1] != 64], key=lambda o: -o.shape[2])
    assert len(box) == 3 and len(cls) == 3, [o.shape for o in outs]
    B, C = [], []
    for b, c in zip(box, cls):
        n, _, h, w = b.shape
        st = S // h
        z = b.reshape(n, 4, 16, h * w)
        # softmax over the 16 bins; the largest value is subtracted first, so exp never overflows
        z = np.exp(z - z.max(2, keepdims=True)); z /= z.sum(2, keepdims=True)
        dist = (z * np.arange(16, dtype=np.float32)[None, None, :, None]).sum(2)      # l, t, r, b in grid cells
        # anchor points are the cell centres, in grid cells
        sy, sx = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing="ij")
        ax, ay = sx.reshape(-1), sy.reshape(-1)
        x1, y1, x2, y2 = ax - dist[:, 0], ay - dist[:, 1], ax + dist[:, 2], ay + dist[:, 3]
        B.append(np.stack([(x1 + x2) / 2 * st, (y1 + y2) / 2 * st, (x2 - x1) * st, (y2 - y1) * st], 1))
        C.append(1 / (1 + np.exp(-c.reshape(n, c.shape[1], h * w))))
    y = np.concatenate([np.concatenate(B, 2), np.concatenate(C, 2)], 1).astype(np.float32)
    y[:, :4] /= float(S)
    return y

if __name__ == "__main__":
    z = np.load(sys.argv[1], allow_pickle=True); S = int(sys.argv[3])
    keys = sorted(k for k in z.files if k.startswith("out"))
    y = decode([z[k] for k in keys], S)
    extra = {"meta": z["meta"]} if "meta" in z.files else {}
    np.savez_compressed(sys.argv[2], out0=y, **extra)
    print("decoded", y.shape)
