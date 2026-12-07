"""Export a YOLO checkpoint (.pt) to FP32 ONNX with the quantization-friendly head, in two versions.

<out_prefix>_full.onnx   one output (1 x (4 + classes) x anchors), boxes normalized to 0..1
<out_prefix>_split.onnx  the same graph without its final Concat: box centre, box size and class scores leave
                         the model as three tensors, so each gets its own INT8 scale
decoupled                also keep the box and class branches apart inside the head (see fwd below)
usage: build_onnx.py <pt> <size> <out_prefix> [decoupled]
"""
import sys, torch, onnx
from ultralytics import YOLO
pt, S, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
m = YOLO(pt).model.float().eval().fuse()  # BatchNorm folded into the convs, as in the deployed model
for p in m.parameters():
    p.requires_grad = False
head = m.model[-1]
# Export mode with the TFLite variant of the head: boxes are divided by the image size and lie in 0..1.
# With pixel coordinates (0..256) boxes and class scores (0..1) would share one INT8 scale and the scores would be lost.
head.export = True
head.format = "tflite"
head.dynamic = False
if "decoupled" in sys.argv:
    # Same maths as the original head, but box logits and class logits are never joined into one tensor.
    # In INT8 each branch then gets its own value range instead of sharing one (class logits reach -45, box logits only about -10..20).
    from ultralytics.utils.tal import make_anchors
    def fwd(x, h=head):
        """Decoupled head: same maths as the Ultralytics Detect head in export mode, but box and class logits are never concatenated."""
        sh = x[0].shape
        box = torch.cat([h.cv2[i](x[i]).view(sh[0], h.reg_max * 4, -1) for i in range(h.nl)], 2)
        cls = torch.cat([h.cv3[i](x[i]).view(sh[0], h.nc, -1) for i in range(h.nl)], 2)
        h.anchors, h.strides = (t.transpose(0, 1) for t in make_anchors(x, h.stride, 0.5))
        norm = h.strides / (h.stride[0] * torch.tensor([sh[3], sh[2], sh[3], sh[2]]).reshape(1, 4, 1))
        return torch.cat((h.decode_bboxes(h.dfl(box) * norm, h.anchors.unsqueeze(0) * norm[:, :2]), cls.sigmoid()), 1)
    head.forward = fwd
x = torch.zeros(1, 3, S, S)
m(x)  # one forward pass builds anchors and strides for this input size before the export
torch.onnx.export(m, x, out+"_full.onnx", opset_version=17, input_names=["images"], output_names=["output0"], do_constant_folding=True)
import onnxslim
onnx.save(onnxslim.slim(onnx.load(out+"_full.onnx")), out+"_full.onnx")
# split variant: remove the final Concat and make each of its inputs a model output. In the exported graph it has
# three inputs: box centre (1x2xN), box size (1x2xN) and class scores (1x80xN), all in 0..1. Nothing else changes.
g = onnx.load(out+"_full.onnx").graph
last = [n for n in g.node if n.output[0] == "output0"][0]
assert last.op_type == "Concat", last.op_type
ins = list(last.input)
mm = onnx.load(out+"_full.onnx")
gg = mm.graph
gg.node.remove([n for n in gg.node if n.output[0] == "output0"][0])
del gg.output[:]
mm = onnx.shape_inference.infer_shapes(mm)
gg = mm.graph
for name in ins:
    vi = [v for v in gg.value_info if v.name == name][0]
    gg.output.append(vi)
onnx.checker.check_model(mm)
onnx.save(mm, out+"_split.onnx")
print("head idx", len(m.model)-1, "split outputs", ins, "last node", last.name)
