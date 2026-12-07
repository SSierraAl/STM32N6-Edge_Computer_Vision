"""Full-integer TFLite export with Ultralytics (the path the project used before this study).

Calibration images: work/calibds (the 300 COCO calibration images). Ultralytics 8.3.88 exports per-tensor weights;
per-channel is forced by patching onnx2tf (see below).
usage: build_tflite.py <pt> <size> <per-tensor|per-channel> <out.tflite>
"""
import sys, shutil, yaml, onnx2tf
from pathlib import Path
from ultralytics import YOLO
import ultralytics
pt, S, qt, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
W = Path(__file__).resolve().parents[1]
names = yaml.safe_load((Path(ultralytics.__file__).parent/"cfg/datasets/coco128.yaml").read_text())["names"]
ds = W/"work/calibds"  # images/val holds the 300 calibration images; Ultralytics needs a dataset file to calibrate
(ds/"data.yaml").write_text(yaml.safe_dump({"path": str(ds), "train": "images/val", "val": "images/val", "names": names}))
# Ultralytics 8.3.88 hard-codes quant_type="per-tensor" when it calls onnx2tf. The patch replaces it with the wanted type.
orig = onnx2tf.convert
def patched(*a, **k):
    """Call the original onnx2tf.convert with quant_type set to the value from the command line."""
    k["quant_type"] = qt
    return orig(*a, **k)
onnx2tf.convert = patched
# Ultralytics writes the export next to the .pt; a copy in its own folder keeps the exports apart.
tmp = W/f"work/tfl_{Path(pt).stem}_{S}_{qt}"
tmp.mkdir(exist_ok=True)
shutil.copy(pt, tmp/Path(pt).name)
YOLO(str(tmp/Path(pt).name)).export(format="tflite", imgsz=S, int8=True, data=str(ds/"data.yaml"), batch=1)
f = next((tmp/f"{Path(pt).stem}_saved_model").glob("*_full_integer_quant.tflite"))
shutil.copy(f, out)
print("ok", out)
