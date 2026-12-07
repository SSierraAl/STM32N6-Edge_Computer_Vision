"""Ultralytics TFLite full-integer export. usage: build_tflite.py <pt> <size> <per-tensor|per-channel> <out.tflite>"""
import sys, shutil, yaml, onnx2tf
from pathlib import Path
from ultralytics import YOLO
import ultralytics
pt, S, qt, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
W = Path(__file__).resolve().parents[1]
names = yaml.safe_load((Path(ultralytics.__file__).parent/"cfg/datasets/coco128.yaml").read_text())["names"]
ds = W/"work/calibds"
(ds/"data.yaml").write_text(yaml.safe_dump({"path": str(ds), "train": "images/val", "val": "images/val", "names": names}))
orig = onnx2tf.convert
def patched(*a, **k):
    k["quant_type"] = qt
    return orig(*a, **k)
onnx2tf.convert = patched
tmp = W/f"work/tfl_{Path(pt).stem}_{S}_{qt}"
tmp.mkdir(exist_ok=True)
shutil.copy(pt, tmp/Path(pt).name)
YOLO(str(tmp/Path(pt).name)).export(format="tflite", imgsz=S, int8=True, data=str(ds/"data.yaml"), batch=1)
f = next((tmp/f"{Path(pt).stem}_saved_model").glob("*_full_integer_quant.tflite"))
shutil.copy(f, out)
print("ok", out)
