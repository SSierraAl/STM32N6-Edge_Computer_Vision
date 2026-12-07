"""Fine-tune pretrained YOLOv8n with a chosen activation under identical settings. usage: finetune_act.py <silu|relu6> <epochs>"""
import sys, yaml, torch.nn as nn, ultralytics
from pathlib import Path
from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv
act, ep = sys.argv[1], int(sys.argv[2])
W = Path(__file__).resolve().parents[1]
ds = W/"work/ftds"
import torch
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 8)  # third argument limits CPU threads so a board measurement can run at the same time
if act == "relu6":
    Conv.default_act = nn.ReLU6()
names = yaml.safe_load((Path(ultralytics.__file__).parent/"cfg/datasets/coco128.yaml").read_text())["names"]
(ds/"data.yaml").write_text(yaml.safe_dump({"path": str(ds), "train": "images/train", "val": "images/val", "names": names}))
m = YOLO(str(W.parent/"yolov8n.pt"))
m.train(data=str(ds/"data.yaml"), epochs=ep, imgsz=256, batch=16, device="cpu", workers=2, seed=42, project=str(W/"work/ft"), name=act, exist_ok=True, plots=False, amp=False, verbose=False)
