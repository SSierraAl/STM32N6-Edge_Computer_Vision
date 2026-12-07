"""Fine-tune the pretrained YOLOv8n with SiLU or ReLU6 under identical settings (SiLU against ReLU6).

Data: work/ftds (4500 COCO val2017 images 500-4999 for training, 200 for validation), prepared beforehand.
The training images overlap with the PC validation set, so these models are judged on the board test images only.
Both runs start from the official SiLU weights. Result: work/ft/<silu|relu6>/weights/last.pt.
usage: finetune_act.py <silu|relu6> <epochs> [threads=8]
"""
import sys, yaml, torch.nn as nn, ultralytics
from pathlib import Path
from ultralytics import YOLO
from ultralytics.nn.modules.conv import Conv
act, ep = sys.argv[1], int(sys.argv[2])
W = Path(__file__).resolve().parents[1]
ds = W/"work/ftds"
import torch
# The third argument limits CPU threads so a board measurement can run at the same time. In practice board runs
# still broke off with serial timeouts while training ran (2 and 3 Dec), so run them one after the other.
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 8)
# Conv layers built after this line use ReLU6. The Ultralytics trainer rebuilds the network from its yaml and then
# loads the pretrained SiLU weights, so both runs start from the same weights and differ only in the activation.
if act == "relu6":
    Conv.default_act = nn.ReLU6()
names = yaml.safe_load((Path(ultralytics.__file__).parent/"cfg/datasets/coco128.yaml").read_text())["names"]
(ds/"data.yaml").write_text(yaml.safe_dump({"path": str(ds), "train": "images/train", "val": "images/val", "names": names}))
m = YOLO(str(W.parent/"yolov8n.pt"))
# Identical settings for both activations: 256 px, batch 16, seed 42, CPU, no mixed precision.
m.train(data=str(ds/"data.yaml"), epochs=ep, imgsz=256, batch=16, device="cpu", workers=2, seed=42, project=str(W/"work/ft"), name=act, exist_ok=True, plots=False, amp=False, verbose=False)
