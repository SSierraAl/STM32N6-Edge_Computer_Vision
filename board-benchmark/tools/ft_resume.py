"""Continue an interrupted fine-tuning run from its last checkpoint with a limited number of CPU threads (keeps the board measurement stable).
usage: ft_resume.py <last.pt> [threads=3]"""
import sys, torch
from ultralytics import YOLO
import ultralytics.utils as U
t = int(sys.argv[2]) if len(sys.argv) > 2 else 3; torch.set_num_threads(t)
YOLO(sys.argv[1]).train(resume=True)
