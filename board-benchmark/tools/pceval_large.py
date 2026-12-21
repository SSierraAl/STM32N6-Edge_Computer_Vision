"""Accuracy of the INT8 variants on many COCO images, computed on the PC, so that small mAP differences can be tested.

The board test uses 100 images. Paired 95 % intervals are then about +-1.6 mAP points wide, and most differences between
variants are not significant. The board computes like the PC (stedgeai validate --mode target gives cosine 0.994-0.9999,
and the board mAP recomputed from board.npz matches the PC path). Accuracy is therefore measured here with ONNX Runtime
(TFLite files with the TensorFlow Lite interpreter) on many more images. Time, flash and RAM still come from the board.

Image sets, as index in the sorted val2017 file list. Images 0-299 calibrate every variant.
  A  300-499 and 764-4999, 4436 images. Clean for every variant that starts from the official COCO weights and is only
     quantized (calibration, clipping bounds, head layout, BRECQ, Quark, TFLite, the Ultralytics stedgeai export,
     192/320 px, YOLO11n, FP32). Left out: 500-563 chose the TAAC ranges (taac.py), 564-763 chose the clipping
     bounds (the PC set of pcval.py).
  B  300-499, 200 images, the board test images (the board runs use the first 100). The only clean set for QAT (wopt.py
     trains on 1000-4999 and keeps the best step on 800-895) and for the SiLU/ReLU6 fine-tuned models (trained on 500-4999;
     the trainer used 300-499 only to print a validation score after each epoch, the models use last.pt after a fixed
     number of epochs). These variants are reported on B only.
Steps:
  run    letterbox like pcval.py, run each model, NMS and matching like score.py, and keep the detections of every image in
         work/large_eval/<variant>.npz (5 to 30 MB; the raw outputs of 4436 images would be about 2 GB). A variant whose file
         exists is skipped, so a stopped run continues where it stopped. The 256 px images are cached once as a uint8
         memmap (work/large_eval/u8_256.npy, 0.87 GB, only if at least 5 GB of disk stay free); 192 and 320 px are
         decoded on the fly.
  stats  mAP50-95, mAP50, P and R at confidence 0.25 on A, B and the 100 board images, paired bootstrap over the images
         for the comparisons listed in pairs() -> results/large_eval.json
  check  compares the letterbox with work/eval_u8_256.npy and work/pcval_u8.npy, the whole path with four values of
         results/pc_results.json, and the fast bootstrap mAP with Ultralytics' ap_per_class
usage: pceval_large.py run [variant ...] | stats [resamples=1000] | check | list
Data folder: STM32N6_BB_DATA (default: board-benchmark/ of this repository) with data/val2017, data/coco/labels/val2017 and
work/. THREADS (default 2) limits ONNX Runtime, TensorFlow Lite and PyTorch, so other jobs can run at the same time.
"""
import os, sys
THREADS = int(os.environ.get("THREADS", "2"))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS))  # must be set before numpy and torch are imported
sys.dont_write_bytecode = True
import json, time, hashlib, shutil
from pathlib import Path
import numpy as np, cv2, torch
sys.path.insert(0, str(Path(__file__).parent))
import score as SC
from ultralytics.utils import ops
from ultralytics.utils.metrics import box_iou, ap_per_class
torch.set_num_threads(THREADS)
cv2.setNumThreads(1)
BB = Path(__file__).resolve().parents[1]                                   # board-benchmark/ of this repository
DATA = Path(os.environ.get("STM32N6_BB_DATA", BB)).expanduser()            # data/ and work/, not in git
WORK, OUT = DATA/"work", DATA/"work/large_eval"
LAB = DATA/"data/coco/labels/val2017"
IMGS = sorted((DATA/"data/val2017").glob("*.jpg"))
SETS = {"A": list(range(300, 500)) + list(range(764, 5000)), "B": list(range(300, 500))}  # A starts with B, so B is its first 200 images
NBOARD = 100                                                               # the board runs use the first 100 images of B
P, D = "yolov8n_256_split", "yolov8n_256d_split"
# name (board name where the file was measured on the board), model file in work/, size, image set (A = A and B, B = B only),
# FP32 reference, group, description
VARIANTS = [
 ("fp32_v8n_256", f"{P}.onnx", 256, "A", None, "FP32 reference", "YOLOv8n FP32 (split outputs; the joint output gives the same detections)"),
 ("fp32_v8n_256d", f"{D}.onnx", 256, "A", None, "FP32 reference", "YOLOv8n FP32, decoupled head (same maths)"),
 ("fp32_v8n_192", "yolov8n_192_split.onnx", 192, "A", None, "FP32 reference", "YOLOv8n FP32, 192 px"),
 ("fp32_v8n_320", "yolov8n_320_split.onnx", 320, "A", None, "FP32 reference", "YOLOv8n FP32, 320 px"),
 ("fp32_y11n_256", "yolo11n_256_split.onnx", 256, "A", None, "FP32 reference", "YOLO11n FP32"),
 ("v8n_qdq_minmax", "yolov8n_256_full_MinMax_qdq.onnx", 256, "A", "fp32_v8n_256", "joint output", "QDQ, joint output, MinMax"),
 ("v8n_qdq_percentile", "yolov8n_256_full_Percentile_qdq.onnx", 256, "A", "fp32_v8n_256", "joint output", "QDQ, joint output, Percentile 99.999"),
 ("v8n_qdq_entropy", "yolov8n_256_full_Entropy_qdq.onnx", 256, "A", "fp32_v8n_256", "joint output", "QDQ, joint output, Entropy"),
 ("v8n_qdq_decodefloat", "yolov8n_256_full_MinMax_df_qdq.onnx", 256, "A", "fp32_v8n_256", "joint output", "QDQ, joint output, MinMax, box decoding in float"),
 ("v8n_qdq_headfloat", "yolov8n_256_full_MinMax_hf_qdq.onnx", 256, "A", "fp32_v8n_256", "joint output", "QDQ, joint output, MinMax, whole head in float"),
 ("v8n_ul_stedgeai", "yolov8n_256_ulstedgeai_qdq.onnx", 256, "A", "fp32_v8n_256", "joint output", "Ultralytics 8.4.225 export format=stedgeai"),
 ("v8n_tflite_pertensor", "yolov8n_256_tflite_per-tensor.tflite", 256, "A", "fp32_v8n_256", "joint output", "TFLite full integer, per-tensor weights"),
 ("v8n_tflite_perchannel", "yolov8n_256_tflite_per-channel.tflite", 256, "A", "fp32_v8n_256", "joint output", "TFLite full integer, per-channel weights"),
 ("v8n_qdq_split", f"{P}_MinMax_qdq.onnx", 256, "A", "fp32_v8n_256", "split outputs", "QDQ, split outputs, MinMax"),
 ("v8n_split_percentile", f"{P}_Percentile_qdq.onnx", 256, "A", "fp32_v8n_256", "split outputs", "Split, Percentile 99.999"),
 ("v8n_split_entropy", f"{P}_Entropy_qdq.onnx", 256, "A", "fp32_v8n_256", "split outputs", "Split, Entropy"),
 ("v8n_split_taac", f"{P}_taac_qdq.onnx", 256, "A", "fp32_v8n_256", "split outputs", "Split, own per-tensor range choice (TAAC v1)"),
 ("v8n_split_div96", f"{P}_div96_qdq.onnx", 256, "A", "fp32_v8n_256", "split outputs", "Split, MinMax, 96 selected calibration images"),
 ("v8n_split_minmax_silu6", f"{P}_MinMax_silu6_qdq.onnx", 256, "A", "fp32_v8n_256", "split outputs", "Split, MinMax + SiLU lower bound -6"),
 ("v8n_split_percentile_silu6", f"{P}_Percentile_silu6_qdq.onnx", 256, "A", "fp32_v8n_256", "split outputs", "Split, Percentile + SiLU lower bound -6"),
 ("v8n_split_brecq_w8a32", f"{P}_brecq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "BRECQ, only the weights in 8 bit"),
 ("v8n_split_brecq_minmax", f"{P}_brecq_MinMax_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "BRECQ + MinMax"),
 ("v8n_split_brecq_percentile", f"{P}_brecq_Percentile_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "BRECQ + Percentile"),
 ("v8n_split_brecq_percentile_silu6", f"{P}_brecq_Percentile_silu6_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "BRECQ + Percentile + SiLU bound"),
 ("v8n_split_quark_base", f"{P}_quark_base_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "AMD Quark MinMax (96 selected images); CLE gives the same file"),
 ("v8n_split_quark_bc", f"{P}_quark_bc_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "AMD Quark bias correction"),
 ("v8n_split_quark_adaround", f"{P}_quark_adaround_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "AMD Quark AdaRound"),
 ("v8n_split_quark_adaquant", f"{P}_quark_adaquant_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "AMD Quark AdaQuant"),
 ("v8n_split_quark_adaquant_silu6", f"{P}_quark_adaquant_silu6_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "AMD Quark AdaQuant + SiLU bound"),
 ("v8n_split_bc_own", f"{P}_bc_qdq.onnx", 256, "A", "fp32_v8n_256", "weight methods", "Own bias correction, layer by layer"),
 ("v8n_dsplit_minmax", f"{D}_MinMax_qdq.onnx", 256, "A", "fp32_v8n_256d", "decoupled head", "Decoupled head, MinMax"),
 ("v8n_dsplit_percentile", f"{D}_Percentile_qdq.onnx", 256, "A", "fp32_v8n_256d", "decoupled head", "Decoupled head, Percentile"),
 ("v8n_dsplit_percentile_silu6", f"{D}_Percentile_silu6_qdq.onnx", 256, "A", "fp32_v8n_256d", "decoupled head", "Decoupled head, Percentile + SiLU bound"),
 ("v8n_dsplit_percentile_silu6_sig10", f"{D}_Percentile_silu6_sig10_qdq.onnx", 256, "A", "fp32_v8n_256d", "decoupled head", "... + Sigmoid lower bound -10"),
 ("v8n_dsplit_percentile_silu6_sig8", f"{D}_Percentile_silu6_sig8_qdq.onnx", 256, "A", "fp32_v8n_256d", "decoupled head", "... + Sigmoid lower bound -8"),
 ("v8n_dsplit_percentile_silu6_sig6", f"{D}_Percentile_silu6_sig6_qdq.onnx", 256, "A", "fp32_v8n_256d", "decoupled head", "... + Sigmoid lower bound -6"),
 ("v8n_192_qdq_minmax", "yolov8n_192_full_MinMax_qdq.onnx", 192, "A", "fp32_v8n_192", "input size", "192 px, joint output, MinMax"),
 ("v8n_192_qdq_split", "yolov8n_192_split_MinMax_qdq.onnx", 192, "A", "fp32_v8n_192", "input size", "192 px, split outputs, MinMax"),
 ("v8n_320_qdq_minmax", "yolov8n_320_full_MinMax_qdq.onnx", 320, "A", "fp32_v8n_320", "input size", "320 px, joint output, MinMax"),
 ("v8n_320_qdq_split", "yolov8n_320_split_MinMax_qdq.onnx", 320, "A", "fp32_v8n_320", "input size", "320 px, split outputs, MinMax"),
 ("v8n_320_split_percentile_silu6", "yolov8n_320_split_Percentile_silu6_qdq.onnx", 320, "A", "fp32_v8n_320", "input size", "320 px, split outputs, Percentile + SiLU bound"),
 # cut head: the network ends after the last convolution of each head branch, the decoding runs in float (decode_cut.py)
 ("v8n_cut_split_percentile_silu6", "yolov8n_256_cut_split_Percentile_silu6_qdq.onnx", 256, "A", "fp32_v8n_256", "cut head", "Cut head, Percentile + SiLU bound, decoding in float"),
 ("v8n_320_cut_split_minmax", "yolov8n_320_cut_split_MinMax_qdq.onnx", 320, "A", "fp32_v8n_320", "cut head", "320 px, cut head, MinMax, decoding in float"),
 ("v8n_320_cut_split_percentile_silu6", "yolov8n_320_cut_split_Percentile_silu6_qdq.onnx", 320, "A", "fp32_v8n_320", "cut head", "320 px, cut head, Percentile + SiLU bound, decoding in float"),
 ("y11n_qdq_minmax", "yolo11n_256_full_MinMax_qdq.onnx", 256, "A", "fp32_y11n_256", "YOLO11n", "YOLO11n, joint output, MinMax"),
 ("y11n_qdq_split", "yolo11n_256_split_MinMax_qdq.onnx", 256, "A", "fp32_y11n_256", "YOLO11n", "YOLO11n, split outputs, MinMax"),
 ("y11n_qdq_decodefloat", "yolo11n_256_full_MinMax_df_qdq.onnx", 256, "A", "fp32_y11n_256", "YOLO11n", "YOLO11n, joint output, MinMax, box decoding in float"),
 ("y11n_tflite_pertensor", "yolo11n_256_tflite_per-tensor.tflite", 256, "A", "fp32_y11n_256", "YOLO11n", "YOLO11n, TFLite, per-tensor weights"),
 ("y11n_tflite_perchannel", "yolo11n_256_tflite_per-channel.tflite", 256, "A", "fp32_y11n_256", "YOLO11n", "YOLO11n, TFLite, per-channel weights"),
 ("v8n_split_qatall_minmax", f"{P}_qatall_MinMax_qdq.onnx", 256, "B", "fp32_v8n_256", "QAT", "QAT all layers + MinMax"),
 ("v8n_split_qatall_percentile", f"{P}_qatall_Percentile_qdq.onnx", 256, "B", "fp32_v8n_256", "QAT", "QAT all layers + Percentile"),
 ("v8n_split_qatall_percentile_silu6", f"{P}_qatall_Percentile_silu6_qdq.onnx", 256, "B", "fp32_v8n_256", "QAT", "QAT all layers + Percentile + SiLU bound"),
 ("v8n_split_qattop16_minmax", f"{P}_qattop16_MinMax_qdq.onnx", 256, "B", "fp32_v8n_256", "QAT", "QAT 16 sensitive layers + MinMax"),
 ("v8n_split_qattop16_percentile", f"{P}_qattop16_Percentile_qdq.onnx", 256, "B", "fp32_v8n_256", "QAT", "QAT 16 sensitive layers + Percentile"),
 ("v8n_split_qattop16_percentile_silu6", f"{P}_qattop16_Percentile_silu6_qdq.onnx", 256, "B", "fp32_v8n_256", "QAT", "QAT 16 sensitive layers + Percentile + SiLU bound"),
 ("ft_silu_fp32", "ft_silu_256_split.onnx", 256, "B", None, "fine-tuned", "Fine-tuned with SiLU, FP32"),
 ("ft_relu6_fp32", "ft_relu6_256_split.onnx", 256, "B", None, "fine-tuned", "Fine-tuned with ReLU6, FP32"),
 ("ft_silu_split_minmax", "ft_silu_256_split_MinMax_qdq.onnx", 256, "B", "ft_silu_fp32", "fine-tuned", "SiLU, split, MinMax"),
 ("ft_silu_split_percentile", "ft_silu_256_split_Percentile_qdq.onnx", 256, "B", "ft_silu_fp32", "fine-tuned", "SiLU, split, Percentile"),
 ("ft_silu_split_minmax_silu6", "ft_silu_256_split_MinMax_silu6_qdq.onnx", 256, "B", "ft_silu_fp32", "fine-tuned", "SiLU, split, MinMax + SiLU bound"),
 ("ft_silu_split_percentile_silu6", "ft_silu_256_split_Percentile_silu6_qdq.onnx", 256, "B", "ft_silu_fp32", "fine-tuned", "SiLU, split, Percentile + SiLU bound"),
 ("ft_relu6_split_minmax", "ft_relu6_256_split_MinMax_qdq.onnx", 256, "B", "ft_relu6_fp32", "fine-tuned", "ReLU6, split, MinMax"),
 ("ft_relu6_split_percentile", "ft_relu6_256_split_Percentile_qdq.onnx", 256, "B", "ft_relu6_fp32", "fine-tuned", "ReLU6, split, Percentile"),
]
VAR = {v[0]: v for v in VARIANTS}
# Board variants that ran a model file listed above (only compiler options differ), and other names of the same file
ALIASES = {"v8n_split_minmax": "v8n_qdq_split", "v8n_qdq_split_expsoftmax": "v8n_qdq_split", "v8n_qdq_minmax_expsoftmax": "v8n_qdq_minmax",
           "v8n_qdq_minmax_floatout": "v8n_qdq_minmax", "deploy_v8n_split_percentile_silu6": "v8n_split_percentile_silu6",
           "v8n_split_quark_cle": "v8n_split_quark_base"}
NOT_HERE = {"ip102_*": "insect models, other classes and their own test split (results/ip102_pc.json)",
            "v8n_qdq_split_w8a16box": "16-bit box tensors; the compiler (ST Edge AI 4.0.1) returns wrong boxes on the board, no INT8 question"}

def pairs():
    """Comparisons (set, a, b, question); a - b is reported. Specific questions first, then the systematic ones."""
    C = [("A", a, b, q) for a, b, q in [
        ("v8n_qdq_split", "v8n_qdq_minmax", "split outputs vs joint output, both MinMax"),
        ("v8n_split_percentile", "v8n_qdq_split", "Percentile vs MinMax (split)"),
        ("v8n_split_entropy", "v8n_qdq_split", "Entropy vs MinMax (split)"),
        ("v8n_split_entropy", "v8n_split_percentile", "Entropy vs Percentile (split)"),
        ("v8n_qdq_percentile", "v8n_qdq_minmax", "Percentile vs MinMax (joint)"),
        ("v8n_qdq_entropy", "v8n_qdq_minmax", "Entropy vs MinMax (joint)"),
        ("v8n_split_minmax_silu6", "v8n_qdq_split", "SiLU lower bound -6 on MinMax"),
        ("v8n_split_percentile_silu6", "v8n_split_percentile", "SiLU lower bound -6 on Percentile"),
        ("v8n_split_taac", "v8n_qdq_split", "TAAC vs MinMax"),
        ("v8n_split_taac", "v8n_split_percentile", "TAAC vs Percentile"),
        ("v8n_split_div96", "v8n_qdq_split", "96 selected calibration images vs all 300 (MinMax)"),
        ("v8n_dsplit_minmax", "v8n_qdq_split", "decoupled vs split head (MinMax)"),
        ("v8n_dsplit_percentile", "v8n_split_percentile", "decoupled vs split head (Percentile)"),
        ("v8n_dsplit_percentile_silu6", "v8n_split_percentile_silu6", "decoupled vs split head (Percentile + SiLU bound)"),
        ("v8n_dsplit_percentile_silu6_sig10", "v8n_dsplit_percentile_silu6", "Sigmoid lower bound -10"),
        ("v8n_dsplit_percentile_silu6_sig8", "v8n_dsplit_percentile_silu6", "Sigmoid lower bound -8"),
        ("v8n_dsplit_percentile_silu6_sig6", "v8n_dsplit_percentile_silu6", "Sigmoid lower bound -6"),
        ("v8n_dsplit_percentile_silu6_sig6", "v8n_dsplit_percentile_silu6_sig8", "Sigmoid bound -6 vs -8"),
        ("v8n_dsplit_percentile_silu6_sig8", "v8n_split_percentile", "decoupled + both bounds vs split Percentile"),
        ("v8n_dsplit_percentile_silu6_sig6", "v8n_split_percentile_silu6", "decoupled + both bounds vs split Percentile + SiLU bound"),
        ("v8n_cut_split_percentile_silu6", "v8n_split_percentile_silu6", "cut head vs whole head in INT8 (Percentile + SiLU bound)"),
        ("v8n_cut_split_percentile_silu6", "v8n_dsplit_percentile_silu6_sig8", "cut head vs decoupled head with both bounds"),
        ("v8n_320_cut_split_minmax", "v8n_320_qdq_split", "320 px: cut head vs whole head in INT8 (MinMax)"),
        ("v8n_320_cut_split_percentile_silu6", "v8n_320_split_percentile_silu6", "320 px: cut head vs whole head in INT8 (Percentile + SiLU bound)"),
        ("v8n_320_cut_split_percentile_silu6", "v8n_320_cut_split_minmax", "320 px, cut head: Percentile + SiLU bound vs MinMax"),
        ("v8n_320_split_percentile_silu6", "v8n_320_qdq_split", "320 px, whole head: Percentile + SiLU bound vs MinMax"),
        ("v8n_320_cut_split_percentile_silu6", "v8n_cut_split_percentile_silu6", "320 vs 256 px (cut head, Percentile + SiLU bound)"),
        ("v8n_qdq_decodefloat", "v8n_qdq_minmax", "box decoding in float vs all INT8 (joint, MinMax)"),
        ("v8n_qdq_headfloat", "v8n_qdq_minmax", "whole head in float vs all INT8 (joint, MinMax)"),
        ("v8n_ul_stedgeai", "v8n_qdq_minmax", "Ultralytics stedgeai export vs own joint MinMax"),
        ("v8n_ul_stedgeai", "v8n_qdq_percentile", "Ultralytics stedgeai export vs own joint Percentile"),
        ("v8n_split_brecq_minmax", "v8n_qdq_split", "BRECQ weights (MinMax)"),
        ("v8n_split_brecq_percentile", "v8n_split_percentile", "BRECQ weights (Percentile)"),
        ("v8n_split_brecq_percentile_silu6", "v8n_split_percentile_silu6", "BRECQ weights (Percentile + SiLU bound)"),
        ("v8n_split_quark_base", "v8n_split_div96", "Quark MinMax vs own MinMax, same 96 images"),
        ("v8n_split_quark_bc", "v8n_split_quark_base", "Quark bias correction"),
        ("v8n_split_quark_adaround", "v8n_split_quark_base", "Quark AdaRound"),
        ("v8n_split_quark_adaquant", "v8n_split_quark_base", "Quark AdaQuant"),
        ("v8n_split_quark_adaquant_silu6", "v8n_split_quark_adaquant", "SiLU bound on Quark AdaQuant"),
        ("v8n_split_bc_own", "v8n_qdq_split", "own bias correction"),
        ("v8n_tflite_perchannel", "v8n_tflite_pertensor", "per-channel vs per-tensor weights (TFLite, YOLOv8n)"),
        ("y11n_tflite_perchannel", "y11n_tflite_pertensor", "per-channel vs per-tensor weights (TFLite, YOLO11n)"),
        ("v8n_qdq_minmax", "v8n_tflite_perchannel", "ONNX QDQ vs TFLite, both per-channel, joint output (YOLOv8n)"),
        ("v8n_qdq_minmax", "v8n_tflite_pertensor", "ONNX QDQ (per-channel) vs TFLite per-tensor (YOLOv8n)"),
        ("y11n_qdq_minmax", "y11n_tflite_perchannel", "ONNX QDQ vs TFLite, both per-channel, joint output (YOLO11n)"),
        ("y11n_qdq_minmax", "y11n_tflite_pertensor", "ONNX QDQ (per-channel) vs TFLite per-tensor (YOLO11n)"),
        ("v8n_qdq_split", "v8n_tflite_pertensor", "split QDQ vs TFLite per-tensor"),
        ("v8n_split_taac", "v8n_tflite_pertensor", "TAAC vs TFLite per-tensor"),
        ("v8n_dsplit_percentile_silu6_sig8", "v8n_tflite_pertensor", "decoupled + both bounds vs TFLite per-tensor"),
        ("fp32_v8n_192", "fp32_v8n_256", "192 vs 256 px (FP32)"),
        ("fp32_v8n_320", "fp32_v8n_256", "320 vs 256 px (FP32)"),
        ("v8n_192_qdq_minmax", "v8n_qdq_minmax", "192 vs 256 px (joint MinMax)"),
        ("v8n_320_qdq_minmax", "v8n_qdq_minmax", "320 vs 256 px (joint MinMax)"),
        ("v8n_192_qdq_split", "v8n_qdq_split", "192 vs 256 px (split MinMax)"),
        ("v8n_320_qdq_split", "v8n_qdq_split", "320 vs 256 px (split MinMax)"),
        ("v8n_192_qdq_split", "v8n_192_qdq_minmax", "split vs joint output at 192 px"),
        ("v8n_320_qdq_split", "v8n_320_qdq_minmax", "split vs joint output at 320 px"),
        ("fp32_y11n_256", "fp32_v8n_256", "YOLO11n vs YOLOv8n (FP32)"),
        ("y11n_qdq_minmax", "v8n_qdq_minmax", "YOLO11n vs YOLOv8n (joint MinMax)"),
        ("y11n_qdq_split", "v8n_qdq_split", "YOLO11n vs YOLOv8n (split MinMax)"),
        ("y11n_qdq_decodefloat", "v8n_qdq_decodefloat", "YOLO11n vs YOLOv8n (box decoding in float)"),
        ("y11n_tflite_pertensor", "v8n_tflite_pertensor", "YOLO11n vs YOLOv8n (TFLite per-tensor)"),
        ("y11n_tflite_perchannel", "v8n_tflite_perchannel", "YOLO11n vs YOLOv8n (TFLite per-channel)"),
        ("y11n_qdq_split", "y11n_qdq_minmax", "split vs joint output (YOLO11n)"),
        ("y11n_qdq_decodefloat", "y11n_qdq_minmax", "box decoding in float vs all INT8 (YOLO11n)"),
        ("fp32_v8n_256d", "fp32_v8n_256", "decoupled head in FP32 (same maths, check)")]]
    C += [("B", a, b, q) for a, b, q in [
        ("v8n_split_qatall_minmax", "v8n_qdq_split", "QAT all layers vs PTQ (MinMax)"),
        ("v8n_split_qatall_percentile", "v8n_split_percentile", "QAT all layers vs PTQ (Percentile)"),
        ("v8n_split_qatall_percentile_silu6", "v8n_split_percentile_silu6", "QAT all layers vs PTQ (Percentile + SiLU bound)"),
        ("v8n_split_qattop16_minmax", "v8n_qdq_split", "QAT 16 layers vs PTQ (MinMax)"),
        ("v8n_split_qattop16_percentile", "v8n_split_percentile", "QAT 16 layers vs PTQ (Percentile)"),
        ("v8n_split_qattop16_percentile_silu6", "v8n_split_percentile_silu6", "QAT 16 layers vs PTQ (Percentile + SiLU bound)"),
        ("v8n_split_qattop16_minmax", "v8n_split_qatall_minmax", "QAT 16 layers vs all layers (MinMax)"),
        ("v8n_split_qattop16_percentile", "v8n_split_qatall_percentile", "QAT 16 layers vs all layers (Percentile)"),
        ("v8n_split_qattop16_percentile_silu6", "v8n_split_qatall_percentile_silu6", "QAT 16 layers vs all layers (Percentile + SiLU bound)"),
        ("v8n_split_qattop16_percentile_silu6", "v8n_split_brecq_percentile_silu6", "QAT 16 layers vs BRECQ (Percentile + SiLU bound)"),
        ("ft_silu_fp32", "fp32_v8n_256", "fine-tuned SiLU vs official weights (FP32)"),
        ("ft_relu6_fp32", "ft_silu_fp32", "ReLU6 vs SiLU (FP32)"),
        ("ft_relu6_split_minmax", "ft_silu_split_minmax", "ReLU6 vs SiLU (MinMax)"),
        ("ft_relu6_split_percentile", "ft_silu_split_percentile", "ReLU6 vs SiLU (Percentile)"),
        ("ft_relu6_split_percentile", "ft_silu_split_percentile_silu6", "ReLU6 Percentile vs SiLU Percentile + SiLU bound"),
        ("ft_relu6_split_minmax", "ft_silu_split_minmax_silu6", "ReLU6 MinMax vs SiLU MinMax + SiLU bound"),
        ("ft_silu_split_minmax_silu6", "ft_silu_split_minmax", "SiLU bound on the fine-tuned SiLU model (MinMax)"),
        ("ft_silu_split_percentile_silu6", "ft_silu_split_percentile", "SiLU bound on the fine-tuned SiLU model (Percentile)"),
        ("ft_silu_split_percentile", "v8n_split_percentile", "fine-tuned SiLU vs official weights (Percentile)")]]
    for v in VARIANTS:                                   # quantization loss of every variant against its FP32 model
        if v[4]:
            C.append((v[3], v[0], v[4], "variant - its FP32 model"))
    for v in VARIANTS:                                   # every 256 px YOLOv8n variant against both MinMax baselines
        if v[5] in ("joint output", "split outputs", "weight methods", "decoupled head"):
            C += [("A", v[0], b, f"against {k} MinMax") for b, k in (("v8n_qdq_minmax", "joint"), ("v8n_qdq_split", "split")) if v[0] != b]
    seen, out = set(), []
    for s, a, b, q in C:                                 # each pair once, in either direction
        if (s, a, b) not in seen and (s, b, a) not in seen:
            seen.add((s, a, b))
            out.append((s, a, b, q))
    return out

# ---------------------------------------------------------------- images, labels, models
def letterbox(p, S):
    """Read an image as RGB and letterbox it to S x S (pad 114) with its labels in pixels, exactly as pcval.py does."""
    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    h, w = im.shape[:2]
    r = min(S/h, S/w)
    nw, nh = round(w*r), round(h*r)
    out = np.full((S, S, 3), 114, np.uint8)
    dw, dh = (S-nw)//2, (S-nh)//2
    out[dh:dh+nh, dw:dw+nw] = cv2.resize(im, (nw, nh))
    rows = []
    f = LAB/(p.stem+".txt")
    if f.exists():
        for line in f.read_text().splitlines():
            v = np.array(line.split(), np.float32)
            if len(v) < 5:
                continue
            if len(v) == 5:
                x1, y1, x2, y2 = v[1]-v[3]/2, v[2]-v[4]/2, v[1]+v[3]/2, v[2]+v[4]/2
            else:  # polygon label (segment): use its bounding box
                q = v[1:].reshape(-1, 2)
                x1, y1, x2, y2 = q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()
            rows.append([v[0], x1*w*r+dw, y1*h*r+dh, x2*w*r+dw, y2*h*r+dh])
    return out, np.array(rows, np.float32).reshape(-1, 5)

def objarr(items):
    """1-D object array of per-image arrays (np.array would stack arrays of equal shape)."""
    a = np.empty(len(items), object)
    for i, x in enumerate(items):
        a[i] = x
    return a

def labels(S):
    """Labels of set A for input size S: one [class, x1, y1, x2, y2] array per image, kept in work/large_eval/gt_<S>.npy.

    For 256 px the same pass also writes the letterboxed images as a uint8 memmap (u8_256.npy, 0.87 GB), but only if at
    least 5 GB of disk stay free; otherwise every size is decoded on the fly. The labels are saved last, so their file
    marks a complete image cache.
    """
    g, u = OUT/f"gt_{S}.npy", OUT/"u8_256.npy"
    if not g.exists():
        OUT.mkdir(parents=True, exist_ok=True)
        n, X, G = len(SETS["A"]), None, []
        if S == 256:
            u.unlink(missing_ok=True)                    # left over from a stopped pass
            if shutil.disk_usage(OUT).free > 5e9 + n * S * S * 3:
                X = np.lib.format.open_memmap(u, mode="w+", dtype=np.uint8, shape=(n, S, S, 3))
        for k, i in enumerate(SETS["A"]):
            im, gt = letterbox(IMGS[i], S)
            G.append(gt)
            if X is not None:
                X[k] = im
        if X is not None:
            X.flush()
            del X
        np.save(g, objarr(G), allow_pickle=True)
    return list(np.load(g, allow_pickle=True))

def images(S, n):
    """The first n images of set A at S px, one at a time: from the 256 px memmap if it exists, otherwise decoded."""
    if S == 256 and (OUT/"u8_256.npy").exists() and (OUT/"gt_256.npy").exists():
        X = np.load(OUT/"u8_256.npy", mmap_mode="r")
        for k in range(n):
            yield np.asarray(X[k])
    else:
        for i in SETS["A"][:n]:
            yield letterbox(IMGS[i], S)[0]

def runner(path):
    """Function: uint8 image (S, S, 3) -> list of output arrays. ONNX Runtime for .onnx, the TFLite interpreter for .tflite."""
    if path.suffix == ".tflite":
        try:
            from ai_edge_litert.interpreter import Interpreter
        except Exception:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        it = Interpreter(model_path=str(path), num_threads=THREADS)
        it.allocate_tensors()
        inp, outs = it.get_input_details()[0], it.get_output_details()
        def run(u8):
            """Feed one NHWC image (0..1, or quantized if the model takes integers) and return the dequantized outputs."""
            x = u8[None].astype(np.float32) / 255
            if inp["dtype"] != np.float32:
                s, z = inp["quantization"]
                ii = np.iinfo(inp["dtype"])
                x = np.clip(np.round(x / s + z), ii.min, ii.max).astype(inp["dtype"])
            it.set_tensor(inp["index"], x)
            it.invoke()
            res = []
            for o in outs:
                y = it.get_tensor(o["index"])
                if y.dtype != np.float32:
                    s, z = o["quantization"]
                    y = (y.astype(np.float32) - z) * s
                res.append(y)
            return res
        return run, "TensorFlow Lite " + (getattr(sys.modules.get("tensorflow"), "__version__", "") or "ai_edge_litert")
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.intra_op_num_threads = THREADS
    so.inter_op_num_threads = 1
    so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # idle threads sleep instead of spinning
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    name = s.get_inputs()[0].name
    f = lambda u8: s.run(None, {name: u8[None].transpose(0, 3, 1, 2).astype(np.float32) / 255})
    if len(s.get_outputs()) == 6:
        # cut-head model: DFL, box rule and Sigmoid in float32 like on the board path (run_variant.sh -> decode_cut.py);
        # the result has the joint layout of the exported head, so assemble/NMS/matching stay the same
        import decode_cut as DC
        S = s.get_inputs()[0].shape[2]
        return (lambda u8: [DC.decode(f(u8), S)]), "ONNX Runtime " + ort.__version__
    return f, "ONNX Runtime " + ort.__version__

IOUV = torch.linspace(0.5, 0.95, 10)
def match(p, g):
    """True-positive table (detections x 10 IoU thresholds) of one image, the greedy matching of score.py."""
    g = torch.from_numpy(np.asarray(g, np.float32)).reshape(-1, 5)
    c = torch.zeros(len(p), 10, dtype=torch.bool)
    if len(p) and len(g):
        iou = box_iou(g[:, 1:], p[:, :4]) * (g[:, 0:1] == p[:, 5])
        for i, t in enumerate(IOUV):
            m = torch.nonzero(iou >= t)
            if len(m):
                v = iou[m[:, 0], m[:, 1]]
                m = m[v.argsort(descending=True)].numpy()
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
                c[m[:, 1], i] = True
    return c.numpy()

def detect(f, S, X, G, chunk=32):
    """Run f on the images X, decode and NMS like score.py, match with the labels G. Returns the per-image detections."""
    N, BOX, CF, CL, TP, buf = [], [], [], [], [], []
    def flush():
        """Assemble the outputs of the buffered images and keep their detections after NMS."""
        d = {f"out{j}": np.concatenate([o[j] for o in buf]) for j in range(len(buf[0]))}
        y = SC.assemble(type("Z", (), {"files": list(d), "__getitem__": lambda self, k: d[k]})(), S)
        for i in range(len(y)):
            # one image per call: the NMS time limit (2 s + 0.05 s per image) can then never cut a batch short
            p = ops.non_max_suppression(torch.from_numpy(y[i:i+1]), conf_thres=0.001, iou_thres=0.7, max_det=300)[0]
            TP.append(match(p, G[len(N)]))
            N.append(len(p))
            BOX.append(p[:, :4].numpy())
            CF.append(p[:, 4].numpy())
            CL.append(p[:, 5].numpy().astype(np.uint8))
        buf.clear()
    for x in X:
        buf.append(f(x))
        if len(buf) == chunk:
            flush()
    if buf:
        flush()
    return dict(n=np.array(N, np.int32), box=np.concatenate(BOX), conf=np.concatenate(CF), cls=np.concatenate(CL),
                tp=np.packbits(np.concatenate(TP), axis=1))

def run(names):
    """Evaluate the listed variants (all if empty) one after the other; existing results are kept."""
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names or [v[0] for v in VARIANTS]:
        name, f, S, st = VAR[ALIASES.get(name, name)][:4]
        out, path = OUT/f"{name}.npz", WORK/f
        if out.exists():
            print("skip", name, "(done)", flush=True)
            continue
        if not path.exists():
            print("skip", name, "(model file missing)", flush=True)
            continue
        n = len(SETS[st])
        G = labels(S)[:n]
        fn, rt = runner(path)
        t0 = time.time()
        r = detect(fn, S, images(S, n), G)
        meta = {"file": f, "md5": hashlib.md5(path.read_bytes()).hexdigest(), "size": S, "set": st, "n_images": n,
                "seconds": round(time.time() - t0, 1), "runtime": rt, "threads": THREADS}
        tmp = OUT/f"{name}.tmp.npz"
        np.savez_compressed(tmp, idx=np.array(SETS[st][:n], np.int16), meta=json.dumps(meta), **r)
        os.replace(tmp, out)                             # the result appears only when it is complete
        print(f"{name:36s} {meta['seconds']:7.1f} s  {len(r['conf'])} detections  {out.stat().st_size/1e6:.1f} MB", flush=True)

# ---------------------------------------------------------------- metrics and bootstrap
def load(name):
    """Detections of one variant as flat arrays: image position, confidence, class, true-positive table."""
    z = np.load(OUT/f"{name}.npz")
    return dict(img=np.repeat(np.arange(len(z["n"])), z["n"]), conf=z["conf"], cls=z["cls"].astype(np.float32),
                tp=np.unpackbits(z["tp"], axis=1, count=10).astype(bool), meta=json.loads(str(z["meta"])))

def point(d, G, m):
    """Metrics on the first m images, computed like score.py (Ultralytics ap_per_class)."""
    k = d["img"] < m
    tc = np.concatenate([g[:, 0] for g in G[:m]])
    r = ap_per_class(d["tp"][k], d["conf"][k], d["cls"][k], tc)
    hi = k & (d["conf"] >= 0.25)
    TP = int(d["tp"][hi, 0].sum())
    return {"mAP50-95": float(r[5].mean()), "mAP50": float(r[5][:, 0].mean()), "P@0.25": TP / max(int(hi.sum()), 1),
            "R@0.25": TP / max(len(tc), 1), "P_maxF1": float(r[2].mean()), "R_maxF1": float(r[3].mean())}

X101 = np.linspace(0, 1, 101)
class Boot:
    """mAP50-95 and mAP50 of one variant on the first n images for any image weights (weight k = image drawn k times).

    The result is the value of Ultralytics' ap_per_class on the resample with the detections of every drawn image repeated,
    in its order of equal confidences, but the work grows with the true positives instead of all detections: on the
    101-point interpolated precision envelope only the points just before and after each true positive and the last point
    matter (repeated true positives share one envelope value; false positives between two true positives only lower the
    precision at one recall). check tests this against ap_per_class.
    """
    def __init__(s, d, G, n, nc=80):
        """d: detections of one variant (arrays img, tp, conf, cls), G: labels per image, n: number of images, nc: classes.

        Everything that does not depend on the image weights is done here once: the sort of the detections and the
        positions of the true positives. A resample then only needs sums over these arrays.
        """
        k = d["img"] < n
        img, tp, conf, cls = d["img"][k], d["tp"][k], d["conf"][k], d["cls"][k].astype(int)
        s.hi = np.zeros((n, 2))                            # per image: true and all detections at confidence >= 0.25
        h = conf >= 0.25
        np.add.at(s.hi, img[h], np.stack([tp[h, 0], np.ones(h.sum())], 1))
        s.G = np.zeros((n, nc), np.int64)                  # labels per image and class (nc classes, 80 for COCO)
        for i, g in enumerate(G[:n]):
            np.add.at(s.G[i], g[:, 0].astype(int), 1)
        o = np.argsort(-conf)                              # the sort of ap_per_class, so equal confidences keep its order
        o = o[np.argsort(cls[o], kind="stable")]           # grouped by class
        s.img, tp = img[o], tp[o]
        s.b = np.searchsorted(cls[o], np.arange(nc + 1))   # detections of class c: b[c]:b[c+1]
        # One segment per (class, IoU threshold) with the positions of its true positives. Each segment gets the points
        # start (0, 1), three per true positive (just before it, after its first copy, after its last copy), the last
        # detection, end (1, 0): the arrays that compute_ap of Ultralytics builds, without the points that do not matter.
        P = np.concatenate([s.b[c] + np.flatnonzero(tp[s.b[c]:s.b[c+1], j]) for c in range(nc) for j in range(10)])
        s.L = np.array([tp[s.b[c]:s.b[c+1], j].sum() for c in range(nc) for j in range(10)])
        s.segc = np.repeat(np.arange(nc), 10)              # class of each segment
        s.start = np.concatenate(([0], np.cumsum(s.L)))[:-1]
        tseg = np.repeat(np.arange(nc * 10), s.L)          # segment of each true positive
        s.P, s.Pimg, s.Pcls0, s.Pseg0 = P, s.img[P], s.b[s.segc[tseg]], s.start[tseg]
        s.off = np.concatenate(([0], np.cumsum(3 * s.L + 3)))
        s.p0 = s.off[tseg] + 1 + 3 * (np.arange(len(P)) - s.start[tseg])
        s.pf, s.pe, s.ps = s.off[:-1] + 1 + 3 * s.L, s.off[:-1] + 2 + 3 * s.L, s.off[:-1]
        s.pcls = np.repeat(s.segc, 3 * s.L + 3)            # class of each point
    def ap(s, w):
        """AP table (classes with labels in the resample x 10 IoU thresholds) for image weights w."""
        nl = w @ s.G
        cs = np.concatenate(([0], np.cumsum(w[s.img])))   # weighted detections before each position
        tot = cs[s.b[1:]] - cs[s.b[:-1]]                  # weighted detections per class
        k = w[s.Pimg]                                      # copies of each true positive
        n = cs[s.P] - cs[s.Pcls0]                          # detections of its class before it
        ck = np.concatenate(([0], np.cumsum(k)))
        a = ck[:-1] - ck[s.Pseg0]                          # true positives of its segment before it
        f = np.minimum(k, 1)
        tpc, cnt = np.zeros(s.off[-1], np.int64), np.zeros(s.off[-1], np.int64)
        tpc[s.p0], tpc[s.p0 + 1], tpc[s.p0 + 2], tpc[s.pf] = a, a + f, a + k, ck[s.start + s.L] - ck[s.start]
        cnt[s.p0], cnt[s.p0 + 1], cnt[s.p0 + 2], cnt[s.pf] = n, n + f, n + k, tot[s.segc]
        with np.errstate(invalid="ignore", divide="ignore"):
            pr = np.where(cnt > 0, tpc / cnt, 1.0)         # no detection yet: same point as the start (0, 1)
        rec = tpc / (nl[s.pcls] + 1e-16)
        pr[s.ps], rec[s.ps], pr[s.pe], rec[s.pe] = 1.0, 0.0, 0.0, 1.0
        act = np.flatnonzero((nl[s.segc] > 0) & (tot[s.segc] > 0))   # classes without detections keep AP 0
        Y = np.zeros((len(act), 101))
        for r, g in enumerate(act):
            u, v = s.off[g], s.off[g + 1]
            Y[r] = np.interp(X101, rec[u:v], np.maximum.accumulate(pr[u:v][::-1])[::-1])   # precision envelope
        AP = np.zeros(len(s.segc))
        AP[act] = np.trapz(Y, X101, axis=1)
        return AP.reshape(-1, 10)[nl > 0]
    def vectors(s, W):
        """mAP50-95, mAP50, P@0.25 and R@0.25 for every row of the weight matrix W."""
        A = [s.ap(w) for w in W]
        tp, all_ = W @ s.hi[:, 0], W @ s.hi[:, 1]
        return dict(map=np.array([a.mean() for a in A]), map50=np.array([a[:, 0].mean() for a in A]),
                    p=tp / np.maximum(all_, 1), r=tp / np.maximum(W @ s.G.sum(1), 1))

def weights(n, R, seed=0):
    """R bootstrap resamples of n images as weights (how often each image is drawn); the same for every variant."""
    rng = np.random.default_rng(seed)
    return np.array([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(R)], np.int64)

def ci(x):
    """95 % percentile interval."""
    return [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]

def stats(R=1000):
    """Point values, bootstrap intervals and paired differences of all evaluated variants -> results/large_eval.json."""
    t0 = time.time()
    W = {s: weights(len(SETS[s]), R) for s in SETS}
    board = {r["name"]: r for r in json.load(open(BB/"results/board_results.json"))}
    rev = {}
    for a, b in ALIASES.items():
        rev.setdefault(b, []).append(a)
    res, vec, pv = {}, {}, {}
    for name, f, S, st, ref, grp, desc in VARIANTS:
        src = OUT/f"{name}.npz"
        if not src.exists():
            continue
        d = load(name)
        G = labels(S)
        e = {"file": f, "size": S, "group": grp, "desc": desc, "reference": ref, "sets": ["A", "B"] if st == "A" else ["B"],
             "seconds": d["meta"]["seconds"], "runtime": d["meta"]["runtime"]}
        bn = [b for b in [name] + rev.get(name, []) if b in board]
        if bn:
            e["board_n100"] = {b: {"mAP50-95": round(board[b]["mAP50-95"], 4), "mAP50": round(board[b]["mAP50"], 4)} for b in bn}
        e["B100"] = {"n": NBOARD, **{k: round(v, 4) for k, v in point(d, G, NBOARD).items()}}
        cache = OUT/f"{name}.boot{R}.npz"                # bootstrap vectors, kept while the detections are unchanged
        bv = dict(np.load(cache)) if cache.exists() and cache.stat().st_mtime >= src.stat().st_mtime else {}
        for s in e["sets"]:
            n = len(SETS[s])
            pt = pv[name, s] = point(d, G, n)
            if f"{s}_map" not in bv:
                bs = Boot(d, G, n)
                full = bs.ap(np.ones(n, np.int64))
                assert abs(full.mean() - pt["mAP50-95"]) < 1e-9, (name, s, full.mean(), pt["mAP50-95"])  # same value as ap_per_class
                bv.update({f"{s}_{k}": v for k, v in bs.vectors(W[s]).items()})
                np.savez(cache, **bv)
            vec[name, s] = bv[f"{s}_map"], bv[f"{s}_map50"]
            e[s] = {"n": n, **{k: round(v, 4) for k, v in pt.items()}, "mAP50-95_ci": ci(bv[f"{s}_map"]), "mAP50_ci": ci(bv[f"{s}_map50"]),
                    "P@0.25_ci": ci(bv[f"{s}_p"]), "R@0.25_ci": ci(bv[f"{s}_r"])}
        res[name] = e
        print(f"{name:36s} " + "  ".join(f"{s} {e[s]['mAP50-95']:.4f} [{e[s]['mAP50-95_ci'][0]:.4f}, {e[s]['mAP50-95_ci'][1]:.4f}]" for s in e["sets"]), flush=True)
    comp = []
    for s, a, b, q in pairs():
        if (a, s) not in vec or (b, s) not in vec:
            continue
        r = {"set": s, "a": a, "b": b, "question": q, "n": len(SETS[s])}
        for k, j in (("mAP50-95", 0), ("mAP50", 1)):
            dd = vec[a, s][j] - vec[b, s][j]
            diff = pv[a, s][k] - pv[b, s][k]
            lo, hi = ci(dd)
            # two-sided bootstrap p-value: how often the resampled difference falls on the other side of zero
            p = min(1.0, 2 * min(float((dd <= 0).mean()), float((dd >= 0).mean())))
            r[k] = {"a": res[a][s][k], "b": res[b][s][k], "diff": round(diff, 4), "lo": lo, "hi": hi, "sd": round(float(dd.std()), 4),
                    "p": round(p, 4), "significant": bool(lo > 0 or hi < 0)}
        comp.append(r)
    doc = {
        "description": "Accuracy of the variants on the PC with many COCO val2017 images (tools/pceval_large.py). The board computes like the PC, "
                       "so these numbers stand for the board accuracy; time, flash and RAM come from the board runs.",
        "method": f"ONNX Runtime CPU (TFLite files: TensorFlow Lite interpreter), letterbox and labels as pcval.py, NMS conf 0.001 / IoU 0.7 / "
                  f"300 boxes and greedy matching as score.py, 101-point AP per class (Ultralytics ap_per_class). Paired bootstrap over the images: "
                  f"{R} resamples (seed 0), the same resampled images for every variant of a set, 95 % percentile intervals, two-sided bootstrap p-value. "
                  f"significant = the interval of the difference excludes 0; with this many comparisons a few borderline ones are expected by chance.",
        "sets": {
            "A": {"indices": "sorted val2017 index 300-499 and 764-4999", "n": len(SETS["A"]),
                  "use": "every variant that starts from the official COCO weights and is only quantized",
                  "left_out": {"0-299": "calibration", "500-563": "TAAC range choice (taac.py)", "564-763": "PC set used to choose the clipping bounds (pcval.py)"}},
            "B": {"indices": "sorted val2017 index 300-499 (board test images)", "n": len(SETS["B"]),
                  "use": "QAT (trained on 1000-4999, best step chosen on 800-895) and the SiLU/ReLU6 fine-tuned models (trained on 500-4999; "
                         "300-499 was only printed as validation after each epoch, the weights are last.pt); these are reported on B only"},
            "B100": {"indices": "sorted val2017 index 300-399", "n": NBOARD, "use": "the images of the board runs, to compare PC and board"}},
        "aliases": ALIASES, "not_evaluated": NOT_HERE, "resamples": R, "variants": res, "comparisons": comp}
    json.dump(doc, open(BB/"results/large_eval.json", "w"), indent=1)
    print(f"{len(res)} variants, {len(comp)} comparisons, {time.time()-t0:.0f} s -> results/large_eval.json")

# ---------------------------------------------------------------- checks
def check():
    """Letterbox, whole path and fast bootstrap mAP against the existing files and Ultralytics."""
    lb = [letterbox(IMGS[i], 256) for i in SETS["B"]]
    ex = np.load(WORK/"eval_u8_256.npy")
    eg = np.load(WORK/"eval_gt_256.npy", allow_pickle=True)
    print("letterbox 300-499 equals eval_u8_256.npy:", bool((np.stack([x for x, _ in lb]) == ex).all()),
          "labels equal:", all(np.array_equal(g, e) for (_, g), e in zip(lb, eg)))
    pv = [letterbox(IMGS[i], 256) for i in range(564, 764)]
    print("letterbox 564-763 equals pcval_u8.npy:", bool((np.stack([x for x, _ in pv]) == np.load(WORK/"pcval_u8.npy")).all()),
          "labels equal:", all(np.array_equal(g, e) for (_, g), e in zip(pv, np.load(WORK/"pcval_gt.npy", allow_pickle=True))))
    ref = json.load(open(BB/"results/pc_results.json"))["results"]
    G = [g for _, g in pv]
    for key in ("fp32", "minmax", "percentile_silu6", "full_minmax"):
        f = WORK/ref[key]["file"]
        fn, _ = runner(f)
        r = detect(fn, 256, (x for x, _ in pv), G)
        d = dict(img=np.repeat(np.arange(len(r["n"])), r["n"]), conf=r["conf"], cls=r["cls"].astype(np.float32),
                 tp=np.unpackbits(r["tp"], axis=1, count=10).astype(bool))
        pt = point(d, G, len(G))
        print(f"{key:18s} mAP50-95 {pt['mAP50-95']:.4f} (pc_results.json {ref[key]['mAP50-95']:.4f})  mAP50 {pt['mAP50']:.4f} ({ref[key]['mAP50']:.4f})"
              f"  P@0.25 {pt['P@0.25']:.4f} ({ref[key]['P@0.25']:.4f})  R@0.25 {pt['R@0.25']:.4f} ({ref[key]['R@0.25']:.4f})", flush=True)
        # fast bootstrap mAP: all weights 1 must give ap_per_class exactly; random weights must give ap_per_class on the
        # repeated detections (checked in the order of equal confidences that Boot uses)
        bs = Boot(d, G, len(G))
        a1 = bs.ap(np.ones(len(G), np.int64))
        print("  weights 1: |Boot - ap_per_class| =", abs(a1.mean() - pt["mAP50-95"]))
        rng = np.random.default_rng(1)
        worst = 0.0
        for _ in range(3):
            w = np.bincount(rng.integers(0, len(G), len(G)), minlength=len(G))
            o = np.argsort(-d["conf"])
            o = o[np.argsort(d["cls"][o], kind="stable")]
            e = np.repeat(o, w[d["img"][o]])               # every detection repeated as often as its image was drawn, Boot's order
            tc = np.concatenate([np.repeat(G[i][:, 0], w[i]) for i in range(len(G))])
            # ap_per_class sorts by confidence; a strictly decreasing stand-in confidence keeps Boot's order
            ap_ref = ap_per_class(d["tp"][e], -np.arange(len(e), dtype=float), d["cls"][e], tc)[5]
            worst = max(worst, abs(bs.ap(w).mean() - ap_ref.mean()))
        print("  random weights: max |Boot - ap_per_class on repeated detections| =", worst, flush=True)

def show():
    """Print the variant table and which results exist."""
    for name, f, S, st, ref, grp, desc in VARIANTS:
        print(f"{name:36s} {S} {st} {'done' if (OUT/f'{name}.npz').exists() else '    '} {'' if (WORK/f).exists() else 'MISSING '}{f}")

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "run":
        run(sys.argv[2:])
    elif cmd == "stats":
        stats(int(sys.argv[2]) if len(sys.argv) > 2 else 1000)
    elif cmd == "check":
        check()
    else:
        show()
