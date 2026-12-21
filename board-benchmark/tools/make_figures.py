#!/usr/bin/env python3
"""Generates the thesis figures as PDF (vector, for LaTeX) and PNG (150 dpi, for viewing) and writes captions.md.

Usage (project environment: matplotlib, numpy, torch, ultralytics 8.3.88), from the repository root:
    .venv/bin/python board-benchmark/tools/make_figures.py                        # all figures into docs/figures/
    .venv/bin/python board-benchmark/tools/make_figures.py fig_resolution         # only the named figures
    .venv/bin/python board-benchmark/tools/make_figures.py --out <folder>         # another output folder

Data folders (large or machine-specific, therefore not in git). Set these variables when the script runs in a checkout
without the data:
    STM32N6_BB_DATA   folder with variants/ and work/          default: board-benchmark/ of this repository
    STM32N6_RUNS      training runs                            default: detection-runs/ of this repository
    STM32N6_WEIGHTS   folder with yolov8n.pt and yolo11n.pt    default: the repository root
The collected numbers (board-benchmark/results/) and the model definitions (Notebooks/detection/*.yaml) are always read
from the repository that contains this script.

Rules:
- Every number comes from the result files. The data folders are only read; the script writes only into the output
  folder and the cache folder (hence sys.dont_write_bytecode, so that importing score.py/bootstrap.py creates no __pycache__).
- No training, no board access. Models are only instantiated on the CPU at 256 px (parameters, MACs, feature maps).
- If data is missing, the figure is drawn with what exists; the gap is listed in captions.md.
The bootstrap intervals for fig_calibration take about one minute once and are then cached in <out>/cache/ (option --cache).

This file is the only copy of the figure code; other output folders are served with --out and --cache.
"""
import sys
sys.dont_write_bytecode = True                         # importing score.py/bootstrap.py must not create __pycache__
import json, re, os, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")   # file output only, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

TOOLS = Path(__file__).resolve().parent                    # board-benchmark/tools: score.py, bootstrap.py
REPO = TOOLS.parents[1]                                    # repository root
RES = REPO / "board-benchmark/results"                     # collected numbers, part of the repository
DATA = Path(os.environ.get("STM32N6_BB_DATA", REPO / "board-benchmark")).expanduser()   # variants/, work/ (not in git)
VAR = DATA / "variants"; WORK = DATA / "work"
RUNS = Path(os.environ.get("STM32N6_RUNS", REPO / "detection-runs")).expanduser()      # training runs (not in git)
WEIGHTS = Path(os.environ.get("STM32N6_WEIGHTS", REPO)).expanduser()                   # yolov8n.pt, yolo11n.pt (not in git)
OUT = REPO / "docs/figures"; CACHE = OUT / "cache"         # replaced by the command-line options in main()

# ---------------------------------------------------------------- Style (light variant for print)
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"        # text: primary, secondary, muted
GRID, AXIS = "#e1e0d9", "#c3c2b7"                         # grid lines, axes
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"              # categories 1-3 (blue, orange, aqua), all pairs checked for colour-vision deficiency
CTX = "#d2d1ca"                                           # context points (not highlighted)
TINT1, TINT2, TINT3, TINT0 = "#eaf2fc", "#fdf0ea", "#e6f6ef", "#f4f4f1"   # fills in diagrams
FULL = 6.3                                                # text width in inches (16 cm)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 6, "axes.labelsize": 8, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.7,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.fontsize": 7.5, "legend.frameon": False,
    "text.color": INK, "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 1.4,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "axes.unicode_minus": True})

CAPTIONS = {}      # figure name -> caption
GAPS = []          # data gaps, written to captions.md and to the console


def style(ax, grid="y"):
    """Plain axes: left and bottom spines only, thin lines, fine solid grid"""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK2, color=AXIS)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def save(fig, name):
    """writes the figure as <name>.pdf (vector) and <name>.png (150 dpi) into OUT and closes it"""
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(fig)
    print("  written:", name)


def rj(name):
    """reads a file from board-benchmark/results, None if it is missing"""
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def fmt_params(p):
    """parameter count as text: plain below 1000, in thousands (k) below one million, else in millions (M)"""
    return f"{p} params" if p < 1000 else f"{p / 1e3:.0f} k params" if p < 1e6 else f"{p / 1e6:.2f} M params"


def _wrap(t, n=33):
    """wraps long branch descriptions at ' → ' (continuation lines indented)"""
    if len(t) <= n:
        return [t]
    parts = t.split(" → "); out = [parts[0]]
    for q in parts[1:]:
        if len(out[-1]) + 3 + len(q) <= n:
            out[-1] += " → " + q
        else:
            out[-1] += " →"; out.append("      " + q)
    return out


def fmt_ms(v):
    """time in ms as text: one decimal below 1000 ms, whole number with thousands separator from 1000 ms"""
    return f"{v:,.0f}" if v >= 1000 else f"{v:.1f}"


# ---------------------------------------------------------------- Board variants
# Family and readable label per variant. New variants without an entry go to "other" and are reported.
FAMILY = {
    "tflite": "TFLite export (Ultralytics)", "qdq": "ONNX QDQ, joint output", "head": "Head and output variants",
    "calib": "Calibration and range bounds", "weights": "Weight optimisation after PTQ", "act": "Fine-tuned SiLU / ReLU6",
    "res": "Input size 192 / 320 px", "cut": "Cut head (decoding in FP32 outside the network)", "y11n": "YOLO11n",
    "ip102": "IP102 insect model (own test set)", "other": "Other"}
INFO = {
    "v8n_tflite_pertensor": ("tflite", "TFLite, per-tensor weights"),
    "v8n_tflite_perchannel": ("tflite", "TFLite, per-channel weights"),
    "v8n_qdq_minmax": ("qdq", "QDQ MinMax"),
    "v8n_qdq_percentile": ("qdq", "QDQ Percentile"),
    "v8n_qdq_entropy": ("qdq", "QDQ Entropy"),
    "v8n_qdq_minmax_floatout": ("qdq", "QDQ MinMax, float output"),
    "v8n_ul_stedgeai": ("qdq", "Ultralytics stedgeai export"),
    "v8n_qdq_split": ("head", "Split outputs, MinMax"),
    "v8n_qdq_split_expsoftmax": ("head", "Split outputs, Softmax on NPU"),
    "v8n_qdq_minmax_expsoftmax": ("head", "Joint output, Softmax on NPU"),
    "v8n_qdq_decodefloat": ("head", "Box decoding in FP32 (CPU)"),
    "v8n_qdq_headfloat": ("head", "Whole head in FP32 (CPU)"),
    "v8n_qdq_split_w8a16box": ("head", "Split, 16-bit box arithmetic"),
    "v8n_split_div96": ("calib", "MinMax, 96 selected images"),
    "v8n_split_entropy": ("calib", "Entropy"),
    "v8n_split_percentile": ("calib", "Percentile 99.999"),
    "v8n_split_taac": ("calib", "TAAC (own per-tensor choice)"),
    "v8n_split_minmax_silu6": ("calib", "MinMax + SiLU bound"),
    "v8n_split_percentile_silu6": ("calib", "Percentile + SiLU bound"),
    "v8n_dsplit_percentile": ("calib", "Decoupled head, Percentile"),
    "v8n_dsplit_percentile_silu6_sig8": ("calib", "Decoupled + SiLU + Sigmoid bound -8"),
    "v8n_dsplit_percentile_silu6_sig6": ("calib", "Decoupled + SiLU + Sigmoid bound -6"),
    "v8n_split_percentile_silu6_ec": ("calib", "Percentile + SiLU bound, epoch controller"),
    "v8n_split_quark_adaquant_silu6": ("weights", "AdaQuant (Quark) + SiLU bound"),
    "v8n_split_qattop16_percentile": ("weights", "QAT 16 layers + Percentile"),
    "v8n_split_brecq_percentile_silu6": ("weights", "BRECQ + Percentile + SiLU bound"),
    "ft_silu_split_percentile": ("act", "SiLU fine-tuned, Percentile"),
    "ft_silu_split_minmax_silu6": ("act", "SiLU fine-tuned, MinMax + SiLU bound"),
    "ft_relu6_split_percentile": ("act", "ReLU6 fine-tuned, Percentile"),
    "ft_relu6_split_minmax": ("act", "ReLU6 fine-tuned, MinMax"),
    "v8n_192_qdq_minmax": ("res", "192 px, MinMax"),
    "v8n_192_qdq_split": ("res", "192 px, split outputs"),
    "v8n_320_qdq_minmax": ("res", "320 px, MinMax"),
    "v8n_320_qdq_split": ("res", "320 px, split outputs"),
    "v8n_cut_split_percentile_silu6": ("cut", "Cut head, Percentile + SiLU bound"),
    "v8n_cut_split_percentile_silu6_ec": ("cut", "Cut head, Percentile + SiLU bound, epoch controller"),
    "v8n_320_cut_split_minmax": ("cut", "Cut head, 320 px, MinMax"),
    "v8n_320_cut_split_percentile_silu6": ("cut", "Cut head, 320 px, Percentile + SiLU bound"),
    "y11n_tflite_pertensor": ("y11n", "YOLO11n TFLite, per-tensor"),
    "y11n_tflite_perchannel": ("y11n", "YOLO11n TFLite, per-channel"),
    "y11n_qdq_minmax": ("y11n", "YOLO11n QDQ MinMax"),
    "y11n_qdq_split": ("y11n", "YOLO11n split outputs"),
    "y11n_qdq_decodefloat": ("y11n", "YOLO11n decoding in FP32"),
    "ip102_split_coco_minmax": ("ip102", "IP102, COCO calibration, MinMax"),
    "ip102_split_coco_percentile": ("ip102", "IP102, COCO calibration, Percentile"),
    "ip102_split_ip102_minmax": ("ip102", "IP102, insect calibration, MinMax"),
    "ip102_split_ip102_percentile": ("ip102", "IP102, insect calibration, Percentile"),
    "ip102_cut_ip102_percentile_silu6": ("ip102", "IP102, cut head, Percentile + SiLU bound"),
    "v8n_ip102_split_ip102_minmax": ("ip102", "IP102 comparison run, YOLOv8n, MinMax"),
    "v8n_ip102_split_ip102_percentile": ("ip102", "IP102 comparison run, YOLOv8n, Percentile"),
    "y11n_ip102_split_ip102_minmax": ("ip102", "IP102 comparison run, YOLO11n, MinMax"),
    "y11n_ip102_split_ip102_percentile": ("ip102", "IP102 comparison run, YOLO11n, Percentile"),
    "mnv2_ip102_split_ip102_minmax": ("ip102", "IP102 comparison run, MobileNetV2, MinMax"),
    "mnv2_ip102_split_ip102_percentile": ("ip102", "IP102 comparison run, MobileNetV2, Percentile"),
}
FAM_SHORT = {"tflite": "TFLite export", "qdq": "QDQ, joint output", "head": "Head / output", "calib": "Calibration, bounds",
             "weights": "Weight optimisation", "act": "SiLU / ReLU6 fine-tuned", "res": "Input size", "cut": "Cut head", "y11n": "YOLO11n"}
SHORT = {"v8n_qdq_decodefloat": "decoding in FP32", "v8n_qdq_headfloat": "whole head in FP32", "v8n_qdq_split_w8a16box": "16-bit box arithm.",
         "y11n_qdq_decodefloat": "decoding in FP32", "y11n_tflite_perchannel": "TFLite per-channel", "y11n_tflite_pertensor": "TFLite per-tensor",
         "v8n_cut_split_percentile_silu6": "256 px", "v8n_cut_split_percentile_silu6_ec": "256 px, epoch controller",
         "v8n_320_cut_split_minmax": "320 px, MinMax", "v8n_320_cut_split_percentile_silu6": "320 px, Percentile + SiLU bound"}
FAM_ORDER = ["tflite", "qdq", "head", "calib", "weights", "act", "res", "cut", "y11n", "ip102", "other"]
_EPOCH = re.compile(r"\|\s*epoch_\d+\s*\|\s*(SW|Hybrid)\s*\|\s*([^|]+?)\s*\|")


def fam(name):
    """family key of a variant from INFO; 'other' for a variant without an entry"""
    return INFO.get(name, ("other", name))[0]


def label(name):
    """readable label of a variant from INFO; the folder name for a variant without an entry"""
    return INFO.get(name, ("other", name))[1]


def parse_genlog(path):
    """counts the operators of the CPU (SW) epochs and of the hybrid epochs in the compiler report gen.log"""
    sw, hy = {}, {}
    if path.exists():
        for kind, op in _EPOCH.findall(path.read_text(errors="ignore")):
            d = sw if kind == "SW" else hy
            d[op] = d.get(op, 0) + 1
    return sw, hy


SKIP = ("_", "smoke", "deploy_")


def load_variants():
    """all valid board measurements: variants/*/result.json, without folders starting with '_', smoke and deploy_
    (deploy_<variant> is the re-run of an existing variant by Notebook 05, not a variant of its own)"""
    V = {}
    for p in sorted(VAR.glob("*/result.json")):
        n = p.parent.name
        if n.startswith(SKIP):
            continue
        r = json.loads(p.read_text())
        r["sw_count"], r["hy_count"] = parse_genlog(p.parent / "gen.log")
        r["hw_epochs"] = r["epochs"] - r["sw_epochs"] - r["hybrid_epochs"]
        V[n] = r
        if n not in INFO:
            print("  note: variant without an entry in INFO:", n)
    pending = [p.name for p in VAR.iterdir() if p.is_dir() and not p.name.startswith(SKIP) and not (p / "result.json").exists()]
    return V, sorted(pending)


def fp32_ref():
    """FP32 reference results computed on the PC (results/fp32_reference.json); empty dict if the file is missing"""
    return (rj("fp32_reference.json") or {}).get("results", {})


# ================================================================ 1 Pipeline
def box(ax, x, y, w, h, title=None, lines=(), fc=TINT0, ec=AXIS, size=6.4, tsize=7.2, dashed=False, lh=0.112, pad=0.07, color=INK):
    """box with a bold title and text lines (coordinates in inches, y = lower edge)"""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec, lw=0.7,
                                ls=(0, (3, 2)) if dashed else "-"))
    ty = y + h - pad
    if title:
        ax.text(x + pad, ty, title, fontsize=tsize, fontweight="bold", va="top", ha="left", color=color)
        ty -= lh * 1.15
    for ln in lines:
        style_ = {}
        if isinstance(ln, tuple):
            ln, style_ = ln
        ax.text(x + pad, ty, ln, fontsize=style_.get("size", size), va="top", ha="left", color=style_.get("color", INK2),
                fontstyle=style_.get("style", "normal"), fontweight=style_.get("weight", "normal"), family=style_.get("family", None))
        ty -= lh


def arrow(ax, p, q, color=INK2, lw=0.8, style="-|>", rad=0.0):
    """arrow from point p to point q in data coordinates (inches in the diagrams); rad bends the line"""
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle=style, lw=lw, color=color, shrinkA=0, shrinkB=0,
                                                    mutation_scale=7, connectionstyle=f"arc3,rad={rad}"))


def fig_pipeline(V):
    """workflow diagram with two lanes: the steps on the host PC at the top, the steps on the board at the bottom.
    The memory note takes its flash (MB) and RAM (KiB) values from the measurement v8n_qdq_minmax, if it exists."""
    W, H = FULL, 3.05
    fig = plt.figure(figsize=(W, H)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    # two lanes: PC at the top, board at the bottom
    ax.add_patch(Rectangle((0.02, 1.5), W - 0.04, 1.5, fc="#f7f7f5", ec="none"))
    ax.add_patch(Rectangle((0.02, 0.02), W - 0.04, 1.4, fc="#f7f7f5", ec="none"))
    ax.text(0.1, 2.93, "Host PC  (macOS, Python, ONNX Runtime)", fontsize=7.5, fontweight="bold", color=INK2, va="top")
    ax.text(0.1, 1.35, "NUCLEO-N657X0-Q  (STM32N657: Cortex-M55 CPU + Neural-ART NPU)", fontsize=7.5, fontweight="bold", color=INK2, va="top")
    bw, gap, x0, yp, hp = 1.09, 0.16, 0.1, 1.6, 1.12
    xs = [x0 + i * (bw + gap) for i in range(5)]
    it = {"style": "italic", "color": MUTED}
    pc = [("1  Training", ["PyTorch 2.5.1", "Ultralytics 8.3.88", "COCO-pretrained,", "optional fine-tuning", ("out: yolov8n.pt", it)]),
          ("2  Export", ["ONNX FP32, 256 x 256", "normalised boxes,", "split outputs", "or TFLite INT8", ("out: model.onnx", it)]),
          ("3  Quantize INT8", ["PTQ, ONNX QDQ format", "W: per-channel, sym.", "A: per-tensor, asym.", "calibration: COCO", "val2017 images 0-299", ("out: model_qdq.onnx", it)]),
          ("4  Compile", ["ST Edge AI Core 4.0.1", "stedgeai generate", "--target stm32n6", "--st-neural-art, O3", ("out: network.c, .raw", it)]),
          ("7  Evaluate", ["decode, NMS (IoU 0.7)", "mAP50-95, mAP50, P, R", "100 test images", "(val2017 300-399)", ("tools/score.py", it)])]
    for x, (t, ls) in zip(xs, pc):
        box(ax, x, yp, bw, hp, t, ls, fc=TINT1, size=6.3)
    yb, hb = 0.12, 1.0
    board = [(xs[3], "5  Load and flash", ["n6_loader.py builds", "NPU_Validation app,", "writes weights to", "external NOR (xSPI2)"]),
             (xs[4], "6  Inference", ["NPU: hardware epochs", "CPU: software epochs", "(Softmax, Q/DQ, float)", "activations in SRAM"])]
    for x, t, ls in board:
        box(ax, x, yb, bw, hb, t, ls, fc=TINT2, size=6.3)
    # memory note on the left of the board lane: flash (weights) against RAM (activations), values from the measurement v8n_qdq_minmax
    ref = V.get("v8n_qdq_minmax")
    fl = f" ({ref['flash_weights'] / 1e6:.2f} MB for YOLOv8n at 256 px)" if ref else ""
    ra = f" ({ref['ram_activations'] / 1024:.0f} KiB)" if ref else ""
    box(ax, xs[0], yb, 2 * bw + gap + 0.62, hb, "Where the model lives on the board", [
        "Weights and constants (\"flash\"): fixed during inference, stored", f"in the external NOR flash, read via xSPI2{fl}.",
        "Activations (\"RAM\"): intermediate tensors of one image, placed", f"by the compiler in on-chip SRAM{ra}."],
        fc="white", ec=AXIS, size=6.3)
    for i in range(3):
        arrow(ax, (xs[i] + bw, yp + hp / 2), (xs[i + 1], yp + hp / 2))
    arrow(ax, (xs[3] + bw / 2, yp), (xs[3] + bw / 2, yb + hb))                  # Compile -> Load
    arrow(ax, (xs[3] + bw, yb + hb / 2), (xs[4], yb + hb / 2))                  # Load -> Inference
    arrow(ax, (xs[4] + bw / 2, yb + hb), (xs[4] + bw / 2, yp))                  # Inference -> Evaluation
    ax.text(xs[4] + bw / 2 + 0.05, (yb + hb + yp) / 2, "raw outputs +\nms per image\n(serial, 921600 Bd)", fontsize=5.8, color=INK2, va="center")
    ax.text(xs[3] + bw / 2 - 0.05, (yb + hb + yp) / 2, "ST-Link", fontsize=5.8, color=INK2, va="center", ha="right")
    save(fig, "fig_pipeline")
    CAPTIONS["fig_pipeline"] = (
        "Workflow from training on the PC to measurement on the board, as used for every variant in this thesis. Steps 1-4 and 7 run on the "
        "host PC, steps 5-6 on the NUCLEO-N657X0-Q. Quantization follows the scheme required by the Neural-ART NPU: 8-bit weights with one "
        "symmetric scale per output channel, 8-bit activations with one asymmetric scale and zero point per tensor (ONNX Runtime, QDQ format; "
        "MinMax uses 300 calibration images, Percentile and Entropy 100). The compiler (ST Edge AI Core 4.0.1, profile with --optimization 3) "
        "splits the graph into epochs that run on the NPU (hardware), on the Cortex-M55 (software) or on both (hybrid). The board receives the "
        "100 test images (COCO val2017 images 300-399, letterboxed to 256 x 256, uint8) over the ST-Link serial port and returns the raw "
        "network outputs and the inference time per image; decoding, NMS and the COCO metrics are computed on the PC (board-benchmark/tools/"
        "run_variant.sh, score.py). The lower-left note separates the two memory figures used throughout: weights (flash) and activations (RAM).")


# ================================================================ 2 Architectures
def _conv_macs_hooks(model):
    """counts multiply-accumulates of all Conv2d layers per module name (convolutions only; not the matrix products of attention)"""
    import torch
    macs = {}
    hs = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Conv2d):
            def h(m, i, o, name=name):
                """forward hook: adds the MACs of this call (output elements x input channels per group x kernel area)"""
                macs[name] = macs.get(name, 0) + o.numel() * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
            hs.append(mod.register_forward_hook(h))
    return macs, hs


def _sum_prefix(d, prefix):
    """sum of the values whose key is prefix itself or lies below it. The '.' is part of the test so that
    'model.1' does not also collect 'model.10'."""
    return sum(v for k, v in d.items() if k == prefix or k.startswith(prefix + "."))


def _branch_text(seq):
    """describes a head branch compactly, e.g. '3x3 64 > 3x3 64 > 1x1 64'"""
    import torch
    toks = []
    for s in seq:
        convs = [c for c in s.modules() if isinstance(c, torch.nn.Conv2d)]
        parts = []
        for c in convs:
            k = f"{c.kernel_size[0]}×{c.kernel_size[1]}"
            parts.append(("dw" + k) if c.groups > 1 and c.groups == c.in_channels else k)
        toks.append("+".join(parts) + f" {convs[-1].out_channels}")
    return " → ".join(toks)


def _head_groups(det, macs, prefix, shapes_in):
    """one group per scale: input channels, anchors, box and class branch"""
    out = []
    for i, (cin, hw) in enumerate(shapes_in):
        p = sum(q.numel() for q in det.cv2[i].parameters()) + sum(q.numel() for q in det.cv3[i].parameters())
        m = _sum_prefix(macs, f"{prefix}.cv2.{i}") + _sum_prefix(macs, f"{prefix}.cv3.{i}")
        out.append({"lines": [f"in {cin} ch, {hw}×{hw} = {hw * hw} anchors"] + _wrap("box: " + _branch_text(det.cv2[i]))
                    + _wrap("cls: " + _branch_text(det.cv3[i])),
                    "cost": f"{fmt_params(p)}, {m / 1e6:.0f} MMAC", "params": p, "macs": m})
    return out


def yolo_struct(pt):
    """reads layers, feature maps, parameters and MACs of an Ultralytics YOLO at 256 px and groups them for the diagram"""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1)
    model = YOLO(str(WEIGHTS / pt)).model.float().eval()
    layers = model.model
    shapes = {}
    hs = [l.register_forward_hook(lambda m, i, o, k=k: shapes.__setitem__(k, tuple(o.shape) if torch.is_tensor(o) else None)) for k, l in enumerate(layers)]
    macs, hs2 = _conv_macs_hooks(model)
    with torch.no_grad():
        model(torch.zeros(1, 3, 256, 256))
    for h in hs + hs2:
        h.remove()
    det = layers[-1]; nL = len(layers) - 1
    up = [k for k, l in enumerate(layers) if type(l).__name__ == "Upsample"][0]
    p3 = det.f[0]
    info = []
    for k, l in enumerate(layers[:-1]):
        t = type(l).__name__; C, Hh = shapes[k][1], shapes[k][2]
        if t == "Conv":
            d = f"Conv {l.conv.kernel_size[0]}×{l.conv.kernel_size[0]}/{l.conv.stride[0]} → {C}"
        elif t in ("C2f", "C3k2"):
            d = f"{t} (n={len(l.m)}) → {C}"
        elif t == "SPPF":
            d = f"SPPF → {C}"
        elif t == "C2PSA":
            d = f"C2PSA (attention) → {C}"
        elif t == "Upsample":
            d = "Upsample ×2"
        elif t == "Concat":
            src = [s for s in l.f if s != -1]
            d = f"Concat + {', '.join(map(str, src))} → {C}"
        else:
            d = f"{t} → {C}"
        info.append({"i": k, "type": t, "f": l.f, "desc": d, "C": C, "H": Hh, "stride": 256 // Hh,
                     "params": sum(q.numel() for q in l.parameters()), "macs": _sum_prefix(macs, f"model.{k}")})
    rows = {2: 0, 4: 1, 8: 2, 16: 3, 32: 4}
    groups = {}
    for e in info:
        # column: backbone before the first Upsample, top-down neck up to the layer that feeds P3, bottom-up neck after it
        col = 0 if e["i"] < up else (1 if e["i"] <= p3 else 2)
        groups.setdefault((col, rows[e["stride"]]), []).append(e)
    G = {}
    for key, es in groups.items():
        last = es[-1]
        G[key] = {"lines": [f"{e['i']:>2}  {e['desc']}" for e in es], "fm": f"{last['C']} × {last['H']} × {last['H']}",
                  "cost": f"{fmt_params(sum(e['params'] for e in es))}, {sum(e['macs'] for e in es) / 1e6:.0f} MMAC",
                  "params": sum(e["params"] for e in es), "macs": sum(e["macs"] for e in es), "ids": [e["i"] for e in es]}
    where = {i: key for key, g in G.items() for i in g["ids"]}
    arrows = []
    for e in info:                                     # connections between groups from the 'from' entries
        srcs = [e["i"] - 1 if s == -1 else s for s in ([e["f"]] if isinstance(e["f"], int) else e["f"])]
        for s in srcs:
            if s >= 0 and where[s] != where[e["i"]]:
                arrows.append((where[s], where[e["i"]]))
    head_in = [(shapes[f][1], shapes[f][2]) for f in det.f]
    heads = _head_groups(det, macs, f"model.{nL}", head_in)
    for r, f in zip((2, 3, 4), det.f):
        arrows.append((where[f], (3, r)))
    tot = {"backbone": sum(g["params"] for k, g in G.items() if k[0] == 0), "neck": sum(g["params"] for k, g in G.items() if k[0] in (1, 2)),
           "head": sum(h["params"] for h in heads)}
    totm = {"backbone": sum(g["macs"] for k, g in G.items() if k[0] == 0), "neck": sum(g["macs"] for k, g in G.items() if k[0] in (1, 2)),
            "head": sum(h["macs"] for h in heads)}
    return {"groups": G, "arrows": sorted(set(arrows)), "heads": heads, "params": tot, "macs": totm, "reg_max": det.reg_max, "nc": det.nc,
            "anchors": sum(h * h for _, h in head_in), "total_params": sum(q.numel() for q in model.parameters()), "out": shapes.get(nL)}


def _feature_blocks(feats, shapes, macs):
    """one entry per block of a torchvision MobileNet features list: kind, kernel, output shape, SE, activation, parameters, MACs"""
    import torch
    blocks = []
    for j, blk in enumerate(feats):
        convs = [c for c in blk.modules() if isinstance(c, torch.nn.Conv2d)]
        names = {type(a).__name__ for a in blk.modules()}
        act = "HS" if "Hardswish" in names else "RE6" if "ReLU6" in names else "RE"
        se = "SqueezeExcitation" in names
        dw = [c for c in convs if c.groups > 1]
        k = dw[0].kernel_size[0] if dw else convs[0].kernel_size[0]
        kind = "IR" if type(blk).__name__ == "InvertedResidual" else "Conv"
        blocks.append({"j": j, "kind": kind, "k": k, "C": shapes[j][1], "H": shapes[j][2], "stride": 256 // shapes[j][2], "se": se, "act": act,
                       "exp": dw[0].in_channels if dw else None, "params": sum(q.numel() for q in blk.parameters()),
                       "macs": _sum_prefix(macs, f"model.0.m.{j}")})
    return blocks


def _block_lines(bs, prefix="", width=5):
    """text lines for consecutive feature blocks; identical neighbours are merged into one line with 'xN'"""
    lines, run = [], []
    def flush():
        """writes the collected run of identical blocks as one line"""
        if not run:
            return
        a, z = run[0], run[-1]
        idx = prefix + (f"{a['j']}" if a is z else f"{a['j']}-{z['j']}")
        n = f" x{len(run)}" if len(run) > 1 else ""
        if a["kind"] == "Conv":
            lines.append(f"{idx:>{width}}  Conv {a['k']}×{a['k']}/2 {a['act']} → {a['C']}")
        else:
            lines.append(f"{idx:>{width}}  IR{n.replace('x', '×')} {a['k']}×{a['k']}{' SE' if a['se'] else ''} {a['act']} → {a['C']}")
    for b in bs:
        if run and (b["kind"], b["k"], b["C"], b["se"], b["act"]) != (run[-1]["kind"], run[-1]["k"], run[-1]["C"], run[-1]["se"], run[-1]["act"]):
            flush(); run = []
        run.append(b)
    flush()
    return lines


def mnv3_struct():
    """MobileNetV3-Large (torchvision) with the Ultralytics Detect head after Notebooks/detection/mobilenetv3-large.yaml.
    Weights are not loaded (weights=None); parameter counts and shapes do not depend on them."""
    import torch, yaml
    from ultralytics.nn.tasks import DetectionModel
    torch.set_num_threads(1)
    cfg = yaml.safe_load((REPO / "Notebooks/detection/mobilenetv3-large.yaml").read_text())
    cfg["backbone"][0][3][2] = None   # weights argument of the TorchVision module: build the backbone without pretrained weights
    model = DetectionModel(cfg, ch=3, nc=cfg["nc"], verbose=False).eval()
    feats = model.model[0].m
    taps = [l.index for l in model.model[1:4]]            # Index layers: output i belongs to features[i-1]
    x = torch.zeros(1, 3, 256, 256); shapes = []
    with torch.no_grad():
        for blk in feats:
            x = blk(x); shapes.append(tuple(x.shape))
    # register the hooks only after the shape pass, otherwise the backbone is counted twice (558 instead of 279 MMAC)
    macs, hs = _conv_macs_hooks(model)
    with torch.no_grad():
        model(torch.zeros(1, 3, 256, 256))
    for h in hs:
        h.remove()
    blocks = _feature_blocks(feats, shapes, macs)
    used = max(taps) - 1   # last features block that the head reads; later blocks are computed but not used
    rows = {2: 0, 4: 1, 8: 2, 16: 3, 32: 4}
    G = {}
    for b in blocks[:used + 1]:
        G.setdefault((0, rows[b["stride"]]), []).append(b)
    out = {}
    for key, bs in G.items():
        lines = _block_lines(bs)
        last = bs[-1]
        out[key] = {"lines": lines, "fm": f"{last['C']} × {last['H']} × {last['H']}",
                    "cost": f"{fmt_params(sum(b['params'] for b in bs))}, {sum(b['macs'] for b in bs) / 1e6:.0f} MMAC",
                    "params": sum(b["params"] for b in bs), "macs": sum(b["macs"] for b in bs)}
    unused = blocks[used + 1:]
    det = model.model[-1]
    head_in = [(blocks[t - 1]["C"], blocks[t - 1]["H"]) for t in taps]
    heads = _head_groups(det, macs, f"model.{len(model.model) - 1}", head_in)
    arrows = [((0, r), (0, r + 1)) for r in range(4)] + [((0, rows[blocks[t - 1]["stride"]]), (3, rows[blocks[t - 1]["stride"]])) for t in taps]
    return {"groups": out, "arrows": arrows, "heads": heads, "unused": unused, "taps": taps,
            "params": {"backbone": sum(g["params"] for g in out.values()) + sum(b["params"] for b in unused), "neck": 0, "head": sum(h["params"] for h in heads)},
            "macs": {"backbone": sum(g["macs"] for g in out.values()) + sum(b["macs"] for b in unused), "neck": 0, "head": sum(h["macs"] for h in heads)},
            "reg_max": det.reg_max, "nc": det.nc, "anchors": sum(h * h for _, h in head_in), "total_params": sum(q.numel() for q in model.parameters())}


def mnv2_yolo_struct():
    """MobileNetV2 (torchvision) backbone with SPPF, the YOLOv8n neck and the Detect head after Notebooks/detection/mobilenetv2-yolo.yaml.
    Weights are not loaded (weights=None); parameter counts and shapes do not depend on them. Backbone blocks are labelled with their
    position in torchvision's features list ('f6'); all other layers with their Ultralytics layer index, as in yolo_struct."""
    import torch, yaml
    from ultralytics.nn.tasks import DetectionModel
    torch.set_num_threads(1)
    cfg = yaml.safe_load((REPO / "Notebooks/detection/mobilenetv2-yolo.yaml").read_text())
    cfg["backbone"][0][3][2] = None   # weights argument of the TorchVision module, as in mnv3_struct
    model = DetectionModel(cfg, ch=3, nc=cfg["nc"], verbose=False).eval()
    layers = model.model
    feats = layers[0].m
    tap = {k: l.index - 1 for k, l in enumerate(layers) if type(l).__name__ == "Index"}   # Index layer -> features[...] it passes on
    x = torch.zeros(1, 3, 256, 256); fshapes = []
    with torch.no_grad():
        for blk in feats:
            x = blk(x); fshapes.append(tuple(x.shape))
    # hooks only after the shape pass, as in mnv3_struct (otherwise the backbone MACs are counted twice)
    shapes = {}
    hs = [l.register_forward_hook(lambda m, i, o, k=k: shapes.__setitem__(k, tuple(o.shape) if torch.is_tensor(o) else None)) for k, l in enumerate(layers)]
    macs, hs2 = _conv_macs_hooks(model)
    with torch.no_grad():
        model(torch.zeros(1, 3, 256, 256))
    for h in hs + hs2:
        h.remove()
    blocks = _feature_blocks(feats, fshapes, macs)
    rows = {2: 0, 4: 1, 8: 2, 16: 3, 32: 4}
    det = layers[-1]; nL = len(layers) - 1
    up = [k for k, l in enumerate(layers) if type(l).__name__ == "Upsample"][0]
    p3 = det.f[0]
    items = {}                                           # (column, row) -> torchvision blocks, then YOLO layers
    for b in blocks:
        items.setdefault((0, rows[b["stride"]]), []).append(("block", b))
    where = {k: (0, rows[blocks[t]["stride"]]) for k, t in tap.items()}
    src_name = lambda s: f"f{tap[s]}" if s in tap else str(s)
    layer_entries = []
    for k in range(1, nL):
        l = layers[k]; t = type(l).__name__
        if t == "Index":
            continue
        C, Hh = shapes[k][1], shapes[k][2]
        if t == "Conv":
            d = f"Conv {l.conv.kernel_size[0]}×{l.conv.kernel_size[0]}/{l.conv.stride[0]} → {C}"
        elif t == "C2f":
            d = f"C2f (n={len(l.m)}) → {C}"
        elif t == "SPPF":
            d = f"SPPF → {C}"
        elif t == "Upsample":
            d = "Upsample ×2"
        elif t == "Concat":
            d = f"Concat + {', '.join(src_name(s) for s in l.f if s != -1)} → {C}"
        else:
            d = f"{t} → {C}"
        # same column rule as in yolo_struct; the row follows from the stride of the output
        key = (0 if k < up else (1 if k <= p3 else 2), rows[256 // Hh])
        e = {"i": k, "f": l.f, "desc": d, "C": C, "H": Hh, "params": sum(q.numel() for q in l.parameters()), "macs": _sum_prefix(macs, f"model.{k}")}
        items.setdefault(key, []).append(("layer", e)); where[k] = key; layer_entries.append(e)
    G = {}
    for key, its in items.items():
        bs = [v for kind, v in its if kind == "block"]
        ls = [v for kind, v in its if kind == "layer"]
        w = 6 if key[0] == 0 else 2                      # column 0 aligns with the 'f14-16' labels
        last = its[-1][1]
        G[key] = {"lines": (_block_lines(bs, prefix="f", width=6) if bs else []) + [f"{e['i']:>{w}}  {e['desc']}" for e in ls],
                  "fm": f"{last['C']} × {last['H']} × {last['H']}",
                  "cost": f"{fmt_params(sum(v['params'] for _, v in its))}, {sum(v['macs'] for _, v in its) / 1e6:.0f} MMAC",
                  "params": sum(v["params"] for _, v in its), "macs": sum(v["macs"] for _, v in its)}
    arrows = [((0, r), (0, r + 1)) for r in range(4)]
    for e in layer_entries:                              # connections between groups from the 'from' entries
        for s in [e["i"] - 1 if s == -1 else s for s in ([e["f"]] if isinstance(e["f"], int) else e["f"])]:
            if where[s] != where[e["i"]]:
                arrows.append((where[s], where[e["i"]]))
    head_in = [(shapes[f][1], shapes[f][2]) for f in det.f]
    heads = _head_groups(det, macs, f"model.{nL}", head_in)
    for r, f in zip((2, 3, 4), det.f):
        arrows.append((where[f], (3, r)))
    return {"groups": G, "arrows": sorted(set(arrows)), "heads": heads, "taps": [tap[k] for k in sorted(tap)],
            "tap_ch": [blocks[tap[k]]["C"] for k in sorted(tap)],
            "params": {"backbone": sum(g["params"] for k, g in G.items() if k[0] == 0), "neck": sum(g["params"] for k, g in G.items() if k[0] in (1, 2)),
                       "head": sum(h["params"] for h in heads)},
            "macs": {"backbone": sum(g["macs"] for k, g in G.items() if k[0] == 0), "neck": sum(g["macs"] for k, g in G.items() if k[0] in (1, 2)),
                     "head": sum(h["macs"] for h in heads)},
            "reg_max": det.reg_max, "nc": det.nc, "anchors": sum(h * h for _, h in head_in), "total_params": sum(q.numel() for q in model.parameters()),
            "n_blocks": len(blocks)}


def draw_arch(S, name, title, neck=True, backbone_title="Backbone"):
    """block diagram: rows = stride (resolution level), columns = backbone, neck top-down, neck bottom-up, head"""
    LH, PAD = 0.104, 0.06
    cols_x = [0.62, 2.16, 3.37, 4.6]; cols_w = [1.46, 1.13, 1.13, 1.68]
    def nlines(g):
        """text lines reserved for a group box: its layer lines plus two (feature map and cost)"""
        return len(g["lines"]) + 2
    rowh = {}
    for (c, r), g in list(S["groups"].items()) + [((3, r), h) for r, h in zip((2, 3, 4), S["heads"])]:
        rowh[r] = max(rowh.get(r, 0), nlines(g) * LH + 2 * PAD)
    # rows 0 and 1 are at least 0.4 in high: the head explanation box is drawn in the free columns beside them
    rowh[0] = max(rowh.get(0, 0.4), 0.4); rowh[1] = max(rowh.get(1, 0.4), 0.4)
    gapr = 0.2
    top_in = 0.36; dec_h = 0.56
    Hfig = 0.5 + top_in + 0.18 + sum(rowh[r] + gapr for r in range(5)) + dec_h + 0.3
    fig = plt.figure(figsize=(FULL, Hfig)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, FULL); ax.set_ylim(0, Hfig); ax.axis("off")
    y = Hfig - 0.05
    ax.text(0.05, y, title, fontsize=9, fontweight="bold", va="top")
    p, m = S["params"], S["macs"]
    heads_txt = [f"Backbone: {p['backbone'] / 1e6:.2f} M params, {m['backbone'] / 1e6:.0f} MMAC"]
    if neck:
        heads_txt.append(f"Neck: {p['neck'] / 1e6:.2f} M, {m['neck'] / 1e6:.0f} MMAC")
    heads_txt.append(f"Head: {p['head'] / 1e6:.2f} M, {m['head'] / 1e6:.0f} MMAC")
    ax.text(0.05, y - 0.2, "  |  ".join(heads_txt) + f"  |  total {S['total_params'] / 1e6:.2f} M params, {sum(m.values()) / 1e9:.2f} GMAC per image",
            fontsize=6.4, color=INK2, va="top", ha="left")
    y -= 0.48
    # column titles
    heads_col = [backbone_title, "Neck: top-down (FPN)", "Neck: bottom-up (PAN)", "Detect head (per scale)"] if neck else ["Backbone (torchvision features)", "", "", "Detect head (per scale)"]
    for x, w, t in zip(cols_x, cols_w, heads_col):
        ax.text(x, y, t, fontsize=7, fontweight="bold", color=INK2, va="top")
    y -= 0.18
    # input
    box(ax, cols_x[0], y - top_in + 0.06, cols_w[0], top_in - 0.08, None, ["Input 3 × 256 × 256", "RGB, letterboxed, ÷255"], fc="white", size=6.2, lh=LH)
    inp_bottom = y - top_in + 0.06
    y -= top_in
    rowy = {}
    for r in range(5):
        y -= gapr
        rowy[r] = (y - rowh[r], rowh[r]); y -= rowh[r]
    fills = {0: TINT1, 1: TINT2, 2: TINT2, 3: TINT3}
    strides = {0: 2, 1: 4, 2: 8, 3: 16, 4: 32}
    for r, (yy, hh) in rowy.items():
        s = strides[r]; tag = {8: " (P3)", 16: " (P4)", 32: " (P5)"}.get(s, "")
        ax.text(0.04, yy + hh / 2, f"stride {s}{tag}\n{256 // s} × {256 // s}", fontsize=6.2, color=INK2, va="center", linespacing=1.3)
    rect = {}
    def place(c, r, g, fc):
        """draws the box of group g in column c and row r, centred vertically in the row, and stores its rectangle for the arrows"""
        yy, hh = rowy[r]
        h = nlines(g) * LH + 2 * PAD
        y0 = yy + (hh - h) / 2
        lines = list(g["lines"]) + ([(g["fm"], {"color": INK, "size": 6.1})] if "fm" in g else []) + [(g["cost"], {"color": MUTED, "size": 5.8})]
        box(ax, cols_x[c], y0, cols_w[c], h, None, lines, fc=fc, size=6.1, lh=LH, pad=PAD)
        rect[(c, r)] = (cols_x[c], y0, cols_w[c], h)
    for (c, r), g in S["groups"].items():
        place(c, r, g, fills[c])
    for r, h in zip((2, 3, 4), S["heads"]):
        place(3, r, h, fills[3])
    # arrows
    x0, y0, w0, h0 = rect[(0, 0)]
    arrow(ax, (x0 + w0 / 2, inp_bottom), (x0 + w0 / 2, y0 + h0))
    def anchor(k, side, frac=0.5):
        """point on the edge of box k: side r/l/t/b; frac is the position along that edge (0 to 1, from the bottom or from the left)"""
        x, y_, w, h = rect[k]
        return {"r": (x + w, y_ + h * frac), "l": (x, y_ + h * frac), "t": (x + w * frac, y_ + h), "b": (x + w * frac, y_)}[side]
    for a, b in S["arrows"]:
        if a[0] == b[0]:                                   # same column: vertical
            if a[1] < b[1]:
                arrow(ax, anchor(a, "b"), anchor(b, "t"))
            else:
                arrow(ax, anchor(a, "t"), anchor(b, "b"))
        elif a[1] == b[1]:                                 # same row: horizontal
            arrow(ax, anchor(a, "r", 0.5 if b[0] == 3 else 0.62), anchor(b, "l", 0.5 if b[0] == 3 else 0.62))
        else:                                              # diagonal (upsample path and PAN descent)
            if b[1] < a[1]:
                arrow(ax, anchor(a, "r", 0.85), anchor(b, "b", 0.25))
            else:
                arrow(ax, anchor(a, "r", 0.2), anchor(b, "t", 0.25))
    # explanation of the head in the free area at the top right
    yy0, _ = rowy[1]; yy1 = rowy[0][0] + rowy[0][1]
    ex, ew = cols_x[1], cols_x[3] + cols_w[3] - cols_x[1]
    box(ax, ex, yy0 + 0.02, ew, yy1 - yy0 - 0.02, "How the head predicts (anchor-free, decoupled)", [
        f"Every cell of P3/P4/P5 is one anchor point: {S['anchors']} anchors at 256 px.",
        f"Box branch: 4 sides × {S['reg_max']} bins (distribution focal loss, DFL). A softmax over the {S['reg_max']} bins",
        "gives a distribution; its expected value is the distance from the cell centre to the left, top,",
        "right and bottom edge, in units of the stride.",
        f"Class branch: {S['nc']} logits, each through its own sigmoid (no softmax across classes, no objectness)."],
        fc="white", size=6.1, tsize=6.6, lh=LH)
    if not neck:
        ya, ha = rowy[3]
        ax.text(cols_x[1] + (cols_x[2] + cols_w[2] - cols_x[1]) / 2, ya + ha + gapr / 2,
                "no neck: backbone features go straight to the head", fontsize=6.2, color=INK2, ha="center", va="center", fontstyle="italic")
        if S.get("unused"):
            u = S["unused"][0]; xu, yu, wu, hu = rect[(0, 4)]
            box(ax, xu, 0.1, wu, 0.42, None, [f"{u['j']}  Conv 1×1 {u['act']} → {u['C']}", "computed, not used by the head",
                                              (f"{fmt_params(u['params'])}, {u['macs'] / 1e6:.0f} MMAC", {"color": MUTED, "size": 5.8})],
                fc="white", ec=MUTED, dashed=True, size=6.1, lh=LH, pad=PAD)
    # decoding at the bottom
    xd = cols_x[1] if neck else cols_x[1]
    wd = cols_x[3] + cols_w[3] - xd
    box(ax, xd, 0.1, wd, dec_h - 0.02, "Decoding inside the exported graph (all three scales)", [
        f"box: softmax over the {S['reg_max']} bins → expected distance × stride, from the cell centre → (x, y, w, h)",
        f"class: sigmoid → {S['nc']} scores;  output {4 + S['nc']} × {S['anchors']} (4 box values + {S['nc']} scores per anchor), NMS on the PC"],
        fc=TINT0, size=6.1, tsize=6.6, lh=LH)
    xh, yh, wh, hh = rect[(3, 4)]
    arrow(ax, (xh + wh / 2, yh), (xh + wh / 2, 0.1 + dec_h - 0.02))
    save(fig, name)


def fig_arch():
    """block diagrams of the four detectors (YOLOv8n, YOLO11n, MobileNetV3-Large, MobileNetV2 + YOLOv8n neck) and their captions"""
    s8 = yolo_struct("yolov8n.pt"); draw_arch(s8, "fig_arch_yolov8n", "YOLOv8n at 256 × 256 input")
    s11 = yolo_struct("yolo11n.pt"); draw_arch(s11, "fig_arch_yolo11n", "YOLO11n at 256 × 256 input")
    sm = mnv3_struct(); draw_arch(sm, "fig_arch_mobilenetv3", "MobileNetV3-Large backbone + Ultralytics Detect head at 256 × 256 input", neck=False)
    s2 = mnv2_yolo_struct(); draw_arch(s2, "fig_arch_mobilenetv2_yolo", "MobileNetV2 backbone + YOLOv8n neck and Detect head at 256 × 256 input",
                                       backbone_title="Backbone (MobileNetV2)")
    def cap(S, model, extra):
        """caption of a YOLO diagram with the totals of structure S; extra is the model-specific last sentence"""
        return (f"Block diagram of {model} at 256 x 256 input, derived by instantiating the model on the CPU (ultralytics 8.3.88). "
                f"Rows are resolution levels (stride 2 to 32); each box lists the layer index, block type, number of repeated sub-blocks (n) "
                f"and output channels, followed by the output feature map (channels x height x width) and the parameters and multiply-accumulate "
                f"operations (MMAC, convolutions only) of that box. Arrows follow the 'from' connections of the model definition. The three "
                f"outputs at strides 8, 16 and 32 (P3-P5; 32 x 32, 16 x 16, 8 x 8 cells, {S['anchors']} anchor points) feed the anchor-free "
                f"Detect head: per scale a box branch that predicts 4 x {S['reg_max']} distribution bins (DFL) and a class branch with {S['nc']} "
                f"sigmoid outputs. Totals: backbone {S['params']['backbone'] / 1e6:.2f} M, neck {S['params']['neck'] / 1e6:.2f} M, head "
                f"{S['params']['head'] / 1e6:.2f} M parameters ({S['total_params'] / 1e6:.2f} M in total); {sum(S['macs'].values()) / 1e9:.2f} GMAC per image. " + extra)
    CAPTIONS["fig_arch_yolov8n"] = cap(s8, "YOLOv8n (yolov8n.pt)", f"At this input size the head accounts for "
                                       f"{100 * s8['macs']['head'] / sum(s8['macs'].values()):.0f} % of the MACs.")
    CAPTIONS["fig_arch_yolo11n"] = cap(s11, "YOLO11n (yolo11n.pt)", "Compared with YOLOv8n, C3k2 blocks replace C2f, a C2PSA attention block follows SPPF, and the class "
                                       "branch of the head uses depthwise-separable convolutions (dw3x3 + 1x1), which makes the head much smaller. MMAC values do not "
                                       "include the matrix products inside the attention block.")
    CAPTIONS["fig_arch_mobilenetv3"] = (
        f"Block diagram of the MobileNetV3-Large detector defined in Notebooks/detection/mobilenetv3-large.yaml: torchvision MobileNetV3-Large "
        f"features as backbone and the Ultralytics Detect head, at 256 x 256 input (instantiated on the CPU without loading weights; parameter "
        f"counts do not depend on the weights). IR = inverted residual block (1x1 expansion, depthwise kxk, 1x1 projection), SE = squeeze-and-"
        f"excitation, RE = ReLU, HS = hard-swish; 'xN' merges N consecutive identical blocks. The Index layers {S_taps(sm)} tap the backbone "
        f"at strides 8, 16 and 32 (40, 112 and 160 channels). There is no neck: unlike YOLOv8n/YOLO11n, the features are not fused across "
        f"scales before the head. The last backbone layer (1x1 convolution to 960 channels, dashed) is still computed in PyTorch but no "
        f"head input uses it. Totals: backbone {sm['params']['backbone'] / 1e6:.2f} M (including the unused layer), head "
        f"{sm['params']['head'] / 1e6:.2f} M parameters ({sm['total_params'] / 1e6:.2f} M in total); {sum(sm['macs'].values()) / 1e9:.2f} GMAC per image. "
        f"This detector has not been trained to a usable accuracy yet and was not measured on the board. It is kept as a reference only: the "
        f"thesis uses MobileNetV2 with the YOLOv8n neck instead (fig_arch_mobilenetv2_yolo), which isolates the backbone in the comparison with "
        f"YOLOv8n and avoids hard-swish, a known source of post-training quantization loss.")
    trained = any(RUNS.glob("ip102-compare*/mobilenetv2-yolo/training/results.csv"))
    measured = any(p for pat in ("mnv2*/result.json", "mobilenetv2*/result.json") for p in VAR.glob(pat))
    p2, m2 = s2["params"], s2["macs"]
    CAPTIONS["fig_arch_mobilenetv2_yolo"] = (
        f"Block diagram of the MobileNetV2 + YOLOv8n neck detector defined in Notebooks/detection/mobilenetv2-yolo.yaml, the MobileNet model of this "
        f"thesis, at 256 x 256 input (instantiated on the CPU without loading weights; parameter counts do not depend on the weights; for training, "
        f"the backbone starts from ImageNet weights and the neck and head are newly initialized). The backbone is the torchvision MobileNetV2 "
        f"features list without its last 1x1 convolution to 1280 channels (removed by truncate=2 of the Ultralytics TorchVision module), followed by "
        f"the SPPF block of YOLOv8n. Labels f0 to f{s2['n_blocks'] - 1} give the position in that list; IR = inverted residual block (1x1 expansion by a "
        f"factor of 6, none in f1; depthwise 3x3; linear 1x1 projection), RE6 = ReLU6, 'xN' merges N consecutive identical blocks; plain numbers are Ultralytics layer indices "
        f"as in fig_arch_yolov8n. The Index layers pass {', '.join(f'f{t}' for t in s2['taps'])} (strides 8, 16 and 32; "
        f"{', '.join(str(c) for c in s2['tap_ch'])} channels) to the neck. Neck and Detect head have the structure of YOLOv8n (yolov8.yaml at depth "
        f"0.33 and width 0.25); only the number of channels coming from the backbone differs. Totals: backbone {p2['backbone'] / 1e6:.2f} M "
        f"(including SPPF), neck {p2['neck'] / 1e6:.2f} M, head {p2['head'] / 1e6:.2f} M parameters ({s2['total_params'] / 1e6:.2f} M in total); "
        f"{sum(m2.values()) / 1e9:.2f} GMAC per image, against {s8['total_params'] / 1e6:.2f} M parameters and {sum(s8['macs'].values()) / 1e9:.2f} GMAC "
        f"for YOLOv8n. ReLU6 is exported as Clip, which the Neural-ART NPU runs in hardware. "
        + ("IP102 training curves: fig_learning_curves." if trained else "The IP102 training of this model had not finished when this figure was generated.")
        + ("" if measured else " Not measured on the board yet."))


def S_taps(S):
    """positions of the Index layer taps of structure S as comma-separated text"""
    return ", ".join(str(t) for t in S["taps"])


# ================================================================ 3 Quantization schemes
def fig_quant_schemes():
    """four panels with real YOLOv8n tensors: (a) int8 codes reached by the asymmetric and the symmetric scheme,
    (b) histogram of one activation tensor, (c) weight range per output channel, (d) rounding error with one scale
    per tensor against one scale per channel. Needs yolov8n.pt and the calibration images in WORK."""
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(1)
    m = YOLO(str(WEIGHTS / "yolov8n.pt")).model.float().eval().fuse()  # Conv+BN folded as in the export
    l0, l1 = m.model[0], m.model[1]
    w = l1.conv.weight.detach().numpy().astype(np.float64)              # weights of the second convolution (32 x 16 x 3 x 3)
    calib = np.load(WORK / "calib_u8_256.npy", mmap_mode="r")
    n_img = len(calib)
    # activation: SiLU output of model.1 over all calibration images (only the first two layers are computed)
    lo, hi, samples = np.inf, -np.inf, []
    rng = np.random.default_rng(0)
    with torch.no_grad():
        outs = []
        for k in range(0, n_img, 20):
            x = torch.from_numpy(np.ascontiguousarray(calib[k:k + 20])).permute(0, 3, 1, 2).float() / 255
            a = l1(l0(x)).numpy().ravel()
            lo, hi = min(lo, a.min()), max(hi, a.max())
            samples.append(rng.choice(a, 20000, replace=False))
            outs.append(a)
    act = np.concatenate(samples); p9999 = float(np.percentile(act, 99.99))
    # grids: asymmetric (scale + zero point) and symmetric (zero point 0)
    s_a = (hi - lo) / 255; z_a = int(np.round(-128 - lo / s_a))
    s_s = max(abs(lo), abs(hi)) / 127
    used_a = np.zeros(256, bool); used_s = np.zeros(256, bool)
    for a in outs:
        qa = np.clip(np.round(a / s_a) + z_a, -128, 127).astype(int); used_a[np.unique(qa) + 128] = True
        qs = np.clip(np.round(a / s_s), -127, 127).astype(int); used_s[np.unique(qs) + 128] = True
    del outs
    fig = plt.figure(figsize=(FULL, 4.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.62, wspace=0.3)
    # (a) mapping of real values to integers
    # one bar over all int8 codes per scheme; blue = codes that the real value range [lo, hi] falls on
    ax = fig.add_subplot(gs[0, 0]); style(ax, grid="x")
    ax.set_title("(a) int8 codes reached by [min, max]", fontsize=8)
    for y, nm, s, z, qlo in ((1, "asymmetric\n(activations)", s_a, z_a, -128), (0, "symmetric\n(weights)", s_s, 0, -127)):
        ql = int(np.clip(np.round(lo / s) + z, qlo, 127)); qh = int(np.clip(np.round(hi / s) + z, qlo, 127))
        ax.barh(y, 127 - qlo, left=qlo, height=0.3, color=GRID, lw=0)
        ax.barh(y, qh - ql, left=ql, height=0.3, color=C1, lw=0)
        ax.plot([z, z], [y - 0.27, y + 0.27], color=INK, lw=1)
        ax.text(z, y + 0.3, f"z = {z}", fontsize=6.3, ha="left" if z < 0 else "center", va="bottom", color=INK)
        ax.text(132, y, f"s = {s:.3f}\nper code", fontsize=6.3, ha="left", va="center", color=INK2)
    ax.set_yticks([1, 0]); ax.set_yticklabels(["asymmetric\n(activations)", "symmetric\n(weights)"], fontsize=6.6); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-132, 175); ax.set_xticks([-128, -64, 0, 64, 127]); ax.set_ylim(-0.5, 1.75)
    ax.set_xlabel("int8 code q")
    ax.text(-130, 1.7, "q = clamp(round(x / s) + z),   x = s (q - z)", fontsize=6.5, color=INK2, va="top")
    # (b) histogram of the real values and codes in use
    ax = fig.add_subplot(gs[0, 1]); style(ax)
    bins = np.linspace(lo, hi, 120)
    ax.hist(act, bins=bins, color=C1, alpha=0.9, lw=0)
    ax.set_yscale("log"); ax.set_xlabel("activation value (SiLU output of layer model.1)"); ax.set_ylabel("count (sampled values, log)")
    ax.set_title("(b) Real values of the same tensor", fontsize=8)
    ax.text(0.98, 0.95, f"MinMax range [{lo:.2f}, {hi:.2f}]\nasymmetric: {used_a.sum()} of 256 codes used\nsymmetric: {used_s.sum()} of 255 codes used",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.6, color=INK2)
    # (c) weight range per output channel
    absmax = np.abs(w).reshape(w.shape[0], -1).max(1)
    ax = fig.add_subplot(gs[1, 0]); style(ax)
    ch = np.arange(len(absmax))
    ax.bar(ch, absmax, width=0.7, color=C1, lw=0)
    ax.axhline(absmax.max(), color=C2, lw=1.2)
    ax.text(len(ch) - 0.5, absmax.max(), "per-tensor range (one scale for all)", fontsize=6.3, ha="right", va="bottom", color=INK2)
    ax.set_xlabel("output channel of layer model.1 (Conv 3x3, BN folded)"); ax.set_ylabel("max |w| in channel")
    ax.set_xlim(-0.8, len(ch) - 0.2); ax.set_ylim(0, absmax.max() * 1.15)
    ax.set_title("(c) Weight range per output channel", fontsize=8)
    # (d) relative rounding error per channel: one scale for the tensor against one per channel
    s_t = np.abs(w).max() / 127; s_c = absmax / 127
    def relerr(sc):
        """relative RMS rounding error in % per output channel when the weights are rounded to int8 with scale sc"""
        wq = np.clip(np.round(w / sc), -127, 127) * sc
        return np.sqrt(((w - wq) ** 2).reshape(w.shape[0], -1).mean(1)) / np.sqrt((w ** 2).reshape(w.shape[0], -1).mean(1)) * 100
    e_t = relerr(s_t); e_c = relerr(s_c[:, None, None, None])
    ax = fig.add_subplot(gs[1, 1]); style(ax)
    ax.plot(ch, e_t, "o", ms=3.6, color=C2, mec="white", mew=0.6, label=f"per-tensor scale (mean {e_t.mean():.1f} %)")
    ax.plot(ch, e_c, "o", ms=3.6, color=C1, mec="white", mew=0.6, label=f"per-channel scales (mean {e_c.mean():.1f} %)")
    ax.set_xlabel("output channel of layer model.1"); ax.set_ylabel("relative rounding error (RMS, %)")
    ax.set_xlim(-0.8, len(ch) - 0.2); ax.set_ylim(0, max(e_t.max(), e_c.max()) * 1.45)
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.1, ncol=1, fontsize=6.6)
    ax.set_title("(d) INT8 rounding error of the weights", fontsize=8)
    save(fig, "fig_quant_schemes")
    CAPTIONS["fig_quant_schemes"] = (
        f"Quantization schemes, illustrated with real tensors of YOLOv8n (yolov8n.pt, Conv and BatchNorm folded as in the export). A real value "
        f"x is stored as q = clamp(round(x/s) + z) and recovered as s(q - z). (a, b) The SiLU output of the second convolution (model.1), "
        f"measured on the {n_img} calibration images (COCO val2017 0-{n_img - 1}) at 256 x 256: its MinMax range is [{lo:.2f}, {hi:.2f}], so almost all "
        f"values are positive, and the upper end is set by rare large values (99.99 % of the sampled values lie below {p9999:.1f}). The asymmetric "
        f"scheme (scale s and zero point z, as the Neural-ART NPU uses for activations) maps this range onto all 256 codes ({used_a.sum()} of them "
        f"occur); the symmetric scheme (z = 0) must cover [-{max(abs(lo), abs(hi)):.2f}, {max(abs(lo), abs(hi)):.2f}], so only the non-negative half of "
        f"the codes is reachable ({used_s.sum()} occur) and the step s is twice as large. The histogram in (b) uses a random sample of 20,000 "
        f"values per batch of 20 images. (c) The largest absolute weight per output channel of the same layer differs by a factor of "
        f"{absmax.max() / absmax.min():.1f} between channels (range {absmax.min():.2f} to {absmax.max():.2f}). (d) With one scale for the whole tensor "
        f"(per-tensor), channels with small weights are rounded coarsely (mean relative RMS error {e_t.mean():.1f} %); one symmetric scale per "
        f"output channel (per-channel, used for weights on the NPU) lowers the mean error to {e_c.mean():.1f} % (maximum {e_c.max():.1f} %).")


# ================================================================ 4 NPU/CPU split
def fig_neuralart_split(V):
    """one row per variant, grouped by family: bar with the NPU, hybrid and CPU epochs, matrix with the operator
    counts of the CPU and hybrid epochs, and latency (ms) and mAP50-95 as a table"""
    rows = []
    for f in FAM_ORDER:
        # inside a family the variants above 60 ms come last, then alphabetically by label
        names = sorted([n for n in V if fam(n) == f], key=lambda n: (V[n]["ms"] > 60, label(n)))
        if names:
            rows.append(("h", f)); rows += [("v", n) for n in names]
    sw_ops = ["Softmax", "Sub(float)", "Div(float)", "QuantizeLinear", "DequantizeLinear", "Conv",
              "Add(float)", "Mul(float)", "Sigmoid(float)", "Softmax(float)", "Conv(float)"]
    hy_ops = ["Concat", "DepthToSpace", "Transpose", "Slice", "Split"]
    seen_sw = {o for n in V for o in V[n]["sw_count"]}; seen_hy = {o for n in V for o in V[n]["hy_count"]}
    sw_ops = [o for o in sw_ops if o in seen_sw] + sorted(seen_sw - set(sw_ops))
    hy_ops = [o for o in hy_ops if o in seen_hy] + sorted(seen_hy - set(hy_ops))
    n = len(rows); rh = 0.11                                  # row height in inches; with 54 variants the figure still fits on one A4 page with its caption
    Hf = n * rh + 1.35; top, bot = 0.95, 0.4                  # inches above and below the rows
    fig = plt.figure(figsize=(FULL, Hf))
    ncol = len(sw_ops) + len(hy_ops) + 1
    box_ = lambda x0, w: [x0 / FULL, bot / Hf, w / FULL, (Hf - top - bot) / Hf]
    axb = fig.add_axes(box_(1.62, 0.95)); axh = fig.add_axes(box_(2.68, 0.168 * ncol), sharey=axb)
    axt = fig.add_axes(box_(2.72 + 0.168 * ncol, FULL - 2.74 - 0.168 * ncol), sharey=axb)
    ys = np.arange(n)[::-1]
    maxtot = max(V[nm]["epochs"] for k, nm in rows if k == "v")
    for y, (k, nm) in zip(ys, rows):
        if k == "h":
            axb.text(-0.02, y, FAMILY[nm], transform=axb.get_yaxis_transform(), ha="right", va="center", fontsize=6.6, fontweight="bold", color=INK)
            continue
        r = V[nm]
        lft = 0
        for val, col in ((r["hw_epochs"], C1), (r["hybrid_epochs"], C3), (r["sw_epochs"], C2)):
            axb.barh(y, val, left=lft, height=0.72, color=col, edgecolor="white", lw=0.5)
            lft += val
        axb.text(-0.02, y, label(nm), transform=axb.get_yaxis_transform(), ha="right", va="center", fontsize=6.2, color=INK2)
    axb.set_xlim(0, maxtot * 1.02); axb.set_ylim(-0.7, n - 0.3)
    axb.set_yticks([]); style(axb, grid="x"); axb.spines["left"].set_visible(False)
    axb.set_xlabel("compiler epochs (count)", fontsize=7)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=C1), Rectangle((0, 0), 1, 1, color=C3), Rectangle((0, 0), 1, 1, color=C2)],
               labels=["NPU (hardware) epochs", "hybrid epochs", "CPU (software) epochs"], loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1,
               fontsize=6.4, handlelength=1.0, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.3)
    # operators per epoch as a matrix of counts
    cols = sw_ops + [None] + hy_ops
    cm_sw = LinearSegmentedColormap.from_list("sw", ["#fde7dc", C2, "#a8431c"])
    cm_hy = LinearSegmentedColormap.from_list("hy", ["#ddf3ea", C3, "#11744f"])
    for y, (k, nm) in zip(ys, rows):
        if k == "h":
            continue
        r = V[nm]
        for x, op in enumerate(cols):
            if op is None:
                continue
            c = (r["sw_count"] if x < len(sw_ops) else r["hy_count"]).get(op, 0)
            if c:
                cmap = cm_sw if x < len(sw_ops) else cm_hy
                # colour level on a log scale of the count (floor 0.15, full colour from a count of 130)
                lvl = min(1.0, 0.15 + 0.85 * np.log1p(c) / np.log1p(130))
                col = cmap(lvl)
                axh.add_patch(Rectangle((x - 0.46, y - 0.4), 0.92, 0.8, fc=col, ec="none"))
                axh.text(x, y, str(c), ha="center", va="center", fontsize=5.6, color="white" if lvl > 0.45 else INK)
    axh.set_xlim(-0.6, len(cols) - 0.4)
    axh.set_xticks([i for i, o in enumerate(cols) if o]); axh.set_xticklabels([("Conv (int8)" if o == "Conv" else o.replace("(float)", " (float)")) for o in cols if o], rotation=90, fontsize=6.2)
    axh.xaxis.tick_top(); axh.tick_params(axis="x", length=0, pad=2); axh.tick_params(axis="y", left=False, labelleft=False)
    for s in axh.spines.values():
        s.set_visible(False)
    for y, (k, nm) in zip(ys, rows):
        if k == "h":
            axh.axhline(y, color=GRID, lw=0.6)
    axh.text((len(sw_ops) - 1) / 2, -1.0, "ops in CPU epochs", ha="center", va="top", fontsize=6.6, color=INK2)
    axh.text(len(sw_ops) + 1 + (len(hy_ops) - 1) / 2, -1.0, "ops in hybrid epochs", ha="center", va="top", fontsize=6.6, color=INK2)
    # time and mAP as a table
    axt.axis("off")
    axt.text(0.42, n - 0.4, "ms", fontsize=6.4, fontweight="bold", color=INK2, ha="right", va="bottom")
    axt.text(0.98, n - 0.4, "mAP\n50-95", fontsize=6.4, fontweight="bold", color=INK2, ha="right", va="bottom")
    for y, (k, nm) in zip(ys, rows):
        if k == "v":
            axt.text(0.42, y, fmt_ms(V[nm]["ms"]), fontsize=6.2, color=INK2, va="center", ha="right")
            axt.text(0.98, y, f"{V[nm]['mAP50-95']:.3f}", fontsize=6.2, color=INK2, va="center", ha="right")
    axt.set_xlim(0, 1)
    save(fig, "fig_neuralart_split")
    split = V.get("v8n_qdq_split", {})
    CAPTIONS["fig_neuralart_split"] = (
        f"How ST Edge AI Core 4.0.1 distributes each measured variant between the Neural-ART NPU and the Cortex-M55 CPU. Left: number of "
        f"compiler epochs (scheduled execution steps) that run purely on the NPU (hardware), on both units (hybrid) or purely on the CPU "
        f"(software); taken from the compiler report (variants/<name>/gen.log). Middle: which operator each CPU or hybrid epoch executes, "
        f"counted per variant ('(float)' marks operators kept in 32-bit float). Right: board latency per image and mAP50-95 for reference "
        f"(100 test images; for the IP102 rows, 100 IP102 test images). All rows are YOLOv8n at 256 x 256 unless stated otherwise. In the "
        f"integer variants only the end of the head runs on the CPU (e.g. split outputs: {split.get('sw_epochs', '?')} CPU epochs of "
        f"{split.get('epochs', '?')}). Keeping the box decoding or the whole head in float moves convolutions, sigmoids and multiplications to the "
        f"CPU and raises latency to {V['v8n_qdq_decodefloat']['ms']:.0f} ms and {V['v8n_qdq_headfloat']['ms']:,.0f} ms. Through TFLite, YOLO11n "
        f"places {V['y11n_tflite_pertensor']['sw_count'].get('Conv', 0)} integer convolutions on the CPU, and its output is unusable (mAP50-95 "
        f"{V['y11n_tflite_pertensor']['mAP50-95']:.3f}); through ONNX QDQ only {V['y11n_qdq_minmax']['sw_count'].get('Conv', 0)} remain there."
        + (f" With the cut head the network ends after the last head convolutions, so no CPU epoch is left "
           f"({V['v8n_cut_split_percentile_silu6']['sw_epochs']} of {V['v8n_cut_split_percentile_silu6']['epochs']} epochs); its latency is the "
           f"network alone, the float decoding outside the network is not included." if "v8n_cut_split_percentile_silu6" in V else "")
        if all(k in V for k in ("v8n_qdq_decodefloat", "v8n_qdq_headfloat", "y11n_tflite_pertensor", "y11n_qdq_minmax")) else
        "How ST Edge AI Core distributes each variant between NPU and CPU (compiler epochs and operators from gen.log).")


# ================================================================ 5 Accuracy against time
def fig_acc_latency(V):
    """board latency (ms) against mAP50-95: (a) all COCO variants on a logarithmic time axis, (b-j) one zoom panel
    per family with the other variants in grey. IP102 variants are left out because they use another test set."""
    F = fp32_ref()
    coco = {k: v for k, v in V.items() if fam(k) != "ip102"}
    X0, X1, Y0, Y1 = 17.5, 36.5, 0.175, 0.352   # zoom window of panels b-j: latency in ms, mAP50-95
    inr = lambda r: X0 <= r["ms"] <= X1 and Y0 <= r["mAP50-95"] <= Y1
    fig = plt.figure(figsize=(FULL, 8.4))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.15, 1, 1, 1], hspace=0.42, wspace=0.1)
    # (a) overview, logarithmic time axis
    ax = fig.add_subplot(gs[0, :]); style(ax, grid="both")
    ok = [k for k in coco if coco[k]["mAP50-95"] > 0.01]
    bad = [k for k in coco if coco[k]["mAP50-95"] <= 0.01]
    ax.scatter([coco[k]["ms"] for k in ok], [coco[k]["mAP50-95"] for k in ok], s=24, color=C1, edgecolor="white", lw=0.8, zorder=3,
               label="variant (COCO, 100 test images)")
    ax.scatter([coco[k]["ms"] for k in bad], [coco[k]["mAP50-95"] for k in bad], s=24, color=MUTED, marker="X", edgecolor="white", lw=0.5,
               zorder=3, label="failed on the board (mAP50-95 < 0.01)")
    ax.set_xscale("log"); ax.set_xlim(15, 8000); ax.set_ylim(-0.02, 0.37)
    ax.set_xticks([20, 30, 50, 100, 200, 500, 1000, 2000, 5000]); ax.set_xticklabels(["20", "30", "50", "100", "200", "500", "1,000", "2,000", "5,000"])
    ax.add_patch(Rectangle((X0, Y0), X1 - X0, Y1 - Y0, fc="none", ec=INK2, lw=0.7))
    ax.text(X1 * 1.04, Y0, "zoom: panels b-j", fontsize=6.4, color=INK2, va="bottom")
    if "yolov8n_256" in F:
        ax.axhline(F["yolov8n_256"]["mAP50-95"], color=MUTED, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.text(7600, F["yolov8n_256"]["mAP50-95"] + 0.006, "FP32 YOLOv8n 256 px (PC)", fontsize=6.3, color=INK2, ha="right", va="bottom")
    notes = {"v8n_qdq_decodefloat": ("decoding in FP32", (6, 6)), "y11n_qdq_decodefloat": ("YOLO11n, decoding in FP32", (8, -12)),
             "v8n_qdq_headfloat": ("whole head in FP32", (-6, -14))}
    for k, (t, off) in notes.items():
        if k in coco:
            ax.annotate(f"{t}\n{fmt_ms(coco[k]['ms'])} ms, {coco[k]['mAP50-95']:.3f}", (coco[k]["ms"], coco[k]["mAP50-95"]), xytext=off,
                        textcoords="offset points", fontsize=6.2, color=INK2, ha="right" if off[0] < 0 else "left", va="center")
    if bad:
        bs_ = sorted(bad, key=lambda k: coco[k]["ms"])
        ax.text(44, 0.0, "failed (mAP50-95 < 0.01):\n" + "; ".join(f"{('YOLO11n ' if fam(k) == 'y11n' else '') + SHORT.get(k, label(k))} {fmt_ms(coco[k]['ms'])} ms"
                                                              for k in bs_), fontsize=6.2, color=INK2, va="bottom", ha="left", linespacing=1.2)
    ax.set_xlabel("latency per image on the board (ms, log scale)"); ax.set_ylabel("mAP50-95")
    ax.set_title("(a) All variants measured on the board", fontsize=8)
    ax.legend(loc="center", bbox_to_anchor=(0.6, 0.45), fontsize=6.6, handletextpad=0.2)
    # (b-j) one family per panel, the others in grey
    fams = ["tflite", "qdq", "head", "calib", "weights", "act", "res", "cut", "y11n"]
    letters = "bcdefghij"
    shared = None
    for i, f in enumerate(fams):
        ax = fig.add_subplot(gs[1 + i // 3, i % 3], sharex=shared, sharey=shared); shared = shared or ax
        style(ax, grid="both")
        ctx = [k for k in coco if fam(k) != f and inr(coco[k])]
        mine = [k for k in coco if fam(k) == f]
        ax.scatter([coco[k]["ms"] for k in ctx], [coco[k]["mAP50-95"] for k in ctx], s=9, color=CTX, lw=0, zorder=2)
        ins = [k for k in mine if inr(coco[k])]
        ax.scatter([coco[k]["ms"] for k in ins], [coco[k]["mAP50-95"] for k in ins], s=22, color=C1, edgecolor="white", lw=0.7, zorder=3)
        refs = {"res": [("yolov8n_192", "FP32 192"), ("yolov8n_256", "FP32 256"), ("yolov8n_320", "FP32 320")],
                "cut": [("yolov8n_256", "FP32 256"), ("yolov8n_320", "FP32 320")],
                "y11n": [("yolo11n_256", "FP32 YOLO11n")]}.get(f, [("yolov8n_256", "FP32")])
        for key, t in refs:
            if key in F:
                v = F[key]["mAP50-95"]
                ax.axhline(v, color=MUTED, lw=0.7, ls=(0, (4, 2)), zorder=1)
                ax.text(X1 - 0.3, v + 0.003, t, fontsize=5.6, color=INK2, ha="right", va="bottom")
        if ins:                                            # label the best variant of the family directly
            best = max(ins, key=lambda k: coco[k]["mAP50-95"])
            if f == "res":
                for k in ins:
                    if "minmax" in k:
                        left = coco[k]["ms"] > 27
                        ax.annotate(label(k).split(",")[0], (coco[k]["ms"], coco[k]["mAP50-95"]), xytext=(-6 if left else 6, -2), textcoords="offset points",
                                    fontsize=5.8, color=INK2, ha="right" if left else "left", va="center")
            elif f == "cut":                               # few points close together: every label gets a leader line to its point
                spots = {"v8n_320_cut_split_minmax": (26.5, 0.331), "v8n_320_cut_split_percentile_silu6": (18.2, 0.317),
                         "v8n_cut_split_percentile_silu6_ec": (18.2, 0.300), "v8n_cut_split_percentile_silu6": (21.2, 0.268)}
                for k in ins:
                    ax.annotate(SHORT.get(k, label(k)), (coco[k]["ms"], coco[k]["mAP50-95"]), xytext=spots.get(k, (coco[k]["ms"] + 0.6, coco[k]["mAP50-95"] - 0.012)),
                                textcoords="data", fontsize=5.8, color=INK2, ha="left", va="center",
                                arrowprops=dict(arrowstyle="-", lw=0.5, color=INK2, shrinkA=1, shrinkB=3, relpos=(0.0, 0.5)))
            else:
                ax.annotate(f"best {coco[best]['mAP50-95']:.3f}", (coco[best]["ms"], coco[best]["mAP50-95"]), xytext=(-5, 4),
                            textcoords="offset points", fontsize=5.8, color=INK2, ha="right", va="bottom")
        off = [k for k in mine if not inr(coco[k])]
        if off:
            txt = "\n".join(f"{SHORT.get(k, label(k))}: {fmt_ms(coco[k]['ms'])} ms, {coco[k]['mAP50-95']:.3f}" for k in off)
            ax.text(X0 + 0.4, Y0 + 0.004, "off-scale:\n" + txt, fontsize=5.3, color=INK2, va="bottom", ha="left", linespacing=1.15)
        ax.set_title(f"({letters[i]}) {FAM_SHORT[f]}", fontsize=7)
        ax.set_xlim(X0, X1); ax.set_ylim(Y0, Y1)
        if i % 3:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.set_ylabel("mAP50-95")
        if i // 3 == 2:
            ax.set_xlabel("latency (ms)")
        else:
            plt.setp(ax.get_xticklabels(), visible=False)
        ax.set_xticks([20, 25, 30, 35]); ax.set_yticks([0.2, 0.25, 0.3, 0.35])
    save(fig, "fig_acc_latency")
    n_ok = len(ok)
    CAPTIONS["fig_acc_latency"] = (
        f"Board latency per image against accuracy (mAP50-95) for all {len(coco)} variants measured on the NUCLEO-N657X0-Q with the COCO test set "
        f"(100 images, COCO val2017 300-399; IP102 variants use another test set and are not shown). (a) Overview on a logarithmic time axis: "
        f"variants that keep float operations on the CPU are slower by a factor of {coco['v8n_qdq_decodefloat']['ms'] / coco['v8n_qdq_minmax']['ms']:.1f} "
        f"(float decoding) to {coco['v8n_qdq_headfloat']['ms'] / coco['v8n_qdq_minmax']['ms']:.0f} (whole head in float) than the integer QDQ model "
        f"({coco['v8n_qdq_minmax']['ms']:.1f} ms); "
        f"{len(bad)} variants return no usable detections (crosses). (b-j) Zoom into the box marked in (a), one family per panel (blue), all other "
        f"variants in grey for orientation; the best value of each family is labelled, and variants outside the zoom window are listed as "
        f"'off-scale'. Dashed lines: FP32 accuracy of the same model on the same 100 images, computed on the PC (results/fp32_reference.json). "
        + (f"(i) Cut head: the network ends after the last head convolutions and the decoding runs in float outside the network; the plotted latency "
           f"is the network alone, without that decoding ({coco['v8n_cut_split_percentile_silu6']['ms']:.1f} ms at 256 px against "
           f"{coco['v8n_split_percentile_silu6']['ms']:.1f} ms for the same recipe without the cut). " if all(
               k in coco for k in ("v8n_cut_split_percentile_silu6", "v8n_split_percentile_silu6")) else "") +
        
        f"Unless stated otherwise, all variants are YOLOv8n at 256 x 256. Latency is the mean of 100 inferences as reported by the board; mAP from "
        f"variants/*/result.json. With 100 images, differences below about one point mAP50-95 are within noise (see fig_calibration).")


# ================================================================ 6 Input size
def fig_resolution(V):
    """mAP50-95 (FP32 on the PC, INT8 on the board) and board latency in ms of YOLOv8n at 192, 256 and 320 px input"""
    F = fp32_ref()
    S = [192, 256, 320]
    vm = {192: "v8n_192_qdq_minmax", 256: "v8n_qdq_minmax", 320: "v8n_320_qdq_minmax"}
    vs = {192: "v8n_192_qdq_split", 256: "v8n_qdq_split", 320: "v8n_320_qdq_split"}
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.5), gridspec_kw={"wspace": 0.32})
    ax = axs[0]; style(ax)
    fp = [F.get(f"yolov8n_{s}", {}).get("mAP50-95") for s in S]
    series = [("FP32 (PC)", fp, INK2, "s"), ("INT8 board, MinMax", [V.get(vm[s], {}).get("mAP50-95") for s in S], C1, "o"),
              ("INT8 board, split outputs", [V.get(vs[s], {}).get("mAP50-95") for s in S], C2, "o")]
    for nm, ys, col, mk in series:
        ok = [(s, y) for s, y in zip(S, ys) if y is not None]
        ax.plot([a for a, _ in ok], [b for _, b in ok], marker=mk, color=col, ms=4.5, mec="white", mew=0.7, label=nm)
    for s, y in zip(S, fp):
        if y is not None:
            ax.text(s, y + 0.006, f"{y:.3f}", fontsize=6.2, ha="center", va="bottom", color=INK2)
    for s in S:
        if vm[s] in V:
            ax.text(s, V[vm[s]]["mAP50-95"] - 0.008, f"{V[vm[s]]['mAP50-95']:.3f}", fontsize=6.2, ha="center", va="top", color=INK2)
    ax.set_xticks(S); ax.set_xlabel("input size (px, square)"); ax.set_ylabel("mAP50-95"); ax.set_ylim(0.15, 0.37); ax.set_xlim(180, 332)
    ax.legend(loc="upper left", fontsize=6.6, handlelength=1.6)
    ax.set_title("(a) Accuracy: INT8 on the board vs FP32", fontsize=8)
    ax = axs[1]; style(ax)
    for nm, d, col in (("INT8 board, MinMax", vm, C1), ("INT8 board, split outputs", vs, C2)):
        ok = [(s, V[d[s]]["ms"]) for s in S if d[s] in V]
        ax.plot([a for a, _ in ok], [b for _, b in ok], marker="o", color=col, ms=4.5, mec="white", mew=0.7, label=nm)
    for s in S:
        if vm[s] in V:
            ax.text(s, V[vm[s]]["ms"] - 1.4, f"{V[vm[s]]['ms']:.1f}", fontsize=6.2, ha="center", va="top", color=INK2)
    ax.set_xticks(S); ax.set_xlabel("input size (px, square)"); ax.set_ylabel("latency per image (ms)"); ax.set_ylim(0, 40); ax.set_xlim(180, 332)
    ax.legend(loc="upper left", fontsize=6.6, handlelength=1.6)
    ax.set_title("(b) Latency on the board", fontsize=8)
    save(fig, "fig_resolution")
    g = lambda d, s, k: V[d[s]][k] if d[s] in V else float("nan")
    CAPTIONS["fig_resolution"] = (
        f"Effect of the input size on YOLOv8n (official COCO weights, trained at 640 px; only the export size changes). (a) mAP50-95 on the same "
        f"100 COCO test images: FP32 on the PC (results/fp32_reference.json) and INT8 on the board for two exports (MinMax calibration with the joint "
        f"output, and split outputs); labels give the FP32 and the INT8 MinMax values. (b) Mean board latency per image. Going from 256 to 320 px "
        f"adds {100 * (g(vm, 320, 'mAP50-95') - g(vm, 256, 'mAP50-95')):.1f} points mAP50-95 for {g(vm, 320, 'ms') - g(vm, 256, 'ms'):.1f} ms; going down to "
        f"192 px saves {g(vm, 256, 'ms') - g(vm, 192, 'ms'):.1f} ms and costs {100 * (g(vm, 256, 'mAP50-95') - g(vm, 192, 'mAP50-95')):.1f} points. The INT8 "
        f"loss against FP32 stays between {min(100 * (fp[i] - g(vm, s, 'mAP50-95')) for i, s in enumerate(S)):.1f} and "
        f"{max(100 * (fp[i] - g(vm, s, 'mAP50-95')) for i, s in enumerate(S)):.1f} points at every size. Part of the gain at larger sizes comes from "
        f"being closer to the training size.")


def fig_memory_resolution(V):
    """weights in flash (MB = 10^6 bytes) and activation buffer in RAM (KiB) of YOLOv8n per input size and of YOLO11n at 256 px"""
    cats = [("v8n_192_qdq_minmax", "YOLOv8n\n192 px"), ("v8n_qdq_minmax", "YOLOv8n\n256 px"), ("v8n_320_qdq_minmax", "YOLOv8n\n320 px"),
            ("y11n_qdq_minmax", "YOLO11n\n256 px")]
    cats = [(k, t) for k, t in cats if k in V]
    xs = [0, 1, 2, 3.4][:len(cats)]   # wider gap before YOLO11n: it is another model, not a fourth input size
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.45), gridspec_kw={"wspace": 0.34})
    for ax, key, scale, unit, col, title in (
            (axs[0], "flash_weights", 1e6, "weights in flash (MB)", C1, "(a) Model size: weights and constants"),
            (axs[1], "ram_activations", 1024, "activation buffer in RAM (KiB)", C2, "(b) Activation memory")):
        style(ax)
        vals = [V[k][key] / scale for k, _ in cats]
        ax.bar(xs, vals, width=0.55, color=col, lw=0)
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v:.2f}" if scale == 1e6 else f"{v:.0f}", ha="center", va="bottom", fontsize=6.6, color=INK)
        ax.set_xticks(xs); ax.set_xticklabels([t for _, t in cats], fontsize=6.8)
        ax.set_ylabel(unit); ax.set_title(title, fontsize=8); ax.set_ylim(0, max(vals) * 1.15)
        ax.tick_params(axis="x", length=0)
    save(fig, "fig_memory_resolution")
    r = {k: V[k] for k, _ in cats}
    a192, a256, a320 = (r[k]["ram_activations"] / 1024 for k in ("v8n_192_qdq_minmax", "v8n_qdq_minmax", "v8n_320_qdq_minmax"))
    fls = [r[k]["flash_weights"] / 1e6 for k in ("v8n_192_qdq_minmax", "v8n_qdq_minmax", "v8n_320_qdq_minmax")]
    CAPTIONS["fig_memory_resolution"] = (
        f"Memory reported by ST Edge AI Core 4.0.1 for the board variants (st_ai_output/network_c_info.json, field memory_footprint). (a) Weights "
        f"and other constants, stored in the external NOR flash; MB = 10^6 bytes. (b) Activation buffer, i.e. the on-chip RAM the compiler reserves "
        f"for intermediate tensors of one inference; KiB = 1024 bytes. Variants: INT8 QDQ, MinMax calibration, joint output. The weights do not "
        f"depend on the input size ({min(fls):.2f}-{max(fls):.2f} MB for YOLOv8n), while the activation buffer grows with it: {a192:.0f} KiB at 192 px, {a256:.0f} KiB at "
        f"256 px and {a320:.0f} KiB at 320 px (x{a256 / a192:.2f} and x{a320 / a256:.2f}, against x{(256 / 192) ** 2:.2f} and x{(320 / 256) ** 2:.2f} more "
        f"pixels). YOLO11n has fewer weights than YOLOv8n ({r['y11n_qdq_minmax']['flash_weights'] / 1e6:.2f} vs "
        f"{r['v8n_qdq_minmax']['flash_weights'] / 1e6:.2f} MB) but needs more activation memory ({r['y11n_qdq_minmax']['ram_activations'] / 1024:.0f} vs "
        f"{a256:.0f} KiB). With box decoding in float, YOLOv8n needs {V['v8n_qdq_decodefloat']['ram_activations'] / 1024:.0f} KiB of activations "
        f"(fig_neuralart_split)."
        if len(cats) == 4 and "v8n_qdq_decodefloat" in V else "Flash (weights) and RAM (activations) per input size.")


# ================================================================ 7 Error decomposition
def _kind(t):
    """kind of an activation tensor (same rules as board-benchmark/tools/nbhelp.py)"""
    if t == "images":
        return "input image"
    if "/conv/Conv" in t or re.search(r"cv[23]\.\d/cv[23]\.\d\.2/Conv", t):
        return "conv output before SiLU"
    if "/act/Mul" in t:
        return "SiLU output"
    if "Concat" in t:
        return "Concat output"
    if "Slice" in t:
        return "Slice output"
    return "other"


def _stage(t):
    """network part of an activation tensor from its YOLOv8n layer index: stem, backbone, neck or head.
    Tensors without a layer index in their name (the input image) count as stem."""
    m = re.match(r"/model\.(\d+)", t); i = int(m.group(1)) if m else -1
    return "stem (layers 0-2)" if i <= 2 else "backbone (3-9)" if i <= 9 else "neck (10-21)" if i <= 21 else "head (22)"


def fig_error_decomposition():
    """(a) mAP50-95 loss when only the weights, only the activations or both are quantized; (b, c) share of the output
    error by tensor type and by network part. Both for MinMax and for Percentile + SiLU bound, from results/*decompose*.json."""
    D = {t: rj(f"yolov8n_256_split_decompose_{t}.json") for t in ("MinMax", "PercentileSilu6")}
    D = {k: v for k, v in D.items() if v}
    names = {"MinMax": "MinMax", "PercentileSilu6": "Percentile + SiLU bound"}
    cols = {"MinMax": C1, "PercentileSilu6": C2}
    fig = plt.figure(figsize=(FULL, 2.45))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.9], wspace=1.05, left=0.2, right=0.99, top=0.8, bottom=0.17)
    ax = fig.add_subplot(gs[0]); style(ax, grid="x")
    stages = ["W8A32", "W32A8", "W8A8"]; slab = ["weights only\n(W8A32)", "activations only\n(W32A8)", "both = INT8\n(W8A8)"]
    h = 0.36; ys = np.arange(3)[::-1]
    for j, (t, d) in enumerate(D.items()):
        ref = d["stages"]["FP32"]["mAP50-95"]
        vals = [(ref - d["stages"][s]["mAP50-95"]) * 100 for s in stages]
        yy = ys + (0.5 - j) * h
        ax.barh(yy, vals, height=h * 0.92, color=cols[t], lw=0, label=names[t])
        for y, v in zip(yy, vals):
            ax.text(v + 0.06, y, f"{v:.1f}", va="center", fontsize=6, color=INK)
    ax.set_yticks(ys); ax.set_yticklabels(slab, fontsize=6.6); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("mAP50-95 loss vs FP32 (points)")
    ax.set_title("(a) What is quantized", fontsize=8)
    ax.set_xlim(0, 4.0)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, color=cols[t]) for t in D], labels=[f"calibration: {names[t]}" for t in D],
               loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), fontsize=6.8, handlelength=1.0)
    sh = {}
    cs = rj("yolov8n_256_calib_select_report.json")
    spread = (f"standard deviation {cs['random_std'] * 100:.1f} points for five MinMax calibrations with different random sets of "
              f"{cs['budget']} images" if cs else "about 0.4 points")
    for k, (by, fn, title) in enumerate((("kind", _kind, "(b) Error share by tensor type"), ("stage", _stage, "(c) Error share by location"))):
        ax = fig.add_subplot(gs[k + 1]); style(ax, grid="x")
        shares = {}
        for t, d in D.items():
            c = {}
            for e in d["activations"]:
                c[fn(e["tensor"])] = c.get(fn(e["tensor"]), 0) + e["box"] + e["cls"]
            tot = sum(c.values()); shares[t] = {kk: v / tot * 100 for kk, v in c.items()}
        for t in shares:
            sh.setdefault(t, {})[by] = shares[t]
        # categories sorted by their share for Percentile + SiLU bound (the first calibration if that file is missing), largest first
        cats = sorted({c for s in shares.values() for c in s}, key=lambda c: -shares.get("PercentileSilu6", shares[list(shares)[0]]).get(c, 0))
        if by == "stage":
            cats = [c for c in ["stem (layers 0-2)", "backbone (3-9)", "neck (10-21)", "head (22)"] if c in cats]
        ys = np.arange(len(cats))[::-1]
        h = 0.36
        for j, t in enumerate(shares):
            vals = [shares[t].get(c, 0) for c in cats]
            yy = ys + (0.5 - j) * h
            ax.barh(yy, vals, height=h * 0.92, color=cols[t], lw=0)
            for y, v in zip(yy, vals):
                ax.text(v + 0.8, y, f"{v:.0f}", va="center", fontsize=6, color=INK)
        ax.set_yticks(ys); ax.set_yticklabels(cats, fontsize=6.6); ax.tick_params(axis="y", length=0)
        ax.set_xlabel("share of summed output error (%)"); ax.set_title(title, fontsize=8)
        ax.set_xlim(0, max(max(s.values()) for s in shares.values()) * 1.2)
    save(fig, "fig_error_decomposition")
    d0 = D.get("MinMax"); d1 = D.get("PercentileSilu6")
    st = lambda d, s: d["stages"][s]["mAP50-95"]
    CAPTIONS["fig_error_decomposition"] = (
        f"Where the INT8 loss of YOLOv8n (256 px, split outputs) comes from, measured on the PC with ONNX Runtime on 200 held-out COCO images "
        f"(val2017 565-764; tools/decompose.py, results/yolov8n_256_split_decompose_*.json). FP32 reaches {st(d0, 'FP32'):.3f}. (a) Loss when only the "
        f"weights are rounded to INT8 (W8A32), only the activations (W32A8), or both (W8A8, the deployed model), for MinMax calibration and for "
        f"Percentile calibration with the SiLU-aware lower bound. Weights alone cost {100 * (st(d0, 'FP32') - st(d0, 'W8A32')):.1f} points; almost the "
        f"whole loss comes from the activations. With Percentile + SiLU bound the activation-only loss is larger than the loss of the full INT8 model "
        f"({100 * (st(d1, 'FP32') - st(d1, 'W32A8')):.1f} vs {100 * (st(d1, 'FP32') - st(d1, 'W8A8')):.1f} points); the difference is close to the "
        f"spread between repeated calibrations ({spread}). (b, c) Each of the {len(d0['activations'])} activation tensors is quantized alone and the relative RMS "
        f"deviation of the box and class outputs from FP32 is measured ({d0['n_rank']} images for MinMax, {d1['n_rank']} for Percentile + SiLU bound); "
        f"bars show how this summed error splits by tensor type and by network part (same grouping as Notebook 04). With the SiLU bound the share "
        f"of convolution outputs before SiLU drops from {sh['MinMax']['kind'].get('conv output before SiLU', 0):.0f} % to "
        f"{sh['PercentileSilu6']['kind'].get('conv output before SiLU', 0):.0f} % and the share of the stem from {sh['MinMax']['stage'].get('stem (layers 0-2)', 0):.0f} % "
        f"to {sh['PercentileSilu6']['stage'].get('stem (layers 0-2)', 0):.0f} %; afterwards no single tensor type or location dominates."
        if d0 and d1 else "Error decomposition (data incomplete).")


# ================================================================ 8 Calibration with bootstrap
CALIB_ROWS = ["v8n_qdq_split", "v8n_split_div96", "v8n_split_entropy", "v8n_split_percentile", "v8n_split_taac", "v8n_split_minmax_silu6",
              "v8n_split_percentile_silu6", "v8n_dsplit_percentile", "v8n_dsplit_percentile_silu6_sig8", "v8n_dsplit_percentile_silu6_sig6"]
CALIB_PC = {"v8n_qdq_split": "minmax", "v8n_split_div96": "div96", "v8n_split_entropy": "entropy", "v8n_split_percentile": "percentile",
            "v8n_split_taac": "taac", "v8n_split_minmax_silu6": "minmax_silu6", "v8n_split_percentile_silu6": "percentile_silu6",
            "v8n_dsplit_percentile": "d_percentile", "v8n_dsplit_percentile_silu6_sig8": "d_percentile_silu6_sig8",
            "v8n_dsplit_percentile_silu6_sig6": "d_percentile_silu6_sig6"}


def board_bootstrap(names, base, R=400, seed=0):
    """Bootstrap over the 100 board test images with the procedure of tools/bootstrap.py: the same image indices for all variants in
    each draw. Returns per variant the 95 % interval of mAP50-95 and of the paired difference to the baseline. Cached in CACHE."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cf = CACHE / "bootstrap_board.json"
    key = {n: os.path.getmtime(VAR / n / "board.npz") for n in names}   # cache key: a new board measurement changes the file time and triggers a recomputation
    if cf.exists():
        c = json.loads(cf.read_text())
        if c.get("key") == key and c.get("R") == R and c.get("base") == base:
            return c["res"]
    sys.path.insert(0, str(TOOLS))
    import torch
    torch.set_num_threads(1)
    import bootstrap as B
    gts = np.load(WORK / "eval_gt_256.npy", allow_pickle=True)
    items = {}
    for n in names:
        nimg = len(np.load(VAR / n / "board.npz")["out0"])
        items[n] = B.per_image(str(VAR / n / "board.npz"), 256, gts[:nimg])
    N = min(len(v) for v in items.values())
    rng = np.random.default_rng(seed)
    draws = {n: [] for n in names}
    for _ in range(R):
        idx = rng.integers(0, N, N)
        for n in names:
            draws[n].append(B.mAP(items[n], idx))
    res = {}
    for n in names:
        a = np.array(draws[n]); d = a - np.array(draws[base])
        res[n] = {"full": B.mAP(items[n], range(N)), "lo": float(np.percentile(a, 2.5)), "hi": float(np.percentile(a, 97.5)),
                  "diff": B.mAP(items[n], range(N)) - B.mAP(items[base], range(N)), "dlo": float(np.percentile(d, 2.5)),
                  "dhi": float(np.percentile(d, 97.5)), "n": N}
    cf.write_text(json.dumps({"key": key, "R": R, "base": base, "seed": seed, "res": res}, indent=1))
    return res


def fig_calibration(V):
    """calibration variants on the board: (a) mAP50-95 with 95 % bootstrap interval, (b) difference to the MinMax
    baseline on the board (paired bootstrap) and on the PC"""
    F = fp32_ref()
    rows = [n for n in CALIB_ROWS if n in V]
    base = "v8n_qdq_split"
    print("  bootstrap (about 1 min the first time) ...")
    bs = board_bootstrap(rows, base)
    pc = (rj("pc_results.json") or {}).get("results", {})
    large = {c["a"]: c for c in (rj("large_eval.json") or {}).get("comparisons", []) if c["b"] == base and c["set"] == "A"}
    n_large = next(iter(large.values()))["n"] if large else 0
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 3.0), sharey=True, gridspec_kw={"wspace": 0.08, "width_ratios": [1, 1.1]})
    ys = np.arange(len(rows))[::-1]
    ax = axs[0]; style(ax, grid="x")
    for y, n in zip(ys, rows):
        b = bs[n]
        ax.plot([b["lo"], b["hi"]], [y, y], color=C1, lw=1.2, alpha=0.55, solid_capstyle="butt")
        ax.plot(V[n]["mAP50-95"], y, "o", color=C1, ms=4.6, mec="white", mew=0.8, zorder=3)
        ax.text(b["lo"] - 0.002, y, f"{V[n]['mAP50-95']:.3f}", va="center", ha="right", fontsize=6.2, color=INK)
    if "yolov8n_256" in F:
        ax.axvline(F["yolov8n_256"]["mAP50-95"], color=MUTED, lw=0.8, ls=(0, (4, 2)))
        ax.text(F["yolov8n_256"]["mAP50-95"] - 0.001, len(rows) - 0.45, "FP32 (PC)", fontsize=6.2, color=INK2, ha="right", va="center")
    ax.set_yticks(ys); ax.set_yticklabels([label(n) if n != base else "MinMax (baseline)" for n in rows], fontsize=6.7)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("mAP50-95 on the board (95 % bootstrap interval)")
    ax.set_title("(a) Board accuracy, 100 test images", fontsize=8)
    ax.set_xlim(0.19, 0.34); ax.set_ylim(-0.6, len(rows) - 0.2)
    ax = axs[1]; style(ax, grid="x")
    ax.axvline(0, color=AXIS, lw=0.8)
    for y, n in zip(ys, rows):
        b = bs[n]
        if n != base:
            conf = b["dlo"] > 0 or b["dhi"] < 0
            ax.plot([b["dlo"] * 100, b["dhi"] * 100], [y + 0.12, y + 0.12], color=C1, lw=1.2, alpha=0.55, solid_capstyle="butt")
            ax.plot(b["diff"] * 100, y + 0.12, "o", color=C1 if conf else "white", ms=4.6, mec=C1, mew=1.0, zorder=3)
        k = CALIB_PC.get(n)
        if n in large:                                     # PC, 4436 images: paired bootstrap interval from tools/pceval_large.py
            m = large[n]["mAP50-95"]
            ax.plot([m["lo"] * 100, m["hi"] * 100], [y - 0.16, y - 0.16], color=C2, lw=1.2, alpha=0.6, solid_capstyle="butt")
            ax.plot(m["diff"] * 100, y - 0.16, "D", color=C2 if m["significant"] else "white", ms=3.6, mec=C2 if not m["significant"] else "white",
                    mew=0.6, zorder=3)
        elif k in pc and n != base and not large:   # without large_eval.json: single PC value from pc_results.json, no interval
            d = (pc[k]["mAP50-95"] - pc["minmax"]["mAP50-95"]) * 100
            ax.plot(d, y - 0.16, "D", color=C2, ms=3.6, mec="white", mew=0.6, zorder=3)
    ax.set_xlabel("difference to MinMax baseline (points mAP50-95)")
    ax.set_title("(b) Gain over MinMax: board (paired) and PC", fontsize=8)
    hd = [Line2D([], [], marker="o", color=C1, ms=4.6, mec="white", lw=1.2, alpha=0.55, label="board: 95 % interval excludes 0"),
          Line2D([], [], marker="o", color=C1, mfc="white", ms=4.6, mec=C1, lw=1.2, alpha=0.55, label="board: includes 0"),
          Line2D([], [], marker="D", color=C2, ms=3.6, mec="white", lw=1.2 if large else 0,
                 label=f"PC: {n_large:,} other images, 95 % interval" if large else "PC: 200 other images, no interval")]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.62, 0.0), ncol=3, fontsize=6.4, handletextpad=0.3, columnspacing=1.2)
    save(fig, "fig_calibration")
    # cross-check against results/bootstrap.json of the repository (console only)
    for e in rj("bootstrap.json") or []:
        if e["a"] in bs and e["b"] == base:
            print(f"  check {e['a']}: results/bootstrap.json {e['diff']:+.4f} [{e['lo']:+.4f}, {e['hi']:+.4f}]  here {bs[e['a']]['diff']:+.4f} "
                  f"[{bs[e['a']]['dlo']:+.4f}, {bs[e['a']]['dhi']:+.4f}]")
    conf = [label(n) for n in rows if n != base and (bs[n]["dlo"] > 0 or bs[n]["dhi"] < 0)]
    CAPTIONS["fig_calibration"] = (
        f"Calibration methods and range bounds for YOLOv8n at 256 px with split outputs, all measured on the board. (a) mAP50-95 on the 100 COCO test "
        f"images with a 95 % bootstrap interval (400 resamples of the test images, same procedure as tools/bootstrap.py, recomputed from "
        f"variants/<name>/board.npz); dashed line: FP32 on the same images (PC). (b) Difference to the MinMax baseline: blue = board, paired bootstrap "
        f"(the same resampled images for both variants, which removes most of the image-to-image spread; filled if the 95 % interval excludes zero); "
        + (f"orange = the same quantized models evaluated with ONNX Runtime on {n_large:,} other COCO val2017 images (results/large_eval.json, paired "
           f"bootstrap with 1000 resamples; filled if the 95 % interval excludes zero). " if large else
           f"orange = the same quantized models evaluated with ONNX Runtime on 200 different held-out COCO images (val2017 565-764, "
           f"results/pc_results.json; no interval available). ") +
        f"'SiLU bound' clips the calibrated range of convolution outputs that feed only SiLU at -6; the 'decoupled head' never "
        f"joins box and class values in one tensor, so each gets its own range, and the 'Sigmoid bound' clips class logits at -8 or -6. MinMax uses 300 "
        f"calibration images, Percentile (99.999th percentile) and Entropy 100, '96 selected images' a subset chosen by clustering. Confirmed gains on "
        f"the board (interval excludes zero): {', '.join(conf) if conf else 'none'}. "
        + (f"Confirmed gains on the {n_large:,} PC images: {', '.join(label(n) for n in rows if n in large and large[n]['mAP50-95']['significant']) or 'none'}. "
           if large else "") +
        f"Latency and memory hardly change between these variants "
        f"({min(V[n]['ms'] for n in rows):.1f}-{max(V[n]['ms'] for n in rows):.1f} ms, {min(V[n]['flash_weights'] for n in rows) / 1e6:.2f}-"
        f"{max(V[n]['flash_weights'] for n in rows) / 1e6:.2f} MB, {min(V[n]['ram_activations'] for n in rows) / 1024:.0f}-"
        f"{max(V[n]['ram_activations'] for n in rows) / 1024:.0f} KiB).")


# ================================================================ 9 Weight methods after quantization
def fig_finetune_after_quant(V):
    """dumbbell chart: mAP50-95 of the PTQ baseline and after a weight method, (a) on the PC with 200 images,
    (b) on the board with 100 images. Rows whose results are missing are left out."""
    F = fp32_ref()
    R = (rj("pc_results.json") or {}).get("results", {})
    pcrows = [("Own bias correction", "minmax", "bc_own", "MinMax"),
              ("Quark CLE", "quark_base", "quark_cle", "MinMax (Quark)"), ("Quark bias correction", "quark_base", "quark_bc", "MinMax (Quark)"),
              ("Quark AdaRound", "quark_base", "quark_adaround", "MinMax (Quark)"), ("Quark AdaQuant", "quark_base", "quark_adaquant", "MinMax (Quark)"),
              ("BRECQ", "minmax", "brecq_minmax", "MinMax"), ("QAT, all layers", "minmax", "qatall_minmax", "MinMax"),
              ("QAT, 16 layers", "minmax", "qattop16_minmax", "MinMax"),
              ("BRECQ", "percentile", "brecq_percentile", "Percentile"), ("QAT, all layers", "percentile", "qatall_percentile", "Percentile"),
              ("QAT, 16 layers", "percentile", "qattop16_percentile", "Percentile"),
              ("Quark AdaQuant", "minmax_silu6", "quark_adaquant_silu6", "MinMax + SiLU bound"),
              ("BRECQ", "percentile_silu6", "brecq_percentile_silu6", "Percentile + SiLU bound"),
              ("QAT, all layers", "percentile_silu6", "qatall_percentile_silu6", "Percentile + SiLU bound"),
              ("QAT, 16 layers", "percentile_silu6", "qattop16_percentile_silu6", "Percentile + SiLU bound")]
    pcrows = [r for r in pcrows if r[1] in R and r[2] in R]
    qa = rj("yolov8n_256_split_qatall.json") or {}
    qat_it, qat_n = qa.get("iters", "?"), len(qa.get("trainable", []))
    brows = [("AdaQuant (Quark) + SiLU bound", "v8n_split_minmax_silu6", "v8n_split_quark_adaquant_silu6", "MinMax + SiLU bound"),
             ("QAT, 16 layers", "v8n_split_percentile", "v8n_split_qattop16_percentile", "Percentile"),
             ("BRECQ", "v8n_split_percentile_silu6", "v8n_split_brecq_percentile_silu6", "Percentile + SiLU bound")]
    brows = [r for r in brows if r[1] in V and r[2] in V]
    # figure height follows the number of rows (0.19 in per row), so the row spacing stays the same when rows are missing
    fig, axs = plt.subplots(2, 1, figsize=(FULL, 0.19 * (len(pcrows) + len(brows)) + 1.75), sharex=True,
                            gridspec_kw={"hspace": 0.32, "height_ratios": [len(pcrows) + 0.8, len(brows) + 0.8], "left": 0.36, "right": 0.9})
    def dumbbell(ax, rows, get, ref, reflab, title):
        """one panel: per row the baseline (open circle) and the method (blue) joined by a line, the change in points
        at the right. get(key) returns the mAP50-95 of a result; ref is drawn as dashed line with the label reflab."""
        style(ax, grid="x")
        ys = np.arange(len(rows))[::-1]
        for y, (nm, b, m, grp) in zip(ys, rows):
            vb, vm_ = get(b), get(m)
            ax.plot([vb, vm_], [y, y], color=AXIS, lw=1.2, zorder=1)
            ax.plot(vb, y, "o", ms=4.4, mfc="white", mec=INK2, mew=0.9, zorder=2)
            ax.plot(vm_, y, "o", ms=4.6, color=C1, mec="white", mew=0.7, zorder=3)
            ax.text(1.015, y, f"{100 * (vm_ - vb):+.1f}", fontsize=6.4, va="center", ha="left", color=INK, transform=ax.get_yaxis_transform())
        ax.set_yticks(ys); ax.set_yticklabels([f"{r[0]}  ·  {r[3]}" for r in rows], fontsize=6.5); ax.tick_params(axis="y", length=0)
        ax.axvline(ref, color=MUTED, lw=0.8, ls=(0, (4, 2)))
        ax.text(ref + 0.0006, -0.45, reflab, fontsize=6.2, color=INK2, ha="left", va="bottom")
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_title(title, fontsize=8)
        ax.text(1.015, len(rows) - 0.45, "change\n(points)", fontsize=6.2, ha="left", va="bottom", color=INK2, fontweight="bold",
                transform=ax.get_yaxis_transform())
    if pcrows:
        dumbbell(axs[0], pcrows, lambda k: R[k]["mAP50-95"], R["fp32"]["mAP50-95"], "FP32 (PC set)", "(a) PC, ONNX Runtime, 200 held-out images")
    if brows:
        dumbbell(axs[1], brows, lambda k: V[k]["mAP50-95"], F["yolov8n_256"]["mAP50-95"], "FP32 (board set, PC)", "(b) Board, 100 test images")
    axs[1].set_xlabel("mAP50-95"); axs[1].set_xlim(0.25, 0.325)
    hd = [Line2D([], [], marker="o", mfc="white", mec=INK2, lw=0, ms=4.4, label="PTQ only (baseline)"),
          Line2D([], [], marker="o", color=C1, mec="white", lw=0, ms=4.6, label="with weight optimisation")]
    axs[0].legend(handles=hd, loc="lower left", bbox_to_anchor=(0.0, 1.06), ncol=2, fontsize=6.6, borderaxespad=0)
    save(fig, "fig_finetune_after_quant")
    CAPTIONS["fig_finetune_after_quant"] = (
        "Methods that change the weights after or during quantization, compared with plain post-training quantization (PTQ) of the same YOLOv8n "
        "(256 px, split outputs). Each row connects the PTQ baseline (open circle) with the result after the method (blue); the number on the right is "
        "the change in points mAP50-95, the text after the dot names the activation calibration used in both. (a) PC, ONNX Runtime, 200 held-out COCO "
        f"images (results/pc_results.json); FP32 = {R['fp32']['mAP50-95']:.3f}. BRECQ = block-wise learned rounding (own implementation, tools/wopt.py), "
        f"QAT = short quantization-aware training against the FP32 model as teacher ({qat_it} steps, all {qat_n} or the 16 most sensitive layers), "
        "AdaRound/AdaQuant/bias correction/cross-layer equalization from AMD Quark 0.13 (baseline: Quark's own MinMax run; for 'Quark AdaQuant + SiLU "
        "bound' the baseline is our MinMax + SiLU bound, because no Quark baseline with the bound exists). (b) The three variants that were also measured "
        f"on the board, against the board result of their PTQ baseline (100 test images; FP32 on these images {F['yolov8n_256']['mAP50-95']:.3f}). On the "
        "PC, weight optimisation helps mainly when the activation ranges are poor (MinMax) and gives nothing once the ranges are good; on the board all "
        "three measured variants are slightly below their baseline. This matches fig_error_decomposition: the weights cause less than half a point of "
        "the loss.")


# ================================================================ 10 SiLU against ReLU6
def fig_silu_relu6(V):
    """mAP50-95 of the fine-tuned SiLU and ReLU6 models in FP32 and after INT8 quantization, (a) on the PC, (b) on the board"""
    A = rj("act_compare_pc.json") or {}
    cats = ["FP32", "INT8\nMinMax", "INT8\nPercentile", "INT8\nMinMax\n+ SiLU\nbound", "INT8\nPercentile\n+ SiLU\nbound"]   # four lines: the two right labels overlapped on three
    pc_keys = {"silu": ["ft_silu_256_full", "ft_silu_256_split_MinMax_qdq", "ft_silu_256_split_Percentile_qdq", "ft_silu_256_split_MinMax_silu6_qdq",
                        "ft_silu_256_split_Percentile_silu6_qdq"],
               "relu6": ["ft_relu6_256_full", "ft_relu6_256_split_MinMax_qdq", "ft_relu6_256_split_Percentile_qdq", None, None]}
    bd_keys = {"silu": [None, None, "ft_silu_split_percentile", "ft_silu_split_minmax_silu6", None],
               "relu6": [None, "ft_relu6_split_minmax", "ft_relu6_split_percentile", None, None]}
    col = {"silu": C1, "relu6": C2}; nm = {"silu": "SiLU (fine-tuned 12 epochs)", "relu6": "ReLU6 (fine-tuned 12 epochs)"}
    fig, axs = plt.subplots(1, 2, figsize=(FULL, 2.85), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, src, title in ((axs[0], "pc", "(a) PC, ONNX Runtime"), (axs[1], "board", "(b) Board (NPU)")):
        style(ax)
        for j, a in enumerate(("silu", "relu6")):
            keys = pc_keys[a] if src == "pc" else bd_keys[a]
            for i, k in enumerate(keys):
                v = (A.get(k) or {}).get("mAP50-95") if src == "pc" else (V.get(k) or {}).get("mAP50-95")
                if k is None or v is None:
                    continue
                x = i + (j - 0.5) * 0.24
                ax.plot(x, v, "o", color=col[a], ms=5, mec="white", mew=0.8, zorder=3)
                ax.text(x + (0.06 if j else -0.06), v, f"{v:.3f}", fontsize=5.9, ha="left" if j else "right", va="center", color=INK)
        for a in ("silu", "relu6"):
            f = (A.get(pc_keys[a][0]) or {}).get("mAP50-95")
            if f is not None and src == "board":
                ax.axhline(f, color=col[a], lw=0.8, ls=(0, (4, 2)), alpha=0.8)
                ax.text(4.45, f + 0.0012, f"FP32 {('SiLU' if a == 'silu' else 'ReLU6')} (PC) {f:.3f}", fontsize=5.9, ha="right", va="bottom", color=INK2)
        ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=6.0); ax.tick_params(axis="x", length=0)
        ax.set_xlim(-0.5, len(cats) - 0.5); ax.set_title(title, fontsize=8)
    axs[0].set_ylabel("mAP50-95 (100 board test images)")
    axs[0].set_ylim(0.23, 0.29)
    hd = [Line2D([], [], marker="o", color=col[a], mec="white", lw=0, ms=5, label=nm[a]) for a in ("silu", "relu6")]
    axs[0].legend(handles=hd, loc="upper right", fontsize=6.5, handletextpad=0.2)
    axs[1].text(0, 0.252, "FP32 runs\non the PC only\n(dashed lines)", fontsize=6, color=MUTED, ha="center", va="center")
    for i, k in enumerate(bd_keys["silu"]):
        if k is None and bd_keys["relu6"][i] is None and i > 0:
            axs[1].text(i, 0.252, "not measured\non the board", fontsize=6, color=MUTED, ha="center", va="center")
    save(fig, "fig_silu_relu6")
    note = A.get("_note", "")
    # the bootstrap interval exists only as text in the _note field of act_compare_pc.json
    m = re.search(r"Bootstrap ReLU6 Perc - SiLU Perc: ([+-][\d.]+) \[([+-]?[\d.]+), ([+-][\d.]+)\]", note)
    bs_txt = f" On the PC, the INT8 Percentile difference ReLU6 minus SiLU is {m.group(1)} [{m.group(2)}, {m.group(3)}] (bootstrap, 95 %), i.e. not confirmed." if m else ""
    sp, rp = V.get("ft_silu_split_percentile"), V.get("ft_relu6_split_percentile")
    CAPTIONS["fig_silu_relu6"] = (
        "SiLU against ReLU6 as activation function. Both models start from the official YOLOv8n weights and are fine-tuned for 12 epochs on 4,500 "
        "COCO images (val2017 500-4999) with identical settings (tools/finetune_act.py), then exported and quantized the same way (256 px, split "
        "outputs). Both panels use the same 100 test images (COCO val2017 300-399). (a) PC, ONNX Runtime (results/act_compare_pc.json): ReLU6 starts "
        "lower in FP32 but loses less through INT8. (b) Board, for the variants that were measured; dashed lines repeat the FP32 values from the PC. "
        + (f"On the board the order of the Percentile pair reverses (SiLU {sp['mAP50-95']:.3f}, ReLU6 {rp['mAP50-95']:.3f})." if sp and rp else "")
        + bs_txt + " The 'SiLU bound' does not apply to ReLU6. Limitation: both models are short fine-tunes; the fine-tuned SiLU model is weaker in FP32 "
        f"than the official weights ({A['ft_silu_256_full']['mAP50-95']:.3f} vs {fp32_ref()['yolov8n_256']['mAP50-95']:.3f} on the same images).")


# ================================================================ 11 Learning curves
MODEL_NAMES = {"yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "mobilenetv2-yolo": "MobileNetV2 + YOLOv8n neck"}
MODEL_COLORS = {"yolov8n": C1, "yolo11n": C2, "mobilenetv2-yolo": C3}
# Runs in the learning-curve figure: the architecture comparison, where all three models use AdamW with lr0 0.001, and, lighter,
# the first YOLOv8n run with optimizer=auto (lr0 9.4e-5), which differs only in the learning rate. The first YOLO11n run
# (ip102-compare) stopped after six epochs and is not shown.
LEARNING_RUNS = [("ip102-compare-lr1e3", "yolov8n", False), ("ip102-compare-lr1e3", "yolo11n", False),
                 ("ip102-compare-mnv2", "mobilenetv2-yolo", False), ("ip102-20epochs", "yolov8n", True)]


def fig_learning_curves():
    """training and validation losses and validation mAP per epoch for the IP102 runs in LEARNING_RUNS.
    Runs without results.csv are skipped and named in the caption."""
    import csv
    files, runs, missing = [], [], []
    for run, model, reference in LEARNING_RUNS:
        f = RUNS / run / model / "training" / "results.csv"
        rows = []
        if f.exists():
            with open(f) as fh:
                rows = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(fh)]
        if rows:
            files.append(f)
            runs.append((run, model, rows, reference))
        else:
            missing.append(f"{MODEL_NAMES[model]} ({run})")
    fig, axs = plt.subplots(2, 2, figsize=(FULL, 4.3), gridspec_kw={"hspace": 0.5, "wspace": 0.28})
    panels = [("box_loss", "(a) Box regression loss (CIoU)"), ("cls_loss", "(b) Classification loss (BCE)"),
              ("dfl_loss", "(c) Distribution focal loss (DFL)"), ("map", "(d) Validation accuracy")]
    for ax, (key, title) in zip(axs.ravel(), panels):
        style(ax)
        for run, model, rows, reference in runs:
            c = MODEL_COLORS.get(model, MUTED)
            alpha = 0.4 if reference else 1.0                  # the reference run with the default learning rate is lighter
            ep = [int(float(r["epoch"])) for r in rows]
            if key == "map":
                ax.plot(ep, [float(r["metrics/mAP50-95(B)"]) for r in rows], color=c, alpha=alpha)
                ax.plot(ep, [float(r["metrics/mAP50(B)"]) for r in rows], color=c, alpha=alpha, ls=(0, (4, 2)))
            else:
                ax.plot(ep, [float(r[f"train/{key}"]) for r in rows], color=c, alpha=alpha)
                ax.plot(ep, [float(r[f"val/{key}"]) for r in rows], color=c, alpha=alpha, ls=(0, (4, 2)))
        ax.set_title(title, fontsize=8); ax.set_xlabel("epoch")
        ax.set_ylabel("mAP" if key == "map" else "loss (per batch, mean)")
        if runs:
            ax.set_xlim(0.5, max(int(float(r["epoch"])) for _, _, rr, _ in runs for r in rr) + 0.5)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    lr = {}
    for f in files:
        a = f.parent / "args.yaml"
        txt = a.read_text() if a.exists() else ""
        opt = (re.search(r"^optimizer:\s*(\S+)", txt, re.M) or [None, "?"])[1]
        # with optimizer=auto Ultralytics ignores lr0 from args.yaml, so the learning rate of that run is written out here
        lr[(f.parts[-4], f.parts[-3])] = "optimizer=auto, lr0 9.4e-5" if opt == "auto" else \
            f"{opt}, lr0 {(re.search(r'^lr0:\s*(\S+)', txt, re.M) or [None, '?'])[1]}"
    hd = [Line2D([], [], color=MODEL_COLORS.get(m, MUTED), alpha=0.4 if ref else 1.0, label=f"{MODEL_NAMES.get(m, m)} ({lr.get((r, m), r)})")
          for r, m, _, ref in runs]
    hd += [Line2D([], [], color=INK2, label="train  /  mAP50-95 in (d)"), Line2D([], [], color=INK2, ls=(0, (4, 2)), label="validation  /  mAP50 in (d)")]
    fig.legend(handles=hd, loc="lower center", ncol=min(4, len(hd)), bbox_to_anchor=(0.5, -0.04), fontsize=6.7)
    save(fig, "fig_learning_curves")
    cm = set(); settings = {}
    for f in files:
        a = f.parent / "args.yaml"
        if a.exists():
            txt = a.read_text()
            g = lambda k: (re.search(rf"^{k}:\s*(\S+)", txt, re.M) or [None, "?"])[1]
            if g("close_mosaic") != "?":
                cm.add(int(g("close_mosaic")))
            settings[(f.parts[-4], f.parts[-3])] = f", {g('imgsz')} px, batch {g('batch')}, device {g('device')}"
    mosaic = (f" The step in the training losses after epoch {max(len(r) for _, _, r, _ in runs) - min(cm)} is where Ultralytics switches off mosaic "
              f"augmentation for the last {min(cm)} epochs (close_mosaic = {min(cm)}), not a change in the data.") if len(cm) == 1 and runs else ""
    man = RUNS / "ip102-20epochs/dataset-manifest.json"
    split = ""
    if man.exists():
        d = json.loads(man.read_text())
        split = f" (IP102 detection subset: {len(d['train']):,} training, {len(d['val']):,} validation and {len(d['test']):,} test images, 102 classes)"
    CAPTIONS["fig_learning_curves"] = (
        f"Training curves on the insect data set IP102{split}, starting from COCO-pretrained weights "
        f"(Ultralytics 8.3.88; detection-runs/<run>/<model>/training/results.csv and args.yaml). (a-c) The three loss terms of the Ultralytics detection loss on "
        f"the training set (solid) and the validation set (dashed). (d) Validation mAP50-95 (solid) and mAP50 (dashed) after each epoch. Shown runs: "
        + "; ".join(f"{MODEL_NAMES.get(m, m)} ({r}, {lr.get((r, m), '?')}, {len(rows)} epochs{settings.get((r, m), '')})" for r, m, rows, _ in runs) + ". "
        "The three models of the architecture comparison use the same optimizer settings; the lighter YOLOv8n curves are the first run "
        "with Ultralytics' automatic setting, which differs only in the learning rate." + mosaic + " "
        + (f"Not yet available: {', '.join(missing)} (training in progress; re-run the script to add them)." if missing else ""))


# ================================================================ 12 Examples
def fig_examples(V):
    """four test images in three rows: ground truth, FP32 detections on the PC, INT8 detections decoded from the board outputs"""
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import ops
    torch.set_num_threads(2)
    sys.path.insert(0, str(TOOLS))
    import score as SC
    # preferred example variant; the plain split variant is the fallback if it was not measured
    bv = "v8n_dsplit_percentile_silu6_sig8" if "v8n_dsplit_percentile_silu6_sig8" in V else "v8n_qdq_split"
    z = np.load(VAR / bv / "board.npz")
    yb = SC.assemble(z, 256)
    N = len(yb)
    imgs = np.load(WORK / "eval_u8_256.npy", mmap_mode="r")
    gts = np.load(WORK / "eval_gt_256.npy", allow_pickle=True)[:N]
    pick = [i for i in range(N) if 3 <= len(gts[i]) <= 8][:4]       # fixed rule: the first four test images with 3 to 8 objects
    model = YOLO(str(WEIGHTS / "yolov8n.pt")).model.float().eval()
    names = model.names
    with torch.no_grad():
        x = torch.from_numpy(np.ascontiguousarray(imgs[pick])).permute(0, 3, 1, 2).float() / 255
        yf = model(x)[0]
    pf = ops.non_max_suppression(yf, conf_thres=0.25, iou_thres=0.7, max_det=300)
    pb = ops.non_max_suppression(torch.from_numpy(yb[pick]), conf_thres=0.25, iou_thres=0.7, max_det=300)
    fig, axs = plt.subplots(3, len(pick), figsize=(FULL, 4.95), gridspec_kw={"wspace": 0.04, "hspace": 0.04})
    rowlab = ["Ground truth", "FP32 (PC)", "INT8 (board)"]
    for c, i in enumerate(pick):
        for r in range(3):
            ax = axs[r, c]; ax.imshow(imgs[i]); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(AXIS); s.set_linewidth(0.6)
            if r == 0:
                dets = [(g[1], g[2], g[3], g[4], None, int(g[0])) for g in np.asarray(gts[i]).reshape(-1, 5)]
                col = C3
            else:
                p = (pf if r == 1 else pb)[c].numpy()
                dets = [(d[0], d[1], d[2], d[3], d[4], int(d[5])) for d in p]
                col = C1 if r == 1 else C2
            for x1, y1, x2, y2, conf, cl in dets:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=col, lw=1.1))
                t = names[cl] + ("" if conf is None else f" {conf:.2f}")
                right = x1 > 256 - 6 * len(t)                    # text would run out of the image on the right
                ax.text(x2 - 1 if right else x1 + 1, y1 + 1, t, fontsize=4.8, color="white" if r != 0 else INK, va="top", ha="right" if right else "left",
                        bbox=dict(boxstyle="square,pad=0.12", fc=col, ec="none", alpha=0.9), clip_on=True)
            if c == 0:
                ax.set_ylabel(rowlab[r], fontsize=7.5, color=INK)
            if r == 0:
                ax.set_title(f"test image {i + 1} of {N}", fontsize=6.8, fontweight="normal", color=INK2, loc="center")
    save(fig, "fig_examples")
    CAPTIONS["fig_examples"] = (
        f"Example detections of YOLOv8n at 256 x 256 on COCO test images (val2017, letterboxed with grey padding). Rows: annotated ground truth; "
        f"FP32 model on the PC (yolov8n.pt in PyTorch); INT8 model on the board (variant {bv}: decoupled head, Percentile calibration, SiLU bound and "
        f"Sigmoid bound -8, mAP50-95 {V[bv]['mAP50-95']:.3f} on the 100 test images). The board row is decoded from the raw outputs the board sent back "
        f"(variants/{bv}/board.npz, same decoding as tools/score.py). Both prediction rows use confidence >= 0.25 and NMS with IoU 0.7; labels give "
        f"class and confidence. Images were chosen by a fixed rule: the first four of the {N} board test images with 3 to 8 annotated objects "
        f"(indices {', '.join(str(i + 1) for i in pick)}).")


# ================================================================ captions.md
FIG_ORDER = ["fig_pipeline", "fig_arch_yolov8n", "fig_arch_yolo11n", "fig_arch_mobilenetv2_yolo", "fig_arch_mobilenetv3", "fig_quant_schemes", "fig_neuralart_split",
             "fig_acc_latency", "fig_resolution", "fig_memory_resolution", "fig_error_decomposition", "fig_calibration",
             "fig_finetune_after_quant", "fig_silu_relu6", "fig_learning_curves", "fig_examples"]


def write_captions(pending):
    """writes captions.md; in partial runs the other entries are kept"""
    p = OUT / "captions.md"
    old = {}
    if p.exists():
        for part in p.read_text().split("\n## ")[1:]:
            head, _, body = part.partition("\n")
            if head.strip() in FIG_ORDER:
                old[head.strip()] = body.strip()
    old.update(CAPTIONS)
    lines = ["# Figure captions", "",
             "Generated by `board-benchmark/tools/make_figures.py` (re-run it after new measurements; the numbers in these captions are filled in "
             "from the data files). Every figure exists as vector PDF (for LaTeX) and as PNG at 150 dpi (for viewing); the repository keeps only "
             "the PNGs (docs/figures/).", ""]
    for n in FIG_ORDER:
        if n in old:
            lines += [f"## {n}", "", old[n], ""]
    gaps = GAPS
    if gaps:
        lines += ["## Known gaps", ""] + [f"- {g}" for g in gaps] + [""]
    p.write_text("\n".join(lines))


def collect_gaps(V, pending):
    """data gaps, independent of which figures are being generated"""
    g = []
    have = {p.parts[-3] for d in ("ip102-20epochs", "ip102-compare", "ip102-compare-mnv2") for p in (RUNS / d).glob("*/training/results.csv")}
    miss = [MODEL_NAMES[m] for m in MODEL_NAMES if m not in have]
    if miss:
        g.append(f"fig_learning_curves: no IP102 training curves yet for {', '.join(miss)} (expected in detection-runs/ip102-compare*/<model>/"
                 f"training/results.csv; the script adds them automatically when it is run again).")
    if not any(k.startswith(("mnv2", "mnv3", "mobilenet")) for k in V):
        g.append("MobileNetV2 + YOLOv8n neck (the MobileNet model of the thesis): no board measurement yet, so it appears only in "
                 "fig_arch_mobilenetv2_yolo" + (" and fig_learning_curves" if "mobilenetv2-yolo" in have else "") + ", not in the accuracy, "
                 "latency or memory figures. MobileNetV3-Large is kept only as a reference diagram (fig_arch_mobilenetv3).")
    ip = [k for k in V if fam(k) == "ip102"]
    g.append(f"IP102 on the board: {len(ip)} valid variant(s) so far ({', '.join(ip) or '-'}); it is shown only in fig_neuralart_split. "
             "The PC results on calibration-image domain (results/ip102_pc.json) are not part of any figure yet.")
    if pending:
        g.append(f"Board variants still being measured (folder without result.json, therefore not shown): {', '.join(pending)}.")
    if not (rj("large_eval.json") or {}).get("comparisons"):
        g.append("fig_calibration: confidence intervals exist only for the board values; the PC values (results/pc_results.json) are single runs.")
    g.append("Cut-head variants: the latency is the network alone; the float decoding outside the network (on the Cortex-M55 in deployment) "
             "is not implemented in C yet and its time is not measured.")
    g.append("FP32 references are measured on the PC (PyTorch/ONNX Runtime), not on the board; the board runs only INT8 models.")
    return g


def main(argv):
    """command line entry: draws the requested figures (default: all), then writes captions.md with the data gaps"""
    global OUT, CACHE
    ap = argparse.ArgumentParser(description="Generates the thesis figures (PDF + PNG) and captions.md. Data folders: see the module docstring.")
    ap.add_argument("figures", nargs="*", help="figure names to generate (default: all), e.g. fig_resolution or fig_arch_yolov8n")
    ap.add_argument("--out", type=Path, default=OUT, help="output folder (default: docs/figures/ of the repository)")
    ap.add_argument("--cache", type=Path, default=None, help="folder for the bootstrap cache of fig_calibration (default: <out>/cache)")
    a = ap.parse_args(argv)
    OUT = a.out.expanduser().resolve(); CACHE = (a.cache or OUT / "cache").expanduser().resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    if not VAR.is_dir():
        sys.exit(f"{VAR} not found. The board data is not part of git: set STM32N6_BB_DATA to the board-benchmark folder that holds "
                 "variants/ and work/ (and STM32N6_RUNS, STM32N6_WEIGHTS, see the docstring).")
    want = set(a.figures) or None
    V, pending = load_variants()
    print(f"{len(V)} board variants read; still without a result: {', '.join(pending) or '-'}")
    jobs = [("fig_pipeline", lambda: fig_pipeline(V)), ("fig_arch", fig_arch), ("fig_quant_schemes", fig_quant_schemes),
            ("fig_neuralart_split", lambda: fig_neuralart_split(V)), ("fig_acc_latency", lambda: fig_acc_latency(V)),
            ("fig_resolution", lambda: fig_resolution(V)), ("fig_memory_resolution", lambda: fig_memory_resolution(V)),
            ("fig_error_decomposition", fig_error_decomposition), ("fig_calibration", lambda: fig_calibration(V)),
            ("fig_finetune_after_quant", lambda: fig_finetune_after_quant(V)), ("fig_silu_relu6", lambda: fig_silu_relu6(V)),
            ("fig_learning_curves", fig_learning_curves), ("fig_examples", lambda: fig_examples(V))]
    arch = {"fig_arch_yolov8n", "fig_arch_yolo11n", "fig_arch_mobilenetv2_yolo", "fig_arch_mobilenetv3"}
    for name, fn in jobs:
        # the four architecture diagrams are drawn by the single job fig_arch
        if want and name not in want and not (name == "fig_arch" and want & arch):
            continue
        print(name)
        fn()
    GAPS[:] = collect_gaps(V, pending)
    write_captions(pending)
    for g in GAPS:
        print("  gap:", g)


if __name__ == "__main__":
    main(sys.argv[1:])
