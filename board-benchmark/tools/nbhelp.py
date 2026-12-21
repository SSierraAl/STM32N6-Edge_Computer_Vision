"""Small helpers for Notebook 04: read the collected numbers in board-benchmark/results and show them as tables and plain charts.

Every table function returns a pandas DataFrame; missing result files give empty tables or rows marked "not measured yet".
"""
from pathlib import Path
import json, re, collections, subprocess, sys, os
import pandas as pd
BB = Path(__file__).resolve().parents[1]
RES = BB/"results"
# variants/ and work/ are not in git; in a checkout without them, STM32N6_BB_DATA points to the folder that holds them
DATA = Path(os.environ.get("STM32N6_BB_DATA", BB)).expanduser()
FIGS = BB.parent/"docs"/"figures"  # thesis figures, written by tools/make_figures.py
# Chart colours: one blue series, grey for reference lines, labels and grid.
BLUE, ORANGE, INK, MUTED, SURFACE, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"
def _j(name):
    """Load results/<name> as JSON, or None if the file does not exist."""
    p = RES/name
    return json.loads(p.read_text()) if p.exists() else None

def refresh():
    """re-read the board results from variants/ when that folder is present (it is not part of the repository; see DATA)"""
    if (DATA/"variants").exists():
        rows = [json.loads(p.read_text()) for p in sorted((DATA/"variants").glob("*/result.json"))]
        (RES/"board_results.json").write_text(json.dumps(rows, indent=1))
    return len(_j("board_results.json") or [])

def board(rows):
    """table of board measurements. rows: list of (variant name, readable label)"""
    R = {r["name"]: r for r in (_j("board_results.json") or [])}
    out = []
    for v, label in rows:
        r = R.get(v)
        if r is None:
            out.append({"variant": label, **{k: "" for k in ("ms per image", "mAP50-95", "mAP50", "precision@0.25", "recall@0.25", "flash MB", "RAM KiB", "CPU steps", "images")}, "status": "not measured yet"})
            continue
        # "CPU steps" is sw_epochs from the compiler report: parts of the model that run on the Cortex-M55 instead of the NPU.
        out.append({"variant": label, "ms per image": round(r["ms"], 2), "mAP50-95": round(r["mAP50-95"], 3), "mAP50": round(r["mAP50"], 3), "precision@0.25": round(r["P@0.25"], 2),
                    "recall@0.25": round(r["R@0.25"], 2), "flash MB": round(r["flash_weights"] / 1e6, 2), "RAM KiB": round(r["ram_activations"] / 1024), "CPU steps": r["sw_epochs"], "images": r["n"], "status": "measured"})
    return pd.DataFrame(out, dtype=object).set_index("variant")  # dtype=object keeps "" and numbers side by side

def measured(table):
    """rows of a board table that have numbers, as label -> row"""
    return {k: r for k, r in table.iterrows() if r["status"] == "measured"}

def all_board():
    """All board results in one table, best mAP50-95 first."""
    R = _j("board_results.json") or []
    d = pd.DataFrame([{"variant": r["name"], "ms per image": round(r["ms"], 2), "mAP50-95": round(r["mAP50-95"], 3), "flash MB": round(r["flash_weights"] / 1e6, 2), "RAM KiB": round(r["ram_activations"] / 1024),
                       "CPU steps": r["sw_epochs"], "images": r["n"]} for r in R])
    return d.sort_values("mAP50-95", ascending=False).set_index("variant") if len(d) else d

def fp32_ref(key="yolov8n_256"):
    """FP32 mAP50-95 on the 100 board test images, computed on the PC (results/fp32_reference.json), or None."""
    r = (_j("fp32_reference.json") or {}).get("results", {}).get(key)
    return r["mAP50-95"] if r else None

def pc(keys):
    """table of PC measurements (200 held-out COCO images). keys from results/pc_results.json"""
    R = (_j("pc_results.json") or {}).get("results", {})
    ref = R.get("fp32", {}).get("mAP50-95")
    out = []
    for k in keys:
        r = R.get(k)
        if r is None:
            out.append({"variant": k, **{c: "" for c in ("mAP50-95", "loss vs FP32 (points)", "mAP50", "precision@0.25", "recall@0.25")}, "status": "not measured yet"})
            continue
        out.append({"variant": r["desc"], "mAP50-95": round(r["mAP50-95"], 3), "loss vs FP32 (points)": round((ref - r["mAP50-95"]) * 100, 1) if ref else "", "mAP50": round(r["mAP50"], 3),
                    "precision@0.25": round(r["P@0.25"], 2), "recall@0.25": round(r["R@0.25"], 2), "status": "measured"})
    return pd.DataFrame(out, dtype=object).set_index("variant")

def ip102():
    """Insect model on the PC (500 IP102 test images): each calibration variant with its loss against FP32 in points."""
    R = (_j("ip102_pc.json") or {}).get("results", {})
    ref = R.get("fp32", {}).get("mAP50-95")
    d = pd.DataFrame([{"variant": r["desc"], "mAP50-95": round(r["mAP50-95"], 3), "loss vs FP32 (points)": round((ref - r["mAP50-95"]) * 100, 1), "mAP50": round(r["mAP50"], 3)} for r in R.values()])
    return d.set_index("variant") if len(d) else d

def intervals():
    """Bootstrap intervals from results/bootstrap.json; a difference counts as confirmed when its 95 % interval excludes zero."""
    d = pd.DataFrame([{"comparison": f'{r["a"]}  minus  {r["b"]}', "difference (points)": round(r["diff"] * 100, 1), "95 % interval": f'{r["lo"] * 100:+.1f} to {r["hi"] * 100:+.1f}',
                       "verdict": "confirmed" if r["lo"] > 0 or r["hi"] < 0 else "not confirmed", "images": r["n"]} for r in (_j("bootstrap.json") or [])])
    return d.set_index("comparison") if len(d) else d

def decomposition(tag):
    """Stage table of the error split (decompose.py) for one report, tag = MinMax or PercentileSilu6."""
    d = _j(f"yolov8n_256_split_decompose_{tag}.json")
    if d is None:
        return pd.DataFrame()
    lab = {"FP32": "FP32 (nothing quantized)", "W8A32": "only weights in 8 bit", "W32A8": "only activations in 8 bit", "W8A8": "both in 8 bit (the real INT8 model)"}
    ref = d["stages"]["FP32"]["mAP50-95"]
    return pd.DataFrame([{"stage": lab[k], "mAP50-95": round(v["mAP50-95"], 3), "loss vs FP32 (points)": round((ref - v["mAP50-95"]) * 100, 1), "box output error %": round(v["box"], 1), "class output error %": round(v["cls"], 1)}
                         for k, v in d["stages"].items()]).set_index("stage")

def _kind(t):
    """Kind of an activation tensor, read from its ONNX name: input image, conv output before SiLU, SiLU output, Concat, Slice or other."""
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
    """Part of YOLOv8n that a tensor belongs to, from the layer number in its name."""
    m = re.match(r"/model\.(\d+)", t)
    i = int(m.group(1)) if m else -1
    return "stem (layers 0-2)" if i <= 2 else "backbone (3-9)" if i <= 9 else "neck (10-21)" if i <= 21 else "head (22)"

def sensitivity(tag, top=10):
    """The `top` activation tensors whose quantization alone moves the outputs most (ranking from decompose.py)."""
    d = _j(f"yolov8n_256_split_decompose_{tag}.json")
    if d is None:
        return pd.DataFrame()
    return pd.DataFrame([{"tensor": e["tensor"], "kind": _kind(e["tensor"]), "box error %": round(e["box"], 2), "class error %": round(e["cls"], 2)} for e in d["activations"][:top]]).set_index("tensor")

def shares(tags=("MinMax", "PercentileSilu6"), by="kind"):
    """share of the summed single-tensor error per kind of tensor or per part of the network, in percent"""
    cols = {}
    for tag in tags:
        d = _j(f"yolov8n_256_split_decompose_{tag}.json")
        if d is None:
            continue
        c = collections.defaultdict(float)
        for e in d["activations"]:
            c[(_kind if by == "kind" else _stage)(e["tensor"])] += e["box"] + e["cls"]
        tot = sum(c.values())
        cols[tag] = {k: round(v / tot * 100) for k, v in c.items()}
    return pd.DataFrame(cols).fillna(0).astype(int).sort_values(list(cols)[0], ascending=False) if cols else pd.DataFrame()

def _style(ax):
    """Plain chart style: no frame except a light bottom line, muted labels, light background."""
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    ax.set_facecolor(SURFACE)
    ax.figure.set_facecolor(SURFACE)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)

def barh(values, title, xlabel, fmt="{:.1f}", ref=None, ref_label=None, start=0):
    """horizontal bars, one series, value written at the end of each bar. values: dict label -> number (first on top)"""
    import matplotlib.pyplot as plt
    labels = list(values)[::-1]
    v = [values[k] for k in labels]
    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(v) + 1.1))
    ax.barh(labels, v, color=BLUE, height=0.55)
    for i, x in enumerate(v):
        ax.text(x, i, fmt.format(x) + "  ", va="center", ha="right", color="#ffffff", fontsize=9)  # value inside the bar end, so it never collides with the reference line
    if ref is not None:
        ax.axvline(ref, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.text(ref, len(v) - 0.35, " " + (ref_label or ""), color=MUTED, fontsize=9, va="bottom")
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_xlim(start, max(v + [ref or 0]) + (max(v + [ref or 0]) - start) * 0.15)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    plt.show()

def scatter(points, title, xlabel, ylabel, ref=None, ref_label=None):
    """one dot per variant with its name next to it. points: dict label -> (x, y)"""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    xs = [p[0] for p in points.values()]
    ys = [p[1] for p in points.values()]
    ax.scatter(xs, ys, s=46, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
    for k, (x, y) in points.items():
        ax.annotate(k, (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8.5, color=INK)
    if ref is not None:
        ax.axhline(ref, color=MUTED, lw=1, ls=(0, (3, 3)))
        ax.text(min(xs), ref, " " + (ref_label or ""), color=MUTED, fontsize=9, va="bottom")
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    _style(ax)
    plt.show()

def act_compare():
    """SiLU against ReLU6 after identical fine-tuning, PC, the 100 board test images (results/act_compare_pc.json)"""
    R = _j("act_compare_pc.json") or {}
    out = []
    for act in ("silu", "relu6"):
        f = R.get(f"ft_{act}_256_full")
        if f is None:
            continue
        row = {"activation": "SiLU" if act == "silu" else "ReLU6", "FP32": round(f["mAP50-95"], 3)}
        for k, label in (("split_MinMax", "INT8 MinMax"), ("split_Percentile", "INT8 Percentile"), ("split_MinMax_silu6", "INT8 MinMax + SiLU bound")):
            r = R.get(f"ft_{act}_256_{k}_qdq")
            row[label] = f'{r["mAP50-95"]:.3f} ({(r["mAP50-95"] - f["mAP50-95"]) * 100:+.1f})' if r else "–"
        out.append(row)
    return pd.DataFrame(out).set_index("activation") if out else pd.DataFrame()

def large(pairs):
    """paired differences on the 4436 PC images of set A (results/large_eval.json, tools/pceval_large.py).
    pairs: list of (variant a, variant b, readable label); the difference is a minus b in points mAP50-95"""
    d = _j("large_eval.json")
    if not d:
        return "results/large_eval.json not found; run tools/pceval_large.py"
    C = {(c["a"], c["b"]): c for c in d["comparisons"] if c["set"] == "A"}
    out = []
    for a, b, label in pairs:
        c = C.get((a, b))
        if c is None:
            out.append({"comparison": label, "verdict": "not evaluated"})
            continue
        m = c["mAP50-95"]
        out.append({"comparison": label, "mAP50-95 a": round(m["a"], 4), "mAP50-95 b": round(m["b"], 4), "difference (points)": round(100 * m["diff"], 2),
                    "95 % interval": f'{100 * m["lo"]:+.2f} to {100 * m["hi"]:+.2f}', "verdict": "confirmed" if m["significant"] else "not confirmed", "images": c["n"]})
    return pd.DataFrame(out, dtype=object).set_index("comparison").fillna("")

def decode_time(conf=0.25):
    """time of the cut-head decoding and the NMS on the Cortex-M55 in milliseconds (results/decode_bench.json, tools/decode_bench_run.py):
    mean of the repetitions, decoding measured with the tensors removed from the data cache, as after an inference"""
    d = _j("decode_bench.json")
    if not d:
        return "results/decode_bench.json not found; run tools/decode_bench_run.py with the board connected"
    out = [{"input": f'{r["size"]} px', "image": r["image"], "anchors above the threshold": r["anchors_passing"], "detections after NMS": r["detections_after_nms"],
            "layout": r["layout"].upper(), "compiler": "-" + r["opt"], "decoding ms": round(r["decode_cold_us"]["mean"] / 1000, 2), "NMS ms": round(r["nms_us"]["mean"] / 1000, 3),
            "same detections as the PC": "yes" if r["same_as_pc"] else "NO"} for r in d["runs"] if r["conf"] == conf]
    return pd.DataFrame(out).set_index(["input", "image", "layout", "compiler"]).sort_index()

def decode_budget(rows, conf=0.25):
    """network time from the board benchmark plus the fastest and slowest measured decoding and NMS at this threshold.
    rows: list of (cut variant, the same recipe without the cut, input size, readable label)"""
    d, R = _j("decode_bench.json"), {r["name"]: r for r in (_j("board_results.json") or [])}
    if not d:
        return "results/decode_bench.json not found"
    out = []
    for cut, whole, size, label in rows:
        t = [(r["decode_cold_us"]["mean"] + r["nms_us"]["mean"]) / 1000 for r in d["runs"] if r["size"] == size and r["conf"] == conf]
        if cut not in R or not t:
            out.append({"configuration": label, "sum ms": "not measured yet"})
            continue
        n = R[cut]["ms"]
        out.append({"configuration": label, "network ms": round(n, 2), "decoding and NMS ms": f"{min(t):.2f} to {max(t):.2f}", "sum ms": f"{n + min(t):.1f} to {n + max(t):.1f}",
                    "without the cut, network ms": round(R[whole]["ms"], 2) if whole in R else "", "images per second": f"{1000 / (n + max(t)):.0f} to {1000 / (n + min(t)):.0f}"})
    return pd.DataFrame(out, dtype=object).set_index("configuration")

def ram_320():
    """activation memory of the 320 px model for different quantization steps, in KiB (results/ram_320.json, tools/ram_320.py);
    the third pool is only used when the buffers no longer fit into the first two"""
    d = _j("ram_320.json")
    if not d:
        return "results/ram_320.json not found; run tools/ram_320.py"
    out = [{"model at 320 px": r["label"], "activations KiB": round(r["activations"] / 1024, 1), "pool npuRAM4 KiB": round(r["npuRAM4"] / 1024, 1),
            "pool npuRAM5 KiB": round(r["npuRAM5"] / 1024, 1), "third pool npuRAM3 KiB": round(r["npuRAM3"] / 1024, 1)} for r in d["rows"]]
    return pd.DataFrame(out).set_index("model at 320 px")

def threshold_f1():
    """F1 differences (IoU 0.5) of the head variants at fixed score thresholds on the 4436 PC images, in points with the 95 % interval,
    and the mAP50-95 difference when only detections above a minimum score count (results/threshold_check.json, tools/threshold_check.py)"""
    d = _j("threshold_check.json")
    if not d:
        return "results/threshold_check.json not found; run tools/threshold_check.py"
    f = lambda r: f'{100 * r["diff"]:+.2f} [{100 * r["ci"][0]:+.2f}, {100 * r["ci"][1]:+.2f}]'
    rows = {}
    for t, e in d["map_min_score"].items():
        for r in e["pairs"]:
            rows.setdefault(r["question"], {})[f"mAP50-95, scores from {t}"] = f(r)
    for t, e in d["f1"].items():
        for r in e["pairs"]:
            rows.setdefault(r["question"], {})[f"F1 at {t}"] = f(r)
    return pd.DataFrame(rows).T

def tflite_check():
    """TFLite board runs against the same TFLite file on the PC (results/tflite_board_check.json, tools/tflite_board_check.py):
    mAP50-95 on both sides, cosine similarity of the board and PC outputs, and the software epochs of the compiled network"""
    d = _j("tflite_board_check.json")
    if not d:
        return "results/tflite_board_check.json not found; run tools/tflite_board_check.py"
    out = [{"variant": r["variant"], "board mAP50-95": r["board_mAP50-95"], "same file on the PC": r["pc_tflite_mAP50-95"], "cosine boxes": r["cosine_boxes"],
            "cosine classes": r["cosine_classes"], "software Conv epochs": r["sw_epochs"].get("Conv", 0), "of these from a matrix product": r["sw_conv_from_matrix_product"]}
           for r in d["rows"]]
    return pd.DataFrame(out).set_index("variant")

def figure(name):
    """Show the thesis figure docs/figures/<name>.png. A missing file is first generated with tools/make_figures.py, which needs the
    board data (variants/ and work/, see DATA) and the training runs; without them a short note is printed instead of the figure."""
    from IPython.display import Image
    p = FIGS/f"{name}.png"
    if not p.exists():
        subprocess.run([sys.executable, str(BB/"tools"/"make_figures.py"), name], check=False)
    if p.exists():
        return Image(filename=str(p))
    print(f"{p.name} is missing and could not be generated; see the docstring of board-benchmark/tools/make_figures.py")
