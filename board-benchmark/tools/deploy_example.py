"""Helpers for Notebook 05: deploy one INT8 detector on the NUCLEO-N657X0-Q and read what the board reports.

The board runs ST's unmodified NPU_Validation firmware. It does not print boxes itself: for every inference it returns the raw output
tensors together with the measured time and CPU cycles over the serial link (ST's protobuf protocol, read on the PC by ST's AiRunner).
The functions below turn the files that one board run leaves behind into tables:
  gen.log, st_ai_output/network_generate_report.txt   compiler summary, memory pools, epochs
  n6_loader.log, compile.log                          flashing of the weights, build and start of the firmware
  ai_runner.log, run.log, board.npz                   serial link: device and model information, time per inference, raw outputs
  _validate_<name>/validate.log                       stedgeai validate --mode target: time per epoch, board outputs against PC outputs
Every reader keeps what it returns in SNAP. save() writes SNAP to results/deploy_example_<variant>.json. A reader whose files are missing
(a fresh clone without the board data) returns that stored copy instead, so the notebook also runs without the data folders.
All text passes through clean(), which replaces local absolute paths by short placeholders.
usage: import deploy_example as dx; dx.setup(variant, data_dir, st_root, repo)   (no command line)"""
from pathlib import Path
import json, re
import numpy as np

CODE = Path(__file__).resolve().parents[1]                       # board-benchmark folder of this checkout: scripts, cfg, results
SNAP, _OLD, _SRC, _PATHS = {}, {}, {}, {}
SNAP_FILE = None


def setup(variant, data_dir, st_root=None, repo=None):
    """choose the variant, load its stored copy and register the local paths that clean() shortens"""
    global SNAP_FILE
    SNAP_FILE = CODE / "results" / f"deploy_example_{variant}.json"
    _OLD.clear(); _OLD.update(json.loads(SNAP_FILE.read_text()) if SNAP_FILE.exists() else {})
    SNAP.clear(); _SRC.clear(); _PATHS.clear()
    for p, tag in ((data_dir, "board-benchmark"), (CODE, "board-benchmark"), (repo, "<repo>"), (st_root, "$ST"), (Path.home(), "~")):
        if p: _PATHS[str(Path(p).resolve())] = tag
    return SNAP_FILE


def clean(s):
    """replace local absolute paths (repository, data folder, ST installation, home) by placeholders"""
    # longest path first, so that a folder below the home folder gets its own placeholder and not '~/...'
    for p in sorted(_PATHS, key=len, reverse=True): s = s.replace(p, _PATHS[p])
    return s


def _get(key, fn, *need):
    """fn() when every file in need exists, else the stored copy from an earlier run of the notebook"""
    if all(Path(p).exists() for p in need):
        # round trip through JSON: clean() reaches every string of the nested result, and the value is what save() stores
        v = json.loads(clean(json.dumps(fn()))); SNAP[key] = v; _SRC[key] = "run files"; return v
    if key in _OLD:
        SNAP[key] = _OLD[key]; _SRC[key] = f"stored copy ({clean(str(SNAP_FILE))})"; return _OLD[key]
    raise FileNotFoundError(f"{key}: missing " + ", ".join(clean(str(p)) for p in need if not Path(p).exists()) + " and no stored copy")


def source(*keys):
    """where the shown numbers come from: the run folder or the stored copy"""
    return "; ".join(f"{k}: {_SRC.get(k, 'not read')}" for k in keys)


def save():
    """store everything read so far, so the notebook also runs on a fresh clone"""
    SNAP_FILE.write_text(json.dumps(SNAP, indent=1, ensure_ascii=False)); return clean(str(SNAP_FILE))


def _lines(path):
    """lines of a log without the progress bars that ST's tools write in front of many lines"""
    t = Path(path).read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    out = (re.sub(r"^(?:PASS:[^\]]*\]\s*)+", "", l).rstrip() for l in t.split("\n"))
    return [l for l in out if l.strip()]


_UNIT = {"B": 1, "kB": 1024, "KB": 1024, "MB": 1024 ** 2}
def _bytes(s):
    """size text of the ST reports such as '1.5 MB' -> bytes (kB and MB as multiples of 1024)"""
    v, u = s.split(); return round(float(v) * _UNIT[u])


# ---------------------------------------------------------------- model files (sections 1 and 2)

def onnx_summary(key, path):
    """opset, inputs, outputs, operator counts and weight types of an ONNX file"""
    def f():
        """reads the ONNX file and counts operators, initializer types and quantizer nodes"""
        import onnx, collections
        m = onnx.load(str(path)); g = m.graph; inits = {i.name for i in g.initializer}
        dims = lambda v: [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim]
        ops = collections.Counter(n.op_type for n in g.node)
        types = collections.Counter(onnx.TensorProto.DataType.Name(i.data_type) for i in g.initializer)
        I = {i.name: i for i in g.initializer}; dq = [n for n in g.node if n.op_type == "DequantizeLinear" and n.input[0] in I]
        w8 = [n for n in dq if I[n.input[0]].data_type == onnx.TensorProto.INT8]   # weights stored as int8, biases as int32
        per_channel = sum(1 for n in w8 if n.input[1] in I and len(I[n.input[1]].dims) and I[n.input[1]].dims[0] > 1)
        return {"file": Path(path).name, "MB": round(Path(path).stat().st_size / 1e6, 2), "opset": m.opset_import[0].version,
                "inputs": [{"name": v.name, "shape": dims(v)} for v in g.input if v.name not in inits],
                "outputs": [{"name": v.name, "shape": dims(v)} for v in g.output], "nodes": len(g.node), "ops": dict(ops.most_common()),
                "initializer_types": dict(types), "int8_weight_tensors": len(w8), "per_channel_weight_tensors": per_channel,
                "int32_bias_tensors": sum(1 for n in dq if I[n.input[0]].data_type == onnx.TensorProto.INT32),
                "activation_quantizers": sum(1 for n in g.node if n.op_type == "QuantizeLinear")}
    return _get(key, f, path)


def silu_bound(q_path, q_silu_path):
    """value ranges that silu_clip.py changed: lower bound, upper bound and step of each activation tensor before and after"""
    def f():
        """compares the activation ranges of both models and keeps the tensors whose step changed"""
        import onnx
        from onnx import numpy_helper as nh
        def ranges(p):
            """per activation tensor with a single scale: (lower bound, upper bound, step) of its int8 range, from scale and zero point"""
            g = onnx.load(str(p)).graph; I = {i.name: i for i in g.initializer}; out = {}
            for n in g.node:
                if n.op_type == "QuantizeLinear" and n.input[1] in I and nh.to_array(I[n.input[1]]).size == 1:
                    s = float(nh.to_array(I[n.input[1]])); z = int(nh.to_array(I[n.input[2]])); out[n.input[0]] = ((-128 - z) * s, (127 - z) * s, s)
            return out
        a, b = ranges(q_path), ranges(q_silu_path)
        rows = [{"tensor": k, "before": [round(v, 3) for v in a[k]], "after": [round(v, 3) for v in b[k]]} for k in a if k in b and abs(a[k][2] - b[k][2]) > 1e-9]
        return {"activation_tensors": len(a), "changed": len(rows), "rows": rows}
    return _get("silu_bound", f, q_path, q_silu_path)


# ---------------------------------------------------------------- compiler output (sections 3 and 4)

FILE_ROLE = {
    "network.c": "Configuration of the model for the Neural-ART runtime (ll_ATON): one block per epoch with the NPU unit settings, the calls of software kernels for SW and hybrid epochs, and the buffer addresses",
    "network.h": "Minimal interface: number, size and alignment of the input and output buffers",
    "stai_network.c": "ST Edge AI API (stai_*) around network.c: initialisation, run, buffer handling",
    "stai_network.h": "Tensor descriptors of the stai_* API: shape, format, scale and zero point of every input and output",
    "network_atonbuf.xSPI2.raw": "Memory initializer of the external flash pool (octoFlash on xSPI2): all weights and constants",
    "network_atonbuf.xSPI2.hex": "The same data as Intel HEX with base address 0x71000000. Written by n6_loader.py before flashing, not by the compiler",
    "network_generate_report.txt": "Full compiler report: layer table, memory pools, epochs",
    "network_c_info.json": "Machine-readable form of the report: memory footprint, buffers, pools",
    "model_OE_3_3_1.onnx": "Graph after the ST Edge AI front end; input of the Neural-ART compiler (atonn)",
    "model_OE_3_3_1_Q.json": "Quantization parameters of that graph; second input of atonn",
    "LICENSE.txt": "Licence of the generated code",
}


def generated_files(run):
    """the files in st_ai_output with size and purpose"""
    def f():
        """lists the files of st_ai_output (size in bytes) and adds a row for network_ecblobs.h if it was not generated"""
        out = run / "st_ai_output"; rows = [{"file": p.name, "bytes": p.stat().st_size, "purpose": FILE_ROLE.get(p.name, "")} for p in sorted(out.iterdir()) if p.is_file()]
        if not (out / "network_ecblobs.h").exists():
            rows.append({"file": "network_ecblobs.h", "bytes": 0, "purpose": "Not generated: written only with --enable-epoch-controller (command stream of the epoch controller), which this profile does not use"})
        return rows
    return _get("files", f, run / "st_ai_output")


def compiler_summary(run):
    """the 'Exec/report summary' block that stedgeai generate prints"""
    def f():
        """tool line and the 'key : value' lines after 'Exec/report summary', up to the line 'ram (total)'"""
        L = _lines(run / "gen.log"); d = {"tool": L[0].strip()}
        i = next(k for k, l in enumerate(L) if "Exec/report summary" in l)
        for l in L[i + 1:]:
            m = re.match(r"\s*([\w #/()\-]+?)\s+:\s+(.*\S)\s*$", l)
            if m: d[m.group(1).strip()] = m.group(2)
            if l.strip().startswith("ram (total)"): break
        return d
    return _get("compiler", f, run / "gen.log")


POOL = re.compile(r"^\s*(\w+)\s+\[(0x[0-9A-Fa-f]+) - (0x[0-9A-Fa-f]+)\]:\s+([\d.]+\s+\w+)\s+/\s+([\d.]+\s+\w+)\s+\(\s*([\d.]+) % used\) -- weights:\s+([\d.]+\s+\w+).*?activations:\s+([\d.]+\s+\w+)")
def memory_pools(run):
    """per memory pool of the report: address range, size, bytes used by weights and by activations"""
    def f():
        """pool lines of the report with sizes converted to bytes; the totals come from network_c_info.json"""
        rows = []
        for l in _lines(run / "st_ai_output/network_generate_report.txt"):
            m = POOL.match(l)
            if m: rows.append({"pool": m.group(1), "start": m.group(2), "end": m.group(3), "size": _bytes(m.group(5)), "used": _bytes(m.group(4)),
                               "weights": _bytes(m.group(7)), "activations": _bytes(m.group(8))})
        c = json.loads((run / "st_ai_output/network_c_info.json").read_text())["memory_footprint"]
        return {"pools": rows, "weights_bytes": c["weights"], "activations_bytes": c["activations"]}
    return _get("pools", f, run / "st_ai_output/network_generate_report.txt", run / "st_ai_output/network_c_info.json")


def epochs(run):
    """epoch counts and every epoch that is not pure hardware"""
    def f():
        """epoch counters and the epoch table of the report"""
        t = "\n".join(_lines(run / "st_ai_output/network_generate_report.txt"))
        g = lambda p: int(re.search(p, t).group(1))
        rows = re.findall(r"\|\s*(epoch_\d+)\s*\|\s*(\w+)\s*\|\s*([^|]*?)\s*\|", t)
        return {"total": g(r"Total number of epochs\s+(\d+)"), "sw": g(r"pure software \(SW\) epochs\s+(\d+)"),
                "hybrid": g(r"hybrid epochs \(using both software and hardware\)\s+(\d+)"), "hw": g(r"pure hardware \(HW or EC\) epochs\s+(\d+)"),
                "ec_blobs": g(r"implemented in (\d+) epoch controller"), "not_hw": [{"epoch": e, "type": ty, "operator": d} for e, ty, d in rows if ty != "HW"]}
    return _get("epochs", f, run / "st_ai_output/network_generate_report.txt")


# ---------------------------------------------------------------- loading (section 5)

def loader(run):
    """steps of n6_loader.py with time stamps, flashing details and the size of the validation firmware"""
    def f():
        """parses n6_loader.log; the firmware size is added from compile.log if that file exists"""
        txt = (run / "n6_loader.log").read_text(encoding="utf-8", errors="replace"); steps = []
        for l in txt.splitlines():
            m = re.match(r"\d+/\d+/\d+ (\d\d):(\d\d):(\d\d) (AM|PM)\s+__main__ -- (.*)", l)
            if not m: continue
            # 12-hour clock of the log -> 24 hours (12 AM = 0, 12 PM = 12)
            h = int(m.group(1)) % 12 + (12 if m.group(4) == "PM" else 0); msg = m.group(5).strip()
            cmd = re.match(r"(.*?command:)\s*(\S+)", msg)
            if cmd: msg = f"{cmd.group(1)} {Path(cmd.group(2)).name} ..."
            # separator lines and lines with ' in ?? ()' (debugger output without symbols) are not steps
            if not msg.startswith("---") and " in ?? ()" not in msg: steps.append({"time": f"{h:02d}:{m.group(2)}:{m.group(3)}", "step": msg})
        s = lambda p: (re.search(p, txt) or [None, None])[1]
        sections = [{"section": a, "bytes": int(b, 16), "address": c} for a, b, c in re.findall(r"Loading section (\S+), size (0x[0-9a-f]+) lma (0x[0-9a-f]+)", txt)]
        d = {"steps": steps, "programmer": s(r"STM32CubeProgrammer v(\S+)"), "stlink_fw": s(r"ST-LINK FW\s+:\s+(\S+)"), "board": s(r"Board\s+:\s+(\S+)"),
             "device": s(r"Device name\s+:\s+(\S+)"), "flash_file": s(r"File\s+:\s+(\S+)"), "flash_size": s(r"Size\s+:\s+([\d.]+ \w+)"),
             "flash_address": s(r"Address\s+:\s+(0x[0-9A-Fa-f]+)"), "erased_sectors": s(r"Erasing external memory sectors \[([\d ]+)\]"),
             "download_time": s(r"download operation: (\S+)"), "verify_time": s(r"verifying operation: (\S+)"),
             "verified": "Download verified successfully" in txt, "error_lines": sorted(set(re.findall(r"^(Error: .*?)\s*$", txt, re.M))), "started": "Start operation achieved successfully" in txt,
             "firmware_sections": sections, "firmware_load_bytes": int(s(r"load size (\d+)") or 0)}
        cl = run / "compile.log"
        if cl.exists():
            c = cl.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+\w+\s+\S*Project\.elf", c, re.M)
            if m: d["firmware_size"] = dict(zip(("text", "data", "bss", "total"), map(int, m.groups())))
            m = re.search(r"(AXISRAM\w+):\s+(\d+) B\s+(\d+) (\w+)\s+([\d.]+)%", c)
            if m: d["firmware_region"] = {"region": m.group(1), "used": int(m.group(2)), "size": int(m.group(3)) * _UNIT.get(m.group(4), 1), "percent": float(m.group(5))}
        return d
    return _get("loader", f, run / "n6_loader.log")


# ---------------------------------------------------------------- serial link (section 6)

def _pb_block(block):
    """fields of one tensor description in AiRunner's protobuf text dump"""
    f = lambda k: re.findall(rf"\b{k}: (\S+)", block)
    return {"name": f("name")[0].strip('"'), "dims": [int(x) for x in f("dims")], "size": int(f("size")[0]), "scale": float(f("scale")[0]),
            "zero_point": int(f("zeropoint")[0]), "address": hex(int(f("addr")[0]))}


def serial(run):
    """what the board sent over the serial link: clocks, model description and, per inference, time and CPU cycles"""
    def f():
        """parses ai_runner.log (time in ms and CPU cycles per inference); host time in s and image count come from run.log if it exists"""
        t = (run / "ai_runner.log").read_text(encoding="utf-8", errors="replace")
        t1 = re.sub(r"^\[\w:AiRunner\] ?", "", t, flags=re.M)
        cfg = dict(re.findall(r"s:config:(\w+):(\S+)", t))
        info = re.search(r"-> \[model_info msg\](.*?)<- \[model_info msg\]", t1, re.S).group(1)
        one = lambda k: (re.search(rf"^\s*{k}: (.*)$", info, re.M) or [None, ""])[1].strip().strip('"')
        blocks = re.findall(r"^\s*(inputs|outputs) \{(.*?)^\s*\}", info, re.M | re.S)
        io = {"inputs": [_pb_block(b) for k, b in blocks if k == "inputs"], "outputs": [_pb_block(b) for k, b in blocks if k == "outputs"]}
        fmt = {}
        for name, tag, addr, desc, nb, q in re.findall(r"IOTensor: (\S+), (\w+), , (0x[0-9a-f]+) (\w+\[[\d,]+\]), (\d+) Bytes(?:, (QLinear\([^)]*\)))?", t):
            # setdefault: keep the first entry per tensor name
            fmt.setdefault(name, {"tag": tag, "address": addr, "tensor": desc, "bytes": int(nb), "quantization": q})
        # the cycle counter of one inference is a list of values; they are added up
        runs = [{"ms": float(ms), "cycles": sum(int(c) for c in cyc.split(","))} for cyc, ms in re.findall(r'counters="CPU cycles"\[([\d, ]+)\] dur=([\d.]+)ms', t)]
        host = re.findall(r"(\d+)/(\d+) (\d+)s", (run / "run.log").read_text(errors="replace")) if (run / "run.log").exists() else []
        return {"config": cfg, "device": (re.search(r"DEV_DECODER: (.*)", t) or [None, ""])[1], "runtime": (re.search(r"RT_DECODER: (.*)", t) or [None, ""])[1],
                "model": {k: one(k) for k in ("name", "compile_datetime", "n_nodes", "runtime_desc", "n_init_time")}, "io": io, "io_format": fmt,
                "inferences": runs, "host_seconds": int(host[-1][2]) if host else None, "host_images": int(host[-1][0]) if host else None}
    return _get("serial", f, run / "ai_runner.log")


ROW = re.compile(r"^\s*(\d+)\s+-\s+(epoch(?: \([^)]*\))?)\s+([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s+\[\s*([\d,\s]+?)\s*\]\s+(\S.*?)\s*$")
XC = re.compile(r"X-cross #(\d+)\s+(\S+)\s+" + r"([-\d.e+]+)\s+" * 8 + r"'([^']+)'")
def validate(log):
    """stedgeai validate --mode target: time and CPU cycles per epoch on the board, and how close the board outputs are to the PC outputs"""
    def f():
        """parses validate.log: rows per epoch (ms, share in %, CPU cycles), duration statistics, HW/SW share and the X-cross lines"""
        L = _lines(log); t = "\n".join(L)
        rows = []
        for l in L:
            m = ROW.match(l)
            if m:
                c = [int(x.replace(",", "")) for x in m.group(6).split()]
                rows.append({"c_id": int(m.group(1)), "type": m.group(2), "ms": float(m.group(3)), "percent": float(m.group(4)), "cycles": c, "name": m.group(7)})
        d = re.search(r"duration\s+:\s+([\d.]+) ms by sample \(([\d.]+)/([\d.]+)/([\d.]+)\)", t)
        share = re.search(r"HW: ([\d.]+)%, SW: ([\d.]+)%, SW ctrl: ([\d.]+)%", t)
        xc = [{"output": int(m[0]), **dict(zip(("acc", "rmse", "mae", "l2r", "mean", "std", "snr", "nse", "cos"), [m[1]] + [float(v) for v in m[2:10]])), "tensor": m[10]} for m in XC.findall(t)]
        return {"model_file": (re.search(r"model file\s+:\s+(\S+)", t) or [None, ""])[1], "samples": int(re.search(r"nb sample\(s\)\s+:\s+(\d+)", t).group(1)),
                "ms_mean": float(d.group(1)), "ms_min": float(d.group(2)), "ms_max": float(d.group(3)), "ms_std": float(d.group(4)),
                "share": dict(zip(("HW", "SW", "SW ctrl"), map(float, share.groups()))) if share else None, "epochs": rows, "xcross": xc}
    return _get("validate", f, log)


# ---------------------------------------------------------------- predictions and accuracy (sections 6 and 7)

def coco_names():
    """COCO class names (index -> name) from the data set file that ships with Ultralytics"""
    from ultralytics.utils import ROOT, yaml_load
    return yaml_load(ROOT / "cfg/datasets/coco.yaml")["names"]


def decode(npz, size=256, conf=0.25, iou=0.7):
    """board outputs -> boxes per image (x1, y1, x2, y2 in pixels of the 256 x 256 input, score, class), same steps as score.py"""
    import sys, torch
    sys.path.insert(0, str(CODE / "tools")); import score as SC
    from ultralytics.utils import ops
    y = SC.assemble(np.load(npz), size)
    return [p.numpy() for p in ops.non_max_suppression(torch.from_numpy(y), conf_thres=conf, iou_thres=iou, max_det=300)]


def predictions(npz, show, size=256):
    """decoded boxes of the images in show, rounded, for the table and the stored copy"""
    def f():
        """decodes all images and keeps the boxes of the images in show"""
        P = decode(npz, size)
        return {"n_images": len(P), "detections_total": int(sum(len(p) for p in P)),
                "images": {str(i): [[round(float(v), 1) for v in r[:4]] + [round(float(r[4]), 3), int(r[5])] for r in P[i]] for i in show}}
    return _get("predictions", f, npz)


def accuracy(npz, gt, size=256):
    """COCO-style mAP, precision and recall of the board outputs, computed with score.py"""
    def f():
        """assembles the board outputs and scores them against the ground truth of the same number of images"""
        import sys
        sys.path.insert(0, str(CODE / "tools")); import score as SC
        z = np.load(npz); y = SC.assemble(z, size); g = np.load(gt, allow_pickle=True)[:len(y)]
        r = SC.score(y, g); r["n_images"] = len(y); return r
    return _get("accuracy", f, npz, gt)


def results(keys_and_files):
    """result.json of earlier board runs, for the model choice table. keys_and_files: dict name -> path"""
    def f():
        """loads every result.json that exists; missing ones are left out"""
        return {k: json.loads(Path(p).read_text()) for k, p in keys_and_files.items() if Path(p).exists()}
    # only the first file decides between run files and stored copy; f() skips the others if they are missing
    return _get("candidates", f, *list(keys_and_files.values())[:1])


def draw(images, boxes, gts, names, titles, cols=2):
    """test images with the board's boxes (blue, with class and score) and the ground truth (grey, dashed)"""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    BLUE, MUTED, INK, SURFACE = "#2a78d6", "#8a8986", "#0b0b0b", "#fcfcfb"
    rows = (len(images) + cols - 1) // cols; fig, axs = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.5 * rows)); axs = np.atleast_1d(axs).ravel()
    for ax, im, b, g, ti in zip(axs, images, boxes, gts, titles):
        ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
        # ground truth rows: class, x1, y1, x2, y2
        for c, x1, y1, x2, y2 in np.asarray(g, np.float32).reshape(-1, 5):
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=MUTED, lw=1.2, ls=(0, (3, 2))))
        for x1, y1, x2, y2, s, c in b:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=BLUE, lw=2))
            # the label sits above the box; max(..., 8) keeps it inside the image for boxes at the top edge
            ax.text(x1 + 1, max(y1 - 2, 8), f"{names[int(c)]} {s:.2f}", color="#ffffff", fontsize=7.5, va="bottom", bbox=dict(fc=BLUE, ec="none", pad=1.2))
        ax.set_title(ti, loc="left", fontsize=9, color=INK)
        for s in ax.spines.values(): s.set_visible(False)
    for ax in axs[len(images):]: ax.axis("off")
    fig.legend(handles=[Line2D([], [], color=BLUE, lw=2, label="board prediction (score >= 0.25)"), Line2D([], [], color=MUTED, lw=1.2, ls=(0, (3, 2)), label="ground truth")],
               loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.set_facecolor(SURFACE); fig.tight_layout(rect=(0, 0.04, 1, 1))
    import io                                                         # JPEG keeps the photos small in the saved notebook (PNG would be ~0.7 MB)
    from IPython.display import Image, display
    buf = io.BytesIO(); fig.savefig(buf, format="jpg", dpi=90, pil_kwargs={"quality": 85}); plt.close(fig); display(Image(buf.getvalue(), format="jpeg"))
