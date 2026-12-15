"""Collect every measured number into board-benchmark/results/*.json so reports and notebooks read results instead of logs.
  pc_results.json     PC accuracy (200 held-out COCO images, pcval.py) of every model file listed below that exists
  ip102_pc.json       insect model on 500 IP102 test images, calibrated with COCO images or with insect images
  bootstrap.json      95 % intervals for chosen pairs of board runs
  fp32_reference.json FP32 on the PC, on the same 100 images as the board runs (only with the argument ref)
  board_results.json  every variants/<name>/result.json, plus copies of the JSON reports in work/ (collect)
  ip102_arch_pc.json  the three architectures on the 500 IP102 test images on the PC, with paired intervals (only with the argument arch)
usage: summarize.py [pc] [ip102] [arch] [bootstrap] [ref] [collect]   (no argument = pc, ip102, bootstrap and collect)
"""
import sys, os, json, numpy as np
from pathlib import Path
W = Path(__file__).resolve().parents[1]
R = W/"results"
R.mkdir(exist_ok=True)
sys.path.insert(0, str(Path(__file__).parent))
todo = sys.argv[1:] or ["pc", "ip102", "bootstrap"]
P = "yolov8n_256_split"
D = "yolov8n_256d_split"
PC = [  # key, file, group, description
 ("fp32", f"{P}.onnx", "reference", "FP32 reference"),
 ("minmax", f"{P}_MinMax_qdq.onnx", "calibration", "MinMax, 300 images"),
 ("entropy", f"{P}_Entropy_qdq.onnx", "calibration", "Entropy"),
 ("percentile", f"{P}_Percentile_qdq.onnx", "calibration", "Percentile 99.999"),
 ("taac", f"{P}_taac_qdq.onnx", "calibration", "Own per-tensor selection (TAAC v1)"),
 ("div96", f"{P}_div96_qdq.onnx", "calibration images", "MinMax, 96 selected images"),
 ("minmax_silu6", f"{P}_MinMax_silu6_qdq.onnx", "SiLU bound", "MinMax + SiLU lower bound -6"),
 ("percentile_silu6", f"{P}_Percentile_silu6_qdq.onnx", "SiLU bound", "Percentile + SiLU lower bound -6"),
 ("d_minmax", f"{D}_MinMax_qdq.onnx", "decoupled head", "Decoupled head, MinMax"),
 ("d_percentile", f"{D}_Percentile_qdq.onnx", "decoupled head", "Decoupled head, Percentile"),
 ("d_percentile_silu6", f"{D}_Percentile_silu6_qdq.onnx", "decoupled head", "Decoupled head, Percentile + SiLU bound"),
 ("d_percentile_silu6_sig10", f"{D}_Percentile_silu6_sig10_qdq.onnx", "decoupled head", "... + Sigmoid lower bound -10"),
 ("d_percentile_silu6_sig8", f"{D}_Percentile_silu6_sig8_qdq.onnx", "decoupled head", "... + Sigmoid lower bound -8"),
 ("d_percentile_silu6_sig6", f"{D}_Percentile_silu6_sig6_qdq.onnx", "decoupled head", "... + Sigmoid lower bound -6"),
 ("brecq_w8a32", f"{P}_brecq.onnx", "weight methods", "BRECQ, weights only in 8 bit"),
 ("brecq_minmax", f"{P}_brecq_MinMax_qdq.onnx", "weight methods", "BRECQ + MinMax"),
 ("brecq_percentile", f"{P}_brecq_Percentile_qdq.onnx", "weight methods", "BRECQ + Percentile"),
 ("brecq_percentile_silu6", f"{P}_brecq_Percentile_silu6_qdq.onnx", "weight methods", "BRECQ + Percentile + SiLU bound"),
 ("qatall_minmax", f"{P}_qatall_MinMax_qdq.onnx", "weight methods", "QAT all layers + MinMax"),
 ("qatall_percentile", f"{P}_qatall_Percentile_qdq.onnx", "weight methods", "QAT all layers + Percentile"),
 ("qatall_percentile_silu6", f"{P}_qatall_Percentile_silu6_qdq.onnx", "weight methods", "QAT all layers + Percentile + SiLU bound"),
 ("qattop16_minmax", f"{P}_qattop16_MinMax_qdq.onnx", "weight methods", "QAT 16 sensitive layers + MinMax"),
 ("qattop16_percentile", f"{P}_qattop16_Percentile_qdq.onnx", "weight methods", "QAT 16 sensitive layers + Percentile"),
 ("qattop16_percentile_silu6", f"{P}_qattop16_Percentile_silu6_qdq.onnx", "weight methods", "QAT 16 sensitive layers + Percentile + SiLU bound"),
 ("quark_base", f"{P}_quark_base_qdq.onnx", "weight methods", "AMD Quark baseline (MinMax)"),
 ("quark_bc", f"{P}_quark_bc_qdq.onnx", "weight methods", "AMD Quark bias correction"),
 ("quark_cle", f"{P}_quark_cle_qdq.onnx", "weight methods", "AMD Quark cross-layer equalization"),
 ("quark_adaround", f"{P}_quark_adaround_qdq.onnx", "weight methods", "AMD Quark AdaRound"),
 ("quark_adaquant", f"{P}_quark_adaquant_qdq.onnx", "weight methods", "AMD Quark AdaQuant"),
 ("quark_adaquant_silu6", f"{P}_quark_adaquant_silu6_qdq.onnx", "weight methods", "AMD Quark AdaQuant + SiLU bound"),
 ("bc_own", f"{P}_bc_qdq.onnx", "weight methods", "Own bias correction, layer by layer"),
 ("full_minmax", "yolov8n_256_full_MinMax_qdq.onnx", "joint output", "Joint output, MinMax"),
 ("full_percentile", "yolov8n_256_full_Percentile_qdq.onnx", "joint output", "Joint output, Percentile"),
 ("ul_stedgeai", "yolov8n_256_ulstedgeai_qdq.onnx", "joint output", "Ultralytics 8.4.225 export format=stedgeai"),
]
if "pc" in todo:
    import pcval
    out = {}
    for key, f, grp, desc in PC:
        p = W/"work"/f
        if not p.exists():
            continue
        try:
            r = pcval.evaluate(str(p), full=True)
        except Exception as e:
            print("skip", f, str(e)[:80])
            continue
        out[key] = {"file": f, "group": grp, "desc": desc, **{k: round(float(v), 4) for k, v in r.items() if k != "dets@0.25"}}
        print(f"{r['mAP50-95']:.4f} {desc}", flush=True)
        # written after every model, so an interrupted run keeps what it has measured
        json.dump({"n_images": 200, "set": "COCO val2017 images 565-764, never used for calibration or board tests", "results": out}, open(R/"pc_results.json", "w"), indent=1)
if "ip102" in todo:
    import score as SC
    gts = np.load(W/"work/ip102eval_gt_256.npy", allow_pickle=True)  # outputs below come from host_run.py with EVAL=ip102eval
    out = {}
    for key, f, desc in [("fp32", "ip102v8n_256_split_host.npz", "FP32 reference")] + [(f"{c}_{m}", f"ip102v8n_256_split_{c}_{m}_qdq_host.npz", f"{'COCO' if c == 'calib' else 'insect'} calibration images, {m}")
                                                                                       for c in ("calib", "ip102calib") for m in ("MinMax", "Percentile", "Entropy")]:
        p = W/"work"/f
        if not p.exists():
            continue
        y = SC.assemble(np.load(p), 256)
        r = SC.score(y, gts[:len(y)])
        out[key] = {"desc": desc, "n_images": len(y), **{k: round(float(v), 4) for k, v in r.items() if k != "dets@0.25"}}
        print(f"{r['mAP50-95']:.4f} {desc}", flush=True)
    json.dump({"set": "IP102 test split, 500 evenly sampled images", "results": out}, open(R/"ip102_pc.json", "w"), indent=1)
if "arch" in todo:
    # Architecture comparison on IP102 on the PC, with all 500 insect test images of work/ip102eval (the board uses the
    # first 100 of them and computes like the PC). Same models and recipe as on the board; paired bootstrap like
    # bootstrap.py, now over 500 images. -> ip102_arch_pc.json
    import onnxruntime as ort, score as SC, bootstrap as B
    os.environ["EVAL"] = "ip102eval"                       # bootstrap.compare reads the insect labels
    xs = np.load(W/"work/ip102eval_u8_256.npy")
    gts = np.load(W/"work/ip102eval_gt_256.npy", allow_pickle=True)
    MODELS = {"v8n_lr3": "YOLOv8n, AdamW lr0 0.001", "y11n_lr3": "YOLO11n, AdamW lr0 0.001", "mnv2": "MobileNetV2 detector, AdamW lr0 0.001",
              "v8n": "YOLOv8n, first run with optimizer=auto (lr0 9.4e-5)"}
    KINDS = {"fp32": ("", "FP32"), "minmax": ("_ip102calib_MinMax_qdq", "INT8, insect calibration, MinMax"),
             "percentile": ("_ip102calib_Percentile_qdq", "INT8, insect calibration, Percentile")}
    out, files = {}, {}
    for tag, mdesc in MODELS.items():
        for kind, (suffix, kdesc) in KINDS.items():
            m = W/f"work/ip102{tag}_256_split{suffix}.onnx"
            if not m.exists():
                continue
            npz = W/f"work/ip102{tag}_256_split{suffix}_host500.npz"
            old = W/f"work/ip102{tag}_256_split{suffix}_host.npz"   # the calibration experiment of the first YOLOv8n run kept 500 images
            if not npz.exists() and old.exists() and len(np.load(old)["out0"]) == len(xs):
                npz = old
            if not npz.exists():                               # the same as host_run.py with EVAL=ip102eval and all 500 images
                so = ort.SessionOptions()
                so.log_severity_level = 3
                so.intra_op_num_threads = int(os.environ.get("THREADS", "2"))   # leaves cores free for a training running next to it
                s = ort.InferenceSession(str(m), so, providers=["CPUExecutionProvider"])
                o = [s.run(None, {"images": xs[i:i+1].transpose(0, 3, 1, 2).astype(np.float32) / 255}) for i in range(len(xs))]
                np.savez_compressed(npz, **{f"out{j}": np.concatenate([b[j] for b in o]) for j in range(len(o[0]))})
            r = SC.score(SC.assemble(np.load(npz), 256), gts)
            key = f"{tag}_{kind}"
            out[key] = {"model": mdesc, "kind": kdesc, "file": m.name, "n_images": len(gts), **{k: round(float(v), 4) for k, v in r.items() if k != "dets@0.25"}}
            files[key] = npz
            print(f"{r['mAP50-95']:.4f} {mdesc}, {kdesc}", flush=True)
    comp = []
    for kind in KINDS:                                     # the three architectures against each other, per precision
        comp += [(f"{a}_{kind}", f"{b}_{kind}") for a, b in (("mnv2", "v8n_lr3"), ("y11n_lr3", "v8n_lr3"), ("mnv2", "y11n_lr3"), ("v8n_lr3", "v8n"))]
    for tag in MODELS:                                     # the quantization loss of every model
        comp += [(f"{tag}_{q}", f"{tag}_fp32") for q in ("minmax", "percentile")] + [(f"{tag}_percentile", f"{tag}_minmax")]
    pairs = []
    for a, b in comp:
        if a in files and b in files:
            r = B.compare(str(files[a]), str(files[b]), 256, 400)
            pairs.append({"a": a, "b": b, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
            print(a, "vs", b, pairs[-1]["diff"], pairs[-1]["lo"], pairs[-1]["hi"], flush=True)
    json.dump({"set": "IP102 test split, 500 evenly sampled images (work/ip102eval; the board uses the first 100)",
               "note": "PC, ONNX Runtime; split outputs; paired bootstrap over the 500 images, 400 resamples", "results": out, "pairs": pairs},
              open(R/"ip102_arch_pc.json", "w"), indent=1)
if "bootstrap" in todo:
    import bootstrap as B
    out = []
    for a, b in [("v8n_qdq_split", "v8n_tflite_pertensor"), ("v8n_tflite_perchannel", "v8n_tflite_pertensor"), ("v8n_qdq_decodefloat", "v8n_qdq_minmax"), ("v8n_split_percentile", "v8n_qdq_split"),
                 ("v8n_split_taac", "v8n_qdq_split"), ("v8n_split_taac", "v8n_tflite_pertensor"), ("v8n_split_percentile_silu6", "v8n_split_percentile"),
                 ("v8n_dsplit_percentile_silu6_sig8", "v8n_split_percentile"), ("v8n_dsplit_percentile_silu6_sig8", "v8n_tflite_pertensor"), ("v8n_qdq_split_expsoftmax", "v8n_qdq_split"),
                 # insect models: calibration images from the application domain, then the three architectures with the same recipe
                 ("ip102_split_ip102_minmax", "ip102_split_coco_minmax"), ("ip102_split_ip102_percentile", "ip102_split_coco_percentile"),
                 ("ip102_split_ip102_percentile", "ip102_split_ip102_minmax"),
                 # architectures trained with the same optimizer settings (AdamW, lr0 0.001), against YOLOv8n; then the learning rate for YOLOv8n
                 ("mnv2_ip102_split_ip102_minmax", "v8n_ip102_split_ip102_minmax"), ("y11n_ip102_split_ip102_minmax", "v8n_ip102_split_ip102_minmax"),
                 ("mnv2_ip102_split_ip102_percentile", "v8n_ip102_split_ip102_percentile"), ("y11n_ip102_split_ip102_percentile", "v8n_ip102_split_ip102_percentile"),
                 ("v8n_ip102_split_ip102_minmax", "ip102_split_ip102_minmax"), ("v8n_ip102_split_ip102_percentile", "ip102_split_ip102_percentile"),
                 # cut head (network ends after the last head convolutions, decoding in float) against the same recipe without the cut
                 ("v8n_cut_split_percentile_silu6", "v8n_split_percentile_silu6"), ("v8n_320_cut_split_minmax", "v8n_320_qdq_split"),
                 ("ip102_cut_ip102_percentile_silu6", "ip102_split_ip102_percentile"),
                 # 320 px with the cut head: recommended recipe (Percentile + SiLU bound) against MinMax, and against 320 px without the cut
                 ("v8n_320_cut_split_percentile_silu6", "v8n_320_cut_split_minmax"), ("v8n_320_cut_split_percentile_silu6", "v8n_320_qdq_split")]:
        # cut-head runs are scored from the decoded outputs (tools/decode_cut.py), like in run_variant.sh
        pa, pb = [next((q for q in (W/f"variants/{v}/board_decoded.npz", W/f"variants/{v}/board.npz") if q.exists()), None) for v in (a, b)]
        if pa is None or pb is None:
            continue
        # Insect models are scored against the labels of the insect test images (bootstrap.py reads EVAL like score.py).
        os.environ["EVAL"] = "ip102eval" if a.startswith(("ip102_", "mnv2_ip102", "y11n_ip102", "v8n_ip102")) else "eval"
        r = B.compare(str(pa), str(pb), 320 if "_320_" in a else 256, 400)  # 400 resamples, as in the figures (make_figures.board_bootstrap)
        out.append({"a": a, "b": b, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}})
        print(a, "vs", b, out[-1]["diff"], out[-1]["lo"], out[-1]["hi"], flush=True)
        json.dump(out, open(R/"bootstrap.json", "w"), indent=1)
if "ref" in todo:
    # FP32 accuracy on exactly the images the board sees (first 100 of each test set), computed on the PC
    import onnxruntime as ort, score as SC
    out = {}
    for key, f, S, ev in [("yolov8n_256", "yolov8n_256_split.onnx", 256, "eval"), ("yolov8n_192", "yolov8n_192_split.onnx", 192, "eval"), ("yolov8n_320", "yolov8n_320_split.onnx", 320, "eval"),
                          ("yolo11n_256", "yolo11n_256_split.onnx", 256, "eval"), ("ip102_yolov8n_256", "ip102v8n_256_split.onnx", 256, "ip102eval"),
                          # architecture comparison on IP102: all three trained with AdamW, lr0 0.001
                          ("ip102_yolov8n_lr3_256", "ip102v8n_lr3_256_split.onnx", 256, "ip102eval"), ("ip102_yolo11n_lr3_256", "ip102y11n_lr3_256_split.onnx", 256, "ip102eval"),
                          ("ip102_mnv2_256", "ip102mnv2_256_split.onnx", 256, "ip102eval")]:
        p = W/"work"/f
        if not p.exists():
            continue
        x = np.load(W/f"work/{ev}_u8_{S}.npy")[:100].transpose(0, 3, 1, 2).astype(np.float32) / 255
        gts = np.load(W/f"work/{ev}_gt_{S}.npy", allow_pickle=True)[:100]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        s = ort.InferenceSession(str(p), so, providers=["CPUExecutionProvider"])
        o = [s.run(None, {"images": x[i:i+1]}) for i in range(len(x))]
        d = {f"out{j}": np.concatenate([b[j] for b in o]) for j in range(len(o[0]))}
        Z = type("Z", (), {"files": list(d), "__getitem__": lambda self, k: d[k]})()
        r = SC.score(SC.assemble(Z, S), gts)
        out[key] = {k: round(float(v), 4) for k, v in r.items() if k != "dets@0.25"}
        print(key, out[key]["mAP50-95"], flush=True)
    json.dump({"note": "FP32 on the PC, same 100 images as the board runs", "results": out}, open(R/"fp32_reference.json", "w"), indent=1)
if "collect" in todo or not sys.argv[1:]:
    # One level deep only: the invalid insect runs kept in variants/_ungueltig_coco_eval/ are not collected.
    rows = [json.load(open(p)) for p in sorted((W/"variants").glob("*/result.json"))]
    json.dump(rows, open(R/"board_results.json", "w"), indent=1)
    print("board variants", len(rows))
    import shutil
    for p in (W/"work").glob("*.json"):
        if any(t in p.name for t in ("decompose", "brecq", "qat", "taac_report", "calib_select", "bias_correct")):
            shutil.copy(p, R/p.name)
