"""Is a failing TFLite board run caused by the TFLite file or by the compiled network?

Runs the model.tflite of a board variant with the TFLite interpreter on the same 100 test images (tools/tflite_pc.py),
scores it like the board run (tools/score.py) and compares the board outputs with the PC outputs: cosine similarity of
the four box rows and of the class rows. Also counts the software epochs per operator from the compiler log.
usage: tflite_board_check.py <variant> [<variant> ...]     (run from board-benchmark/ with ../.venv/bin/python)
Result: results/tflite_board_check.json"""
import sys, json, re, subprocess, collections, numpy as np
from pathlib import Path
BB = Path(__file__).resolve().parents[1]

def cos(a, b):
    """Cosine similarity of two arrays."""
    return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))

def check(v):
    """PC run, score and output comparison for the board variant v."""
    d = BB/"variants"/v; pc = BB/"work"/f"{v}_tflite_pc.npz"
    subprocess.run([sys.executable, str(BB/"tools/tflite_pc.py"), str(d/"model.tflite"), str(pc), "100"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    out = subprocess.run([sys.executable, str(BB/"tools/score.py"), str(pc), "256"], check=True, capture_output=True, text=True).stdout
    s = json.loads(out.strip().splitlines()[-1])
    y, p = np.load(d/"board.npz")["out0"].astype(np.float32), np.load(pc)["out0"]
    r = json.load(open(d/"result.json"))
    # software epochs per operator; many small "Conv" epochs come from a matrix product that the compiler splits up
    sw = collections.Counter(l.split("|")[3].strip() for l in open(d/"gen.log").read().splitlines() if re.search(r"\|\s+SW\s+\|", l))
    gemm = len(set(re.findall(r"Node (Gemm_\w+) mapped on EmbedNets", (d/"st_ai_output/network.c").read_text())))
    return {"variant": v, "board_mAP50-95": round(r["mAP50-95"], 4), "pc_tflite_mAP50-95": round(s["mAP50-95"], 4),
            "cosine_boxes": round(cos(y[:, :4], p[:, :4]), 4), "cosine_classes": round(cos(y[:, 4:], p[:, 4:]), 4),
            "sw_epochs": dict(sw), "sw_conv_from_matrix_product": gemm}

if __name__ == "__main__":
    res = [check(v) for v in sys.argv[1:]]
    for r in res:
        print(r)
    json.dump({"description": "TFLite board runs against the same TFLite file on the PC (tools/tflite_board_check.py), 100 board test images.",
               "rows": res}, open(BB/"results/tflite_board_check.json", "w"), indent=1)
