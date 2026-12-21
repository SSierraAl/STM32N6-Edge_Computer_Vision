"""Why does the 320 px model need 115 KiB more RAM with Percentile than with MinMax?

Compiles seven versions of the 320 px model for the NPU (stedgeai generate only, no board) and writes the activation memory
and the use of the three NPU memory pools to results/ram_320.json. The versions separate the three candidates: the
calibration method, the SiLU lower bound and the cut head. The last version is the counter-test of tools/concat_align.py.
usage: ram_320.py     (run from board-benchmark/ with ../.venv/bin/python; about three minutes)"""
import json, subprocess, sys
from pathlib import Path
BB = Path(__file__).resolve().parents[1]
ST = "/Applications/ST/STEdgeAI-Thesis/4.0/Utilities/macarm/stedgeai"     # the same compiler as tools/run_variant.sh
OUT = BB/"work/ram320"

def tool(name, *args):
    """Run one of the tools of this folder with the current Python."""
    subprocess.run([sys.executable, str(BB/"tools"/name), *map(str, args)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def compile_model(name, model):
    """Compile model with the benchmark profile and return the memory numbers of the compiler report in bytes."""
    d = OUT/name; d.mkdir(parents=True, exist_ok=True)
    subprocess.run([ST, "generate", "-m", str(model), "--target", "stm32n6", "--st-neural-art", f"nucleo-O3@{BB}/cfg/neural_art.json",
                    "--input-data-type", "uint8", "--inputs-ch-position", "chlast"], cwd=d, check=True, stdout=open(d/"gen.log", "w"), stderr=subprocess.STDOUT)
    c = json.load(open(d/"st_ai_output/network_c_info.json"))
    pools = {p["name"]: p["used_size_bytes"] for p in c["memory_pools"] if p["name"] in ("npuRAM3", "npuRAM4", "npuRAM5")}
    return {"activations": c["memory_footprint"]["activations"], **pools}

def main():
    """Build the missing model versions, compile all seven and write results/ram_320.json."""
    OUT.mkdir(parents=True, exist_ok=True); W = BB/"work"
    tool("silu_clip.py", W/"yolov8n_320_split_MinMax_qdq.onnx", OUT/"minmax_silu6.onnx", 6)
    tool("cut_head.py", OUT/"minmax_silu6.onnx", OUT/"minmax_silu6_cut.onnx")
    tool("cut_head.py", W/"yolov8n_320_split_Percentile_qdq.onnx", OUT/"percentile_cut.onnx")
    tool("concat_align.py", W/"yolov8n_320_split_Percentile_qdq.onnx", OUT/"percentile_aligned.onnx")
    rows = [("MinMax", "MinMax", False, False, W/"yolov8n_320_split_MinMax_qdq.onnx"),
            ("MinMax + SiLU bound", "MinMax", True, False, OUT/"minmax_silu6.onnx"),
            ("MinMax + SiLU bound + cut head", "MinMax", True, True, OUT/"minmax_silu6_cut.onnx"),
            ("Percentile", "Percentile", False, False, W/"yolov8n_320_split_Percentile_qdq.onnx"),
            ("Percentile + SiLU bound", "Percentile", True, False, W/"yolov8n_320_split_Percentile_silu6_qdq.onnx"),
            ("Percentile + cut head", "Percentile", False, True, OUT/"percentile_cut.onnx"),
            ("Percentile, Concat outputs aligned (counter-test)", "Percentile", False, False, OUT/"percentile_aligned.onnx")]
    res = []
    for i, (label, calib, silu, cut, model) in enumerate(rows):
        r = {"label": label, "calibration": calib, "silu_bound": silu, "cut_head": cut, "model": model.name, **compile_model(f"g{i}", model)}
        res.append(r); print(f'{label:52s} {r["activations"] / 1024:7.1f} KiB  npuRAM3 {r["npuRAM3"] / 1024:5.1f} KiB', flush=True)
    doc = {"description": "Activation memory of the 320 px model for different quantization steps, from stedgeai generate (ST Edge AI Core 4.0.1, "
                          "profile nucleo-O3). Not measured on the board. The accuracy of the counter-test is not measured.",
           "size": 320, "unit": "bytes", "rows": res}
    json.dump(doc, open(BB/"results/ram_320.json", "w"), indent=1)

if __name__ == "__main__":
    main()
