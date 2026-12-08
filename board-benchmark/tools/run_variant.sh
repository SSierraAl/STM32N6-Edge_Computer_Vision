#!/bin/bash
# Measure one model on the NUCLEO-N657X0-Q: compile it for the Neural-ART NPU, load it, run the test images, score.
# usage: run_variant.sh <name> <model file> <n images> <size> [extra stedgeai options...]
#   Run from board-benchmark/ (the model path is relative to the current folder). One run takes about 10 minutes.
#   PROFILE=<profile>  compiler profile from cfg/neural_art.json (default nucleo-O3, the same for all variants)
#   EVAL=<prefix>      test images work/<prefix>_u8_<size>.npy and labels (default eval, the COCO board test set)
# Result: variants/<name>/result.json (time, mAP, flash, RAM, operators on the CPU), board.npz and the logs.
# Exit codes: 1 compile failed, 2 load failed, 3 board run failed. run_chain.sh repeats a run only after 2 or 3.
# Do not train or run other heavy jobs during a board run: the serial transfer then times out.
name=$1; model=$2; n=$3; S=$4; shift 4
W=$(cd "$(dirname "$0")/.." && pwd); ST=/Applications/ST/STEdgeAI-Thesis/4.0
# Start from an empty variant folder, so no file of an earlier run is mixed into this one.
D=$W/variants/$name; rm -rf $D; mkdir -p $D; ext=${model##*.}; cp $model $D/model.$ext; cd $D
PROFILE=${PROFILE:-nucleo-O3}
# The board gets raw uint8 pixels and the compiler adds the conversion to the model input. ONNX models are NCHW while
# the images are HWC; chlast lets the compiled model take HWC directly, so the MCU does not have to transpose.
io="--input-data-type uint8"; [ "$ext" = onnx ] && io="$io --inputs-ch-position chlast"
$ST/Utilities/macarm/stedgeai generate -m model.$ext --target stm32n6 --st-neural-art $PROFILE@$W/cfg/neural_art.json $io "$@" > gen.log 2>&1 || { echo "GENERATE FAILED $name"; grep -i -E "error|E[0-9]{3}" gen.log | head -5; exit 1; }
# ST's n6_loader builds the NPU_Validation firmware with the generated network.c and loads it into the board's RAM
# (development mode: JP1 on 1, JP2 on 2).
python3 $ST/scripts/N6_scripts/n6_loader.py --config $W/cfg/config.json --network-file $D/st_ai_output/network.c --build-config N6-Nucleo > load.log 2>&1 || { echo "LOAD FAILED $name"; tail -5 load.log; exit 2; }
sleep 2  # give the freshly loaded firmware time to start before the serial connection
# ST's ai_runner runs in its own environment (.bbvenv); its generated protobuf code needs the pure-Python protobuf.
PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONPATH=$ST/scripts/ai_runner $W/.bbvenv/bin/python $W/tools/board_run.py $D/board.npz $n $S > run.log 2>&1 || { echo "BOARD RUN FAILED $name"; tail -4 run.log; exit 3; }
# Score with the project environment (Ultralytics); the last output line is the JSON result.
# A "cut head" model ends after the last convolution of each head branch (six raw outputs); DFL, box rule and Sigmoid
# then run on the CPU in deployment, and here on the PC (tools/decode_cut.py) before the same scoring as for all variants.
NPZ=$D/board.npz
if $W/../.venv/bin/python -c "import sys, numpy as np; sys.exit(len([k for k in np.load(sys.argv[1]).files if k.startswith('out')]) != 6)" $D/board.npz; then
  $W/../.venv/bin/python $W/tools/decode_cut.py $D/board.npz $D/board_decoded.npz $S > decode.log 2>&1 && NPZ=$D/board_decoded.npz
fi
$W/../.venv/bin/python $W/tools/score.py $NPZ $S 2>/dev/null | tail -1 > score.json
# Collect time, accuracy, memory and the operators that fall back to the CPU into result.json.
python3 -I - "$name" "$*" <<'PY'
import json,re,sys
# "epochs" are the execution steps of the compiled network; SW epochs run on the Cortex-M55 instead of the NPU.
s=json.load(open("score.json")); c=json.load(open("st_ai_output/network_c_info.json"))["memory_footprint"]; rep=open("st_ai_output/network_generate_report.txt").read()
g=lambda p: int(re.search(p,rep).group(1))
sw=[l.split("|")[3].strip() for l in open("gen.log").read().splitlines() if re.search(r"\|\s+SW\s+\|",l)]
r={"name":sys.argv[1],"opts":sys.argv[2],"ms":s["meta"]["ms_mean"],"mAP50-95":s["mAP50-95"],"mAP50":s["mAP50"],"P@0.25":s["P@0.25"],"R@0.25":s["R@0.25"],"P_maxF1":s["P_maxF1"],"R_maxF1":s["R_maxF1"],
   "flash_weights":c["weights"],"ram_activations":c["activations"],"epochs":g(r"Total number of epochs\s+(\d+)"),"sw_epochs":g(r"pure software \(SW\) epochs\s+(\d+)"),"hybrid_epochs":g(r"hybrid epochs.*?\s(\d+)\n"),
   "sw_ops":sorted(set(sw)),"n":s["n_images"],"outputs":s["meta"]["outputs"],"inputs":s["meta"]["inputs"]}
json.dump(r,open("result.json","w"),indent=1)
print(f'{r["name"]:34s} {r["ms"]:7.2f} ms  mAP50-95 {r["mAP50-95"]:.3f}  mAP50 {r["mAP50"]:.3f}  P@.25 {r["P@0.25"]:.3f} R@.25 {r["R@0.25"]:.3f}  flash {r["flash_weights"]/1e6:.2f} MB  RAM {r["ram_activations"]/1024:.0f} KiB  SW {r["sw_epochs"]} {r["sw_ops"]} hybrid {r["hybrid_epochs"]}')
PY
