#!/bin/bash
# usage: validate_target.sh <name> <model.onnx> [n=10]
# ST's own check: runs the same inputs through the original model on the PC and through the model on the board and compares every output (stedgeai validate --mode target).
#   Inputs: the first n images of work/eval_u8_256.npy, so only for 256 px models. Same compiler profile as run_variant.sh.
#   Result: variants/_validate_<name>/validate.log; the script prints the summary lines.
name=$1; model=$2; n=${3:-10}
W=$(cd "$(dirname "$0")/.." && pwd); ST=/Applications/ST/STEdgeAI-Thesis/4.0
D=$W/variants/_validate_$name; rm -rf $D; mkdir -p $D; cp $model $D/model.onnx; cd $D
io="--input-data-type uint8 --inputs-ch-position chlast"
$ST/Utilities/macarm/stedgeai generate -m model.onnx --target stm32n6 --st-neural-art nucleo-O3@$W/cfg/neural_art.json $io > gen.log 2>&1 || { echo "GENERATE FAILED"; exit 1; }
python3 $ST/scripts/N6_scripts/n6_loader.py --config $W/cfg/config.json --network-file $D/st_ai_output/network.c --build-config N6-Nucleo > load.log 2>&1 || { echo "LOAD FAILED"; tail -3 load.log; exit 2; }
sleep 2  # give the freshly loaded firmware time to start before the serial connection
$W/../.venv/bin/python - $n "$W" <<'PY'
import sys, numpy as np
x = np.load(sys.argv[2] + "/work/eval_u8_256.npy")[:int(sys.argv[1])]; np.save("valin.npy", x)
PY
# Glob instead of `ls`: under Jupyter, CLICOLOR_FORCE makes ls colour its output, which corrupted the port name (7.12.2026).
PORTS=(/dev/cu.usbmodem*)
$ST/Utilities/macarm/stedgeai validate -m model.onnx --target stm32n6 --st-neural-art nucleo-O3@$W/cfg/neural_art.json $io --mode target --desc serial:${PORTS[0]}:921600 --valinput valin.npy -b $n > validate.log 2>&1
echo "validate exit $? $name"; grep -i -E "acc=|rmse|mae|l2r|cos|nse|error|Evaluation report|X-cross|ref|#[0-9]" validate.log | head -30 | cut -c1-200
