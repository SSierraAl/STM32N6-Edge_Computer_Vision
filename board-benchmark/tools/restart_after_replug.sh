#!/bin/bash
# After a USB re-plug: check that the board answers, then measure all open board lists one after the other.
# Do not train in parallel (serial timeouts). Used on 4 Dec to finish the series after the board failure of 3 Dec.
# usage: bash tools/restart_after_replug.sh > logs/replug.log 2>&1   (the last line "ALLES DURCH" means all done)
W=$(cd "$(dirname "$0")/.." && pwd); cd $W
P=/Applications/STMicroelectronics/STM32Cube/STM32CubeProgrammer/STM32CubeProgrammer.app/Contents/Resources/bin/STM32_Programmer_CLI
# Connect once in under-reset mode: in development mode the programmer does not find the processor otherwise.
$P -c port=SWD mode=UR ap=1 2>&1 | grep -q -i "error" && { echo "Board antwortet nicht"; exit 1; }
for c in chainAct chainF chainIP chainE chainC; do echo "=== $(date +%H:%M) $c"; e=eval; [ $c = chainIP ] && e=ip102eval; EVAL=$e N=100 bash tools/run_chain.sh cfg/$c.txt; done   # chainIP needs the insect test set
N=100 bash tools/run_variant.sh v8n_ul_stedgeai work/yolov8n_256_ulstedgeai_qdq.onnx 100 256
bash tools/validate_target.sh split_percentile work/yolov8n_256_split_Percentile_qdq.onnx 10
echo "ALLES DURCH $(date +%H:%M)"
