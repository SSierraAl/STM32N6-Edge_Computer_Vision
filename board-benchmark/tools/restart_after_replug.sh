#!/bin/bash
# Nach USB-Neustecken: Board prüfen, dann alle offenen Board-Reihen nacheinander (ohne Training parallel!).
W=$(cd "$(dirname "$0")/.." && pwd); cd $W
P=/Applications/STMicroelectronics/STM32Cube/STM32CubeProgrammer/STM32CubeProgrammer.app/Contents/Resources/bin/STM32_Programmer_CLI
$P -c port=SWD mode=UR ap=1 2>&1 | grep -q -i "error" && { echo "Board antwortet nicht"; exit 1; }
for c in chainAct chainF chainIP chainE chainC; do echo "=== $(date +%H:%M) $c"; e=eval; [ $c = chainIP ] && e=ip102eval; EVAL=$e N=100 bash tools/run_chain.sh cfg/$c.txt; done   # chainIP needs the insect test set
N=100 bash tools/run_variant.sh v8n_ul_stedgeai work/yolov8n_256_ulstedgeai_qdq.onnx 100 256
bash tools/validate_target.sh split_percentile work/yolov8n_256_split_Percentile_qdq.onnx 10
echo "ALLES DURCH $(date +%H:%M)"
