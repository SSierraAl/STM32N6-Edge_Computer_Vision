#!/bin/bash
# usage: build_qdq_set.sh <model> <size>
m=$1; S=${2:-256}; V=../.venv/bin/python
q(){ o=work/${m}_${S}_$1_$2${3:+_df}_qdq.onnx; $V tools/quant_qdq.py work/${m}_${S}_$1.onnx $o $2 $3 $S 2>&1 | grep -E "^ok|float nodes|Error|rror:" ; $V tools/host_run.py $o ${o%.onnx}_host.npz 200 $S 2>&1 | tail -1 && echo "$1 $2 $3 -> $($V tools/score.py ${o%.onnx}_host.npz $S | cut -c1-170)"; }
for a in "$@"; do :; done; q full MinMax; q split MinMax; q full MinMax decode_float; [ "$3" = all ] && { q full Percentile; q full Entropy; }
