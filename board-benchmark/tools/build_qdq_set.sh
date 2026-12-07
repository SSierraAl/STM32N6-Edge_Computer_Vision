#!/bin/bash
# Build the basic QDQ variants of one exported model and score each on the PC (200 COCO test images).
# usage: build_qdq_set.sh <model> [size=256] [all]      e.g. bash tools/build_qdq_set.sh yolo11n 256
#   Run from board-benchmark/. Needs work/<model>_<size>_full.onnx and _split.onnx from build_onnx.py.
#   Builds full MinMax, split MinMax and full MinMax with the decoding in float (_df); "all" adds full Percentile and Entropy.
m=$1; S=${2:-256}; V=../.venv/bin/python
# q <full|split> <method> [decode_float]: quantize with quant_qdq.py, run on the PC with host_run.py, print the score
q(){
  o=work/${m}_${S}_$1_$2${3:+_df}_qdq.onnx
  $V tools/quant_qdq.py work/${m}_${S}_$1.onnx $o $2 $3 $S 2>&1 | grep -E "^ok|float nodes|Error|rror:"
  $V tools/host_run.py $o ${o%.onnx}_host.npz 200 $S 2>&1 | tail -1 && echo "$1 $2 $3 -> $($V tools/score.py ${o%.onnx}_host.npz $S | cut -c1-170)"
}
q full MinMax
q split MinMax
q full MinMax decode_float
[ "$3" = all ] && { q full Percentile; q full Entropy; }
