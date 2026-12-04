#!/bin/bash
# usage: run_chain.sh <list file>   lines: <name> <model file> <size> [profile]
# runs every variant on the board; a variant whose board run fails (serial timeout) is repeated up to 3 times. Variants with a result.json are skipped.
W=$(cd "$(dirname "$0")/.." && pwd); cd $W; N=${N:-100}
while read -r name model size profile <&3; do
  [ -z "$name" ] && continue
  [ -f variants/$name/result.json ] && { echo "SKIP $name (already measured)"; continue; }
  for try in 1 2 3; do
    out=$(PROFILE=${profile:-nucleo-O3} bash tools/run_variant.sh $name $model $N $size 2>&1 < /dev/null); rc=$?
    [ $rc -eq 0 ] && { echo "$out"; break; }
    echo "TRY $try FAILED rc=$rc $name: $(echo "$out" | tail -1 | cut -c1-120)"
    [ $rc -eq 1 ] && break
    sleep 5
  done
done 3< "$1"
echo "CHAIN DONE $(date +%H:%M)"
