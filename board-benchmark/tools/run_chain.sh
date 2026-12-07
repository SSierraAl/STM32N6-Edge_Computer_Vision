#!/bin/bash
# Measure a list of variants on the board, one after the other (lists are in cfg/, e.g. cfg/chainC.txt).
# usage: run_chain.sh <list file>   lines: <name> <model file> <size> [profile]
#   Paths are relative to board-benchmark/. N=<images> (default 100); EVAL=<prefix> is passed on to run_variant.sh.
# runs every variant on the board; a variant whose board run fails (serial timeout) is repeated up to 3 times. Variants with a result.json are skipped.
# Skipping measured variants means a stopped chain can simply be started again. A compile error (exit 1) is not retried.
W=$(cd "$(dirname "$0")/.." && pwd); cd $W; N=${N:-100}
# The list is read on file descriptor 3 and run_variant.sh gets /dev/null as input, so nothing inside the loop
# can swallow lines of the list.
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
