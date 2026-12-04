#!/bin/bash
# Board queue: runs the shell commands in cfg/queue.txt one after the other, as soon as no other board run is active.
# New work is added by appending a line to cfg/queue.txt. A line "STOP" ends the queue. Start with: nohup bash tools/queue.sh &
W=$(cd "$(dirname "$0")/.." && pwd); cd $W; n=0; touch cfg/queue.txt
while true; do
  if pgrep -f "run_chain.sh|run_variant.sh" >/dev/null; then sleep 30; continue; fi
  line=$(sed -n "$((n+1))p" cfg/queue.txt)
  if [ -z "$line" ]; then sleep 30; continue; fi
  n=$((n+1)); [ "$line" = STOP ] && break
  echo "=== $(date +%H:%M) $line" >> logs/queue.log; bash -c "$line" >> logs/queue.log 2>&1
done
