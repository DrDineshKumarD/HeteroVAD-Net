#!/bin/bash
# Waits for the three seed runners to finish, then does the XD-Violence frame-level test for each removed part.
cd "$(dirname "$0")" || exit 1
L=results/logs/abl
say() { echo "$(date '+%F %T')  $*" >> "$L/status.txt"; }
while [ "$(grep -c FINISHED "$L/status.txt")" -lt 3 ]; do
  pgrep -f "bash run_ablation.sh" > /dev/null || break
  sleep 30
done
for V in no_bigru no_normal_only no_mil no_normality no_temporal_loss no_hard_normal no_pretrain; do
  if python3 -u ablation.py "$V" xdframes > "$L/xdframes_$V.txt" 2>&1; then say "XDFRAMES DONE $V"; else say "XDFRAMES FAILED $V"; fi
done
say "ALL_FINISHED"
