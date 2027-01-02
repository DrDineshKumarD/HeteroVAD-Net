#!/bin/bash
# Runs the three seeds side by side, then the XD-Violence frame-level test for each removed part.
cd "$(dirname "$0")" || exit 1
source ./choice.env
export OMP_NUM_THREADS=8
L=results/logs/abl
mkdir -p "$L"
say() { echo "$(date '+%F %T')  $*" >> "$L/status.txt"; }
for S in 42 43 44; do bash run_ablation_seed.sh $S & done
wait
for V in no_bigru no_normal_only no_mil no_normality no_temporal_loss no_hard_normal no_pretrain no_balance; do
  if python3 -u ablation.py "$V" xdframes > "$L/xdframes_$V.txt" 2>&1; then say "XDFRAMES DONE $V"; else say "XDFRAMES FAILED $V"; fi
done
python3 -u ablation_table.py > "$L/ablation_table.txt" 2>&1 || say "TABLE FAILED"
say "ALL_FINISHED"
