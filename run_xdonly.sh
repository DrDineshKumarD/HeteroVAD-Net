#!/bin/bash
# Third model: trained on XD-Violence only (XD pretraining, then XD stage 2), seeds 42-44, then tested.
cd "$(dirname "$0")" || exit 1
L=results/logs/clip
mkdir -p "$L"
say() { echo "$(date '+%F %T')  $*" >> "$L/status_xdonly.txt"; }

for S in 42 43 44; do
  say "START train seed $S"
  python3 -u train_features.py --stage xd_pretrain --seed "$S" --run_name "clip_xdpretrain_seed$S" > "$L/train_xdpretrain_$S.txt" 2>&1 \
    && python3 -u train_features.py --stage xd --seed "$S" --run_name "clip_xdonly_seed$S" \
         --init "checkpoints/clip_xdpretrain_seed${S}_best.pth" > "$L/train_xdonly_$S.txt" 2>&1 \
    || { say "FAILED train seed $S"; continue; }
  say "START test seed $S"
  if python3 -u evaluate_features.py --checkpoint "checkpoints/clip_xdonly_seed${S}_best.pth" --tag "clip_xdonly_seed$S" > "$L/test_xdonly_$S.txt" 2>&1; then
    say "DONE test seed $S"
  else
    say "FAILED test seed $S"
  fi
done
say "START XD frame test"
if python3 -u evaluate_xd_frames.py xdonly > "$L/test_xd_frames_xdonly.txt" 2>&1; then say "DONE XD frame test"; else say "FAILED XD frame test"; fi
say "FINISHED"
