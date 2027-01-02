#!/bin/bash
# CLIP features once, then UCF-only and HeteroVAD-Net for seeds 42-44, then testing.
cd "$(dirname "$0")" || exit 1
L=results/logs/clip
mkdir -p "$L"
say() { echo "$(date '+%F %T')  $*" >> "$L/status.txt"; }

say "START features"
python3 -u extract_features.py > "$L/features.txt" 2>&1 || { say "FAILED features"; exit 1; }
say "DONE features"

for S in 42 43 44; do
  say "START train seed $S"
  ok=1
  python3 -u train_features.py --stage pretrain --seed "$S" --run_name "clip_pretrain_seed$S" > "$L/train_pretrain_$S.txt" 2>&1 || ok=0
  for pair in "ucf baseline" "multi hetero"; do
    set -- $pair
    D=; [ "$1" = multi ] && D="--datasets ucf,xd"
    [ $ok = 1 ] && { python3 -u train_features.py --stage "$1" $D --seed "$S" --run_name "clip_$2_seed$S" \
      --init "checkpoints/clip_pretrain_seed${S}_best.pth" > "$L/train_$2_$S.txt" 2>&1 || ok=0; }
  done
  [ $ok = 1 ] || { say "FAILED train seed $S"; continue; }
  for m in baseline hetero; do
    say "START test $m seed $S"
    if python3 -u evaluate_features.py --checkpoint "checkpoints/clip_${m}_seed${S}_best.pth" --tag "clip_${m}_seed$S" > "$L/test_${m}_$S.txt" 2>&1; then
      say "DONE test $m seed $S"
    else
      say "FAILED test $m seed $S"
    fi
  done
done
say "START XD frame test"
if python3 -u evaluate_xd_frames.py baseline hetero > "$L/test_xd_frames.txt" 2>&1; then say "DONE XD frame test"; else say "FAILED XD frame test"; fi
say "FINISHED"
