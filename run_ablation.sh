#!/bin/bash
# Ablation runs for one seed (argument): train and test HeteroVAD-Net with one part removed at a time.
cd "$(dirname "$0")" || exit 1
export OMP_NUM_THREADS=8
S="$1"
L=results/logs/abl
mkdir -p "$L"
say() { echo "$(date '+%F %T')  seed $S  $*" >> "$L/status.txt"; }

for V in no_bigru no_normal_only no_mil no_normality no_temporal_loss no_hard_normal no_pretrain; do
  RUN="clip_abl_${V}_seed$S"
  PRE="clip_abl_${V}_pre_seed$S"
  say "START train $V"
  case $V in
    no_bigru|no_mil|no_temporal_loss|no_hard_normal)   # both stages are trained again
      python3 -u ablation.py "$V" train --stage pretrain --seed "$S" --run_name "$PRE" > "$L/train_${V}_pre_$S.txt" 2>&1 \
        && python3 -u ablation.py "$V" train --stage multi --datasets ucf,xd --seed "$S" --run_name "$RUN" \
             --init "checkpoints/${PRE}_best.pth" > "$L/train_${V}_$S.txt" 2>&1 ;;
    no_normal_only|no_normality)   # the UCF first stage has no normal-only videos, so it is the same
      python3 -u ablation.py "$V" train --stage multi --datasets ucf,xd --seed "$S" --run_name "$RUN" \
        --init "checkpoints/clip_pretrain_seed${S}_best.pth" > "$L/train_${V}_$S.txt" 2>&1 ;;
    no_pretrain)   # one stage on the mix from random weights, with the same total number of steps
      python3 -u ablation.py "$V" init --seed "$S" > "$L/init_${V}_$S.txt" 2>&1 \
        && python3 -u ablation.py "$V" train --stage multi --datasets ucf,xd --steps 2000 --seed "$S" --run_name "$RUN" \
             --init "checkpoints/clip_abl_random_seed$S.pth" > "$L/train_${V}_$S.txt" 2>&1 ;;
  esac || { say "FAILED train $V"; continue; }
  say "START test $V"
  if python3 -u ablation.py "$V" test --checkpoint "checkpoints/${RUN}_best.pth" --tag "$RUN" > "$L/test_${V}_$S.txt" 2>&1; then
    say "DONE $V"
  else
    say "FAILED test $V"
  fi
done
say "FINISHED"
