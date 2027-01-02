#!/bin/bash
# Ablation of the three-dataset model (hetero3, ViT-L/14): one part removed at a time, one seed (argument).
cd "$(dirname "$0")" || exit 1
source ./choice.env
export OMP_NUM_THREADS=8
S="$1"
L=results/logs/abl
mkdir -p "$L"
say() { echo "$(date '+%F %T')  seed $S  $*" >> "$L/status.txt"; }
multi() { python3 -u ablation.py "$V" train --stage multi --datasets ucf,xd,sh --seed "$S" --run_name "$RUN" "$@" > "$L/train_${V}_$S.txt" 2>&1; }

for V in no_bigru no_normal_only no_mil no_normality no_temporal_loss no_hard_normal no_pretrain no_balance; do
  RUN="clip_abl_${V}_seed$S"
  P="clip_abl_${V}_pre_seed$S"
  say "START train $V"
  case $V in
    no_bigru|no_mil|no_temporal_loss|no_hard_normal)   # both stages are trained again
      python3 -u ablation.py "$V" train --stage pretrain --seed "$S" --run_name "$P" > "$L/train_${V}_pre_$S.txt" 2>&1 \
        && multi --init "checkpoints/${P}_best.pth" ;;
    no_normal_only|no_normality|no_balance)   # the first stage is the same as in the full model
      multi --init "${PRE}${S}_best.pth" ;;
    no_pretrain)   # one stage from random weights, same total number of steps
      python3 -u ablation.py "$V" init --seed "$S" > "$L/init_${V}_$S.txt" 2>&1 \
        && multi --steps 2000 --init "checkpoints/clip_abl_random_seed$S.pth" ;;
  esac || { say "FAILED train $V"; continue; }
  say "START test $V"
  if python3 -u ablation.py "$V" test --checkpoint "checkpoints/${RUN}_best.pth" --tag "$RUN" > "$L/test_${V}_$S.txt" 2>&1; then
    say "DONE $V"
  else
    say "FAILED test $V"
  fi
done
say "FINISHED"
